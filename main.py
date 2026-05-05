import asyncio
from contextlib import asynccontextmanager
from typing import Dict
import os
import threading

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForVisualQuestionAnswering

from kv_cache import KVCache
from perception_service import PerceptionService
from reasoning_service import ReasoningService

app_state: Dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("INFO:     Application startup...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"INFO:     Using device: {device}.")

    # --- Load Models ---
    print("INFO:     Loading YOLOv8 model...")
    yolo_model = YOLO("yolov8n.pt")
    print("INFO:     Loading local BLIP-2 VQA model...")
    model_name = "Salesforce/blip-vqa-base"
    blip_processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
    if device == "cuda":
        blip_model = AutoModelForVisualQuestionAnswering.from_pretrained(
            model_name, load_in_8bit=True, torch_dtype=torch.float16
        )
    else:
        blip_model = AutoModelForVisualQuestionAnswering.from_pretrained(model_name)
    print("INFO:     All models loaded.")

    shutdown_event = threading.Event()
    app_state["shutdown_event"] = shutdown_event

    # --- Initialize Services ---
    app_state["kv_cache"] = KVCache()
    app_state["reasoning_service"] = ReasoningService(
        model=blip_model, processor=blip_processor, device=device
    )
    app_state["perception_service"] = PerceptionService(
        video_source_index=0,
        yolo_model=yolo_model,
        cache=app_state["kv_cache"],
        shutdown_event=shutdown_event,
    )

    perception_thread = threading.Thread(
        target=app_state["perception_service"].run_perception_loop
    )
    perception_thread.start()
    app_state["perception_thread"] = perception_thread

    yield

    print("INFO:     Application shutdown...")
    app_state["shutdown_event"].set()
    app_state["perception_thread"].join(timeout=5)
    print("INFO:     Shutdown complete.")


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def read_root():
    try:
        with open("frontend/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Frontend Not Found</h1>", status_code=404)


@app.websocket("/ws/video")
async def websocket_video_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("INFO:     WebSocket client connected.")
    try:
        while True:
            latest_data = app_state["kv_cache"].get_latest()
            # --- KEY CHANGE: Send the clean, raw frame to the frontend ---
            # This ensures the user sees a high-quality feed without drawn boxes.
            if latest_data and "raw_frame_b64" in latest_data:
                await websocket.send_text(latest_data["raw_frame_b64"])

            await asyncio.sleep(0.033)  # Aim for ~30 FPS
    except WebSocketDisconnect:
        print("INFO:     WebSocket client disconnected.")
    except Exception as e:
        print(f"ERROR:    WebSocket error: {e}")


@app.post("/ask")
async def ask_question(request: Dict):
    question = request.get("question")
    if not question:
        return {"error": "No question provided."}

    print(f"INFO:     Received question: {question}")
    reasoning_service: ReasoningService = app_state["reasoning_service"]
    cache: KVCache = app_state["kv_cache"]

    answer = await asyncio.to_thread(reasoning_service.answer_question, question, cache)

    print(f"INFO:     Generated answer: {answer}")
    return {"question": question, "answer": answer}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)

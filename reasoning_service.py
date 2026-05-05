import base64
import io
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from kv_cache import KVCache

class ReasoningService:
    def __init__(self, model: Blip2ForConditionalGeneration, processor: Blip2Processor, device: str):
        self.model = model
        self.processor = processor
        self.device = device
        print(f"INFO:     Reasoning Service initialized with local BLIP-2 model on device: {self.device}.")

    def answer_question(self, question: str, cache: KVCache) -> str:
        latest_context = cache.get_latest()
        if not latest_context or "raw_frame_b64" not in latest_context:
            return "I don't have any visual information yet. Please wait a moment."

        b64_image_data = latest_context.get("raw_frame_b64")
        try:
            image_data = base64.b64decode(b64_image_data)
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        except Exception as e:
            print(f"ERROR: Could not decode image for VQA. {e}")
            return "There was an error processing the visual information."

        # --- KEY CHANGE: Add a "grounding" phrase to the prompt ---
        # This forces the model to focus on the image content.
        prompt = f"Based on the image, {question}"

        print("INFO:     Running local VQA model inference...")
        try:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device, torch.float16)
            generated_ids = self.model.generate(**inputs, max_new_tokens=100)
            answer = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            return answer
        except Exception as e:
            print(f"ERROR:    Local model inference failed: {e}")
            return "An error occurred during local model inference."
import cv2
import base64
import threading
import time
from ultralytics import YOLO
from kv_cache import KVCache


class PerceptionService:
    """
    Handles capturing video, running YOLO inference, and populating a shared cache
    with the raw frame (for display) and detection data (for reasoning).
    """

    def __init__(
        self,
        video_source_index: int,
        yolo_model: YOLO,
        cache: KVCache,
        shutdown_event: threading.Event,
    ):
        self.video_source = video_source_index
        self.model = yolo_model
        self.cache = cache
        self.shutdown_event = shutdown_event
        self.frame_count = 0

    def run_perception_loop(self):
        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            print(f"FATAL: Could not open video source {self.video_source}")
            return

        print("INFO: Perception Service started. Capturing frames...")
        self.cache.capacity = 90
        while not self.shutdown_event.is_set():
            ret, frame = cap.read()
            if not ret:
                print("INFO: End of video stream or error reading frame.")
                break

            # --- KEY CHANGE: No longer creating an "annotated_frame" ---
            # The logic is now split:
            # 1. Get detection data for the backend.
            # 2. Get the raw frame for both the backend and frontend.

            # 1. Run YOLO inference to get detection data for the VQA model.
            results = self.model(frame, verbose=False)

            # 2. Encode the original, clean frame for the frontend video stream.
            _, buffer_raw = cv2.imencode(".jpg", frame)
            raw_frame_b64 = base64.b64encode(buffer_raw).decode("utf-8")

            # 3. Extract structured detection data for the backend reasoning service.
            detections = []
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]
                    detections.append({"class_name": class_name})

            # 4. Populate the cache with the clean data.
            # The `annotated_frame_b64` key is now removed.
            cache_value = {
                "detections": detections,  # For the VQA model
                "raw_frame_b64": raw_frame_b64,  # For BOTH VQA model and frontend display
            }
            self.cache.put(self.frame_count, cache_value)

            self.frame_count += 1
            time.sleep(0.01)

        print("INFO: Shutdown signal received, releasing camera...")
        cap.release()
        print("INFO: Perception Service stopped cleanly.")

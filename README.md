# AI Video Analyzer (vid_analyzer)

A real-time AI video analysis system powered by **FastAPI**, **YOLOv8**, and **BLIP VQA**. This application captures video from a local camera, processes the feed in real-time without drawing bounding boxes (keeping the feed clean), and allows users to ask natural language questions about what is happening on screen using a Vision-Language Model.

## Features

- **Real-Time Video Streaming**: Streams local webcam feed to the browser via WebSockets.
- **Visual Question Answering (VQA)**: Ask questions about the current video frame and get intelligent answers powered by `Salesforce/blip-vqa-base`.
- **Clean Feed**: The raw video frame is streamed without bounding boxes to maintain high-quality visibility.
- **FastAPI Backend**: Asynchronous architecture allowing perception and reasoning to run simultaneously without blocking.
- **Docker Support**: Containerized for easy deployment.

## Tech Stack

- **Backend**: FastAPI, Uvicorn, WebSockets
- **AI Models**: 
  - Ultralytics YOLOv8 (`yolov8n.pt`)
  - Transformers BLIP (`Salesforce/blip-vqa-base`)
- **Frontend**: HTML/JS (served from `/frontend`)

## Installation

### Prerequisites

- Python 3.10+
- PyTorch (with CUDA support recommended for faster inference)

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/benny-daniel6/ai-video-analyzer.git
   cd ai-video-analyzer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python main.py
   ```
   The server will start on `http://localhost:8080`.

## Docker Deployment

You can run the application in a Docker container using the provided `Dockerfile`.

```bash
docker build -t vid-analyzer .
docker run -p 8080:8080 vid-analyzer
```

## Usage

1. Open your browser and navigate to `http://localhost:8080`.
2. Ensure your webcam is connected (it uses `video_source_index=0` by default).
3. The real-time video feed will appear on the page.
4. Use the input box to ask questions like:
   - *"What is the person holding?"*
   - *"How many cups are on the table?"*
   - *"What color is the shirt?"*

## Architecture Notes

- **Perception Service**: Runs on a separate thread, continuously capturing frames and updating a Key-Value (KV) Cache.
- **Reasoning Service**: Interrogates the latest cached frame with the BLIP VQA model when a user asks a question.
- **KV Cache**: Acts as a thread-safe data store to pass the latest frame data between the perception thread, reasoning service, and the WebSocket streaming endpoint.

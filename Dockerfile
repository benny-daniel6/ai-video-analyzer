# real-time-vqa/Dockerfile

# --- Stage 1: Build Stage ---
# Use a base image with Python pre-installed.
FROM python:3.10-slim as builder

# Set the working directory
WORKDIR /app

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
# First, copy only the requirements file to leverage Docker layer caching.
COPY requirements.txt .
# Install PyTorch for CPU first. For GPU, you would need a different base image
# and a different torch installation command. See Dockerfile notes below.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt


# --- Stage 2: Final Stage ---
# Use the same base image for a lean final image.
FROM python:3.10-slim

WORKDIR /app

# Copy system dependencies from the builder stage
COPY --from=builder /usr/lib/x86_64-linux-gnu/ /usr/lib/x86_64-linux-gnu/
COPY --from=builder /lib/x86_64-linux-gnu/ /lib/x86_64-linux-gnu/

# Copy the installed Python packages from the builder stage
COPY --from=builder /usr/local/lib/python3.10/site-packages/ /usr/local/lib/python3.10/site-packages/

# Copy the application source code
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
# Uvicorn is a production-grade ASGI server, as recommended in the handbook.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]


# --- NOTES FOR GPU (NVIDIA TENSORRT) DEPLOYMENT ---
# To build a GPU-enabled image for production (Phase 4), you would:
# 1. Use an NVIDIA base image: `FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04`
# 2. In the builder stage, install the GPU-enabled PyTorch:
#    `pip install torch --index-url https://download.pytorch.org/whl/cu118`
# 3. Install nvidia-tensorrt: `pip install nvidia-tensorrt`
# 4. Your application code in `main.py` would need to be modified to load the
#    optimized TensorRT engines instead of the raw PyTorch models.
# 5. When running the container, you must add the `--gpus all` flag:
#    `docker run --gpus all -p 8000:8000 your-image-name`
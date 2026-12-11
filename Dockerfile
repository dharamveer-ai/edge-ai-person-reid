# Edge-AI Room Occupancy & Person Re-ID - Docker image (CPU, Linux x86 5G server)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Kolkata

# System libraries for OpenCV, video streams (ffmpeg), InsightFace build, and time zone
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 ffmpeg tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first (much smaller than the default CUDA version)
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && pip install openvino onnxruntime

COPY . .

# Download YOLO11n and export it to OpenVINO inside the image (one time, at build)
RUN cd Python_Project \
    && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='openvino')"

EXPOSE 5000

CMD ["python", "dashboard.py"]

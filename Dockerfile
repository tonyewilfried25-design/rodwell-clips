FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HOME=/app/data/_models \
    WHISPER_MODEL=small

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    fonts-liberation \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Stop the build here if tracking or scene detection could not work
RUN python -c "import cv2; from scenedetect import open_video, SceneManager, ContentDetector; cv2.dnn.readNetFromTFLite"

# Speech model "small" is part of the image; base and medium download once into data/_models
RUN HF_HOME=/tmp/hf python -c "from faster_whisper.utils import download_model; download_model('small', output_dir='/opt/whisper-small')" && rm -rf /tmp/hf

COPY app.py .
COPY models ./models
COPY static ./static

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

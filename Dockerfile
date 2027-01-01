FROM python:3.12-slim

# System packages: Linux Stockfish + OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    stockfish \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt .

# Install CPU-only PyTorch first (keeps the Docker image small and fast to build)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user src ./src

EXPOSE 7860

CMD ["uvicorn", "src.app.server:app", "--host", "0.0.0.0", "--port", "7860"]

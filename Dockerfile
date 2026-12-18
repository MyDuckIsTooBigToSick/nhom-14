FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    NAMPM_HOST=0.0.0.0 \
    NAMPM_PORT=7860 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_DISABLE_XET=1

# System libraries required by RapidOCR / OpenCV and Pillow on Debian Slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 is standard for Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first (much smaller & faster on free HF Spaces 2 vCPU / 16GB RAM)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements_cloud.txt /app/requirements_cloud.txt
RUN pip install --no-cache-dir -r /app/requirements_cloud.txt

# Copy runtime application, frontend, checkpoints, and Vietnamese catalog
COPY src /app/src
COPY web_ui /app/web_ui
COPY checkpoints /app/checkpoints
COPY data/vn_lazada /app/data/vn_lazada

# Unpack pre-bundled catalog thumbnails if deployed as a single fast archive
RUN if [ -f /app/data/vn_lazada/images.tar.gz ]; then \
        tar -xzf /app/data/vn_lazada/images.tar.gz -C /app/data/vn_lazada && \
        rm -f /app/data/vn_lazada/images.tar.gz; \
    fi

# Prepare writable runtime directories owned by UID 1000
RUN mkdir -p /app/data/live_lake /app/data/clipped_items /app/data/cache \
             /app/checkpoints/versions /app/results /app/figures /app/report \
             /home/user/.cache/huggingface && \
    chown -R user:user /app /home/user

USER user
EXPOSE 7860

CMD ["uvicorn", "src.web_app:app", "--host", "0.0.0.0", "--port", "7860"]

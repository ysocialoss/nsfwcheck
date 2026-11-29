FROM python:3.12-slim AS base

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
# CPU-only PyTorch: the default CUDA build adds gigabytes and the API runs on CPU.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements.txt

# Download the models at build time and keep only what the API loads
# (the SigLIP2 text tower, 1.1 GB, is dropped after computing prompt embeddings).
FROM base AS models
COPY prepare_models.py .
# save_pretrained writes model.safetensors as 0600 root; the API runs as a non-root
# user, so make the models world-readable or loading fails.
RUN HF_HOME=/tmp/hf python prepare_models.py /app/models && rm -rf /tmp/hf \
 && chmod -R a+rX /app/models

FROM base
COPY --from=models /app/models /app/models
COPY . /app
ENV MODEL_DIR=/app/models HF_HUB_OFFLINE=1

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

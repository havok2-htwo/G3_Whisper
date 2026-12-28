# syntax=docker/dockerfile:1.7
#
# GENESIS Whisper Server — GPU transcription/diarization service.
# Target host: Linux + NVIDIA driver + nvidia-container-toolkit (RTX 5090 / sm_120 OK).
# The image ships NO models: they are downloaded from Hugging Face into the mounted
# /app/models volume on first use (the default Cohere Transcribe 2.0 model eagerly at
# warmup -- public, no HUGGINGFACE_TOKEN needed; ReDimNet2 at warmup as well).

############################  1) Frontend build  ############################
FROM node:22-bookworm-slim AS frontend
WORKDIR /build/frontend

# Install deps from the lockfile first (better layer caching).
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# Build the React/Vite admin dashboard -> /build/frontend/dist
COPY frontend/ ./
RUN npm run build


############################  2) Python runtime  ############################
FROM python:3.13-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/models/.hf \
    TORCH_HOME=/app/models/.torch
# numpy/scipy OpenBLAS starts one thread per core at import, each with a buffer it never
# touches; 4 threads are plenty for the few CPU BLAS calls here.
ENV OPENBLAS_NUM_THREADS=4

# System libraries:
#   ffmpeg         -> decode mp3/m4a/video containers SoundFile cannot read; also brings the
#                     libav* shared libs used by the media decoder
#   libsndfile1    -> soundfile / librosa
#   libsamplerate0 -> the `samplerate` resampler
#   build-essential-> g++/gcc toolchain torch.compile / Inductor uses to JIT-compile the CUDA
#                     kernel wrappers on first inference (the optional Whisper torch.compile).
#                     Without it Inductor raises "No working C++ compiler".
#   curl           -> container HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libsamplerate0 \
        build-essential \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch CUDA 12.8 wheels (bundle their own CUDA + cuDNN runtime; the host driver is
# injected by nvidia-container-toolkit). Pinned to the verified dev stack
# (torch 2.11.0+cu128 / Python 3.13); cu128 supports Blackwell / sm_120 (RTX 5090).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel && \
    pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128

# Application Python dependencies.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Application code + the built frontend.
COPY backend/ ./backend/
COPY testaudio/ ./testaudio/
COPY --from=frontend /build/frontend/dist ./frontend/dist

# Entrypoint seeds the Linux cache path /app/models into the first-start seed file
# (the built-in default is the Windows literal ".\\models"); the server applies the
# "24GB VRAM" tier plus that seed on first boot and writes the settings file itself.
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Run as non-root. Pre-create + own the volume mountpoints so the named volumes
# inherit `app` ownership on first mount.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/models /app/logs /app/frontend \
    && chown -R app:app /app
USER app

# 17861: optional HTTPS port (G3_TLS_ENABLED=1, off by default)
EXPOSE 7861 17861
VOLUME ["/app/models", "/app/logs"]

# First boot downloads the warmup model, so give startup a long grace period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=1200s --retries=5 \
    CMD curl -fsS http://localhost:7861/openapi.json >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "backend.genesis_whisper_server"]

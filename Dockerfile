# StereoScope — CPU-only runtime image (FastAPI + Jinja/HTMX UI + stereo_core)
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build

# libglib / libgl are needed by opencv-python-headless at import time on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    STEREOSCOPE_ROOT=/app \
    STEREOSCOPE_CONFIG_DIR=/app/configs \
    STEREOSCOPE_OUTPUT_DIR=/app/outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 stereoscope

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY configs ./configs
COPY samples ./samples
COPY models ./models
COPY src ./src
COPY README.md ./

RUN mkdir -p /app/outputs/jobs && chown -R stereoscope:stereoscope /app/outputs

USER stereoscope
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

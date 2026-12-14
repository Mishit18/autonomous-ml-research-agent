FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE docker/worker-requirements.lock ./
COPY src ./src
RUN python -m pip install --upgrade pip==26.3.1 && \
    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --requirement worker-requirements.lock && \
    python -m pip install --no-deps . && \
    addgroup --system --gid 65532 worker && \
    adduser --system --uid 65532 --gid 65532 --no-create-home worker && \
    mkdir -p /request /data/cache /output && \
    chown 65532:65532 /output

USER 65532:65532
ENTRYPOINT []

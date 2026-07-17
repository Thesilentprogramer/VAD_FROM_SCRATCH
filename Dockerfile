# Build context = repository root
# Works on Render (Docker) and local `docker run`
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Render injects PORT at runtime; default for local/HF-style runs
ENV PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY space/requirements.txt /app/space/requirements.txt
RUN pip install --no-cache-dir -r /app/space/requirements.txt

COPY src /app/src
COPY space /app/space
COPY assets /app/assets

WORKDIR /app/space
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]

# Multi-Agent Research Swarm — application image.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1

# onnxruntime (used by the default ChromaDB MiniLM embedder) needs libgomp1.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the application source.
COPY . .

EXPOSE 8000

# Default: serve the FastAPI app. To run a one-off CLI query instead:
#   docker compose run --rm app python main.py "your query"
#   docker compose run --rm app python main.py --preload
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

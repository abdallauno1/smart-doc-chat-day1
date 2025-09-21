
# Minimal production-ish image for the Day 1 backend
FROM python:3.11-slim

# Avoid interactive prompts and enable UTF-8
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps (you may add build tools if you compile dependencies)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY app ./app

EXPOSE 8000

# Default to OpenAI provider; override at runtime via env
ENV CHAT_MODEL=gpt-4o-mini \
    EMBEDDING_MODEL=text-embedding-3-small

# Start server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

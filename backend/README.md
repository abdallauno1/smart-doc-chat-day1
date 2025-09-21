
# Smart Document Chat — Day 1 (Backend)

Minimal FastAPI backend that exposes a `/ask` endpoint implementing a tiny RAG pipeline:
- chunk → embed → store (Chroma) → retrieve → synthesize (LLM)

**Day 1 scope**
- Ephemeral in-memory vector store (Chroma)
- Ad-hoc texts are passed in the request body (no persistent uploads yet)
- OpenAI (default) or "local" (Sentence-Transformers) embeddings
- When `provider="local"`, the system skips the LLM and returns the best retrieved chunk

---

## Quickstart

### 1) Python (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option A: OpenAI (recommended)
export OPENAI_API_KEY=sk-...

# Option B: Local embeddings only (no LLM call)
# export HF_HOME=~/.cache/huggingface  # optional cache path
# no OPENAI_API_KEY required

uvicorn app.main:app --reload --port 8000
```

Test with curl:
```bash
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who is the author?",
    "texts": ["This project was created by Abdalla Mady, a Software Developer & DevOps Engineer."],
    "top_k": 3,
    "provider": "openai"
  }' | jq .
```

### 2) Docker

```bash
docker build -t smart-doc-chat-day1:latest .
docker run --rm -p 8000:8000 -e OPENAI_API_KEY=sk-... smart-doc-chat-day1:latest
```

---

## API

### `POST /ask`
Request:
```json
{
  "question": "string",
  "texts": ["optional", "raw", "texts"],
  "top_k": 4,
  "provider": "openai"
}
```
Response:
```json
{
  "answer": "string",
  "sources": ["snippet1", "snippet2"]
}
```

### `GET /health`
Simple liveness probe.

---

## Next steps
- **Day 2**: persistent vector DB + `/upload` for PDF/TXT
- **Day 3**: Streamlit/React frontend (chat + PDF viewer)
- **Day 4**: Microservices split + CI/CD
- **Day 5**: Helm + Ingress + Secrets
- **Day 6**: Observability (Prom/Grafana) + logs

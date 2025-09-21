
# Smart Document Chat (RAG) — Day 1

This is Day 1 of a new AI project showcasing a modern RAG pipeline.
- Backend: **FastAPI + LangChain + ChromaDB**
- Endpoint: `POST /ask` (pass raw texts → get an answer + sources)
- Provider toggle: `provider="openai"` (default) or `"local"` (embeddings only)

**Roadmap**
- Day 2: persistent vector DB + file uploads
- Day 3: Streamlit/React UI
- Day 4: Microservices + CI/CD
- Day 5: Helm + Ingress
- Day 6: Observability

See `backend/README.md` for run instructions.

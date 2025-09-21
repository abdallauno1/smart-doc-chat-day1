
"""
FastAPI backend for Day 1 of "Smart Document Chat (RAG)".
Exposes /ask and /health endpoints. Minimal in-memory RAG using ChromaDB.
Comments are in English and written in a practical software-engineer tone.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
import os

from .rag import RagEngine

app = FastAPI(title="Smart Document Chat — Day 1", version="0.1.0")

# Basic CORS for quick local testing and later frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str = Field(..., description="Natural language question.")
    # For Day 1 we keep it simple: caller can pass raw texts to index per-request.
    # Day 2 will introduce a persistent vector DB + file upload endpoint.
    texts: List[str] = Field(default_factory=list, description="Optional list of raw documents to inject/index ad-hoc.")
    top_k: int = Field(default=4, ge=1, le=20, description="How many chunks to retrieve.")
    provider: Literal["openai", "local"] = Field(default="openai", description="LLM/embeddings provider toggle.")

class AskResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list, description="Source snippets used to answer.")

@app.get("/health")
def health():
    return {"status": "ok"}

# Initialize the RAG engine once per process; it can be re-used across requests.
rag_engine = RagEngine()

@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    # Minimal happy-path validation
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    try:
        answer, sources = rag_engine.answer(
            question=payload.question,
            texts=payload.texts,
            top_k=payload.top_k,
            provider=payload.provider,
        )
        return AskResponse(answer=answer, sources=sources)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        # In real life, log the stack trace with a proper logger (Day 4/5)
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

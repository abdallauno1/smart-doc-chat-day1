
"""
Minimal RAG engine for Day 1.
- Splits texts into chunks
- Embeds with OpenAI (default) or a local model (sentence-transformers)
- Stores and queries with Chroma (ephemeral, in-memory)
- Prompts an LLM (OpenAI) to produce the final answer
Day 2 will extract a persistent vector DB and add file uploads.
"""

import os
from typing import List, Tuple
import uuid

# LangChain building blocks
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document

# Embeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI  # requires OPENAI_API_KEY
from langchain_community.embeddings import HuggingFaceEmbeddings

# Chains
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser


DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))


class RagEngine:
    def __init__(self):
        # Text splitter config for fairly general docs
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""]
        )

        # Prompt for synthesis — keep it short and to the point
        self.prompt = PromptTemplate.from_template(
            """You are a helpful software assistant. Answer the user's question using ONLY the provided context.
If the answer is not in the context, say you don't know.
Keep the answer concise and factual.

Question: {question}

Context:
{context}

Answer:"""
        )

    def _embedding_fn(self, provider: str):
        provider = provider or "openai"
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set; either set it or use provider='local'.")
            return OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
        elif provider == "local":
            # Note: This downloads a model the first time. In container builds, pre-warm or mount cache as needed.
            model_name = os.getenv("HF_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            return HuggingFaceEmbeddings(model_name=model_name)
        else:
            raise ValueError(f"Unknown embeddings provider: {provider}")

    def _llm(self, provider: str):
        provider = provider or "openai"
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set; either set it or call with provider='local' and skip LLM.")
            return ChatOpenAI(model=DEFAULT_CHAT_MODEL, temperature=0)
        elif provider == "local":
            # Day 1 keeps it simple: for 'local' we skip LLM and just return the top context.
            # Day 3 could integrate a local LLM via Ollama or vLLM.
            return None
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def _build_vectorstore(self, texts: List[str], provider: str) -> Chroma:
        if not texts:
            raise ValueError("No texts provided to index. Pass Request.texts for Day 1.")
        docs = [Document(page_content=t) for t in texts]
        chunks = self.splitter.split_documents(docs)
        embeddings = self._embedding_fn(provider)
        # Ephemeral (in-memory) collection name to avoid collisions in concurrent calls
        collection_name = f"tmp-{uuid.uuid4().hex[:8]}"
        vs = Chroma.from_documents(documents=chunks, embedding=embeddings, collection_name=collection_name)
        return vs

    def _retrieve(self, vs: Chroma, question: str, top_k: int) -> List[Document]:
        return vs.similarity_search(question, k=top_k)

    def answer(self, question: str, texts: List[str], top_k: int = 4, provider: str = "openai"):
        vs = self._build_vectorstore(texts, provider=provider)
        docs = self._retrieve(vs, question, top_k=max(1, top_k))
        # Adatta k se l'indice ha meno chunk di quelli richiesti
        if len(docs) < top_k:
            top_k = len(docs)

        context = "\n\n---\n\n".join(d.page_content for d in docs)

        llm = self._llm(provider)
        # Se provider="local" o non abbiamo llm → best chunk
        if llm is None:
            best = docs[0].page_content if docs else "No relevant context found."
            return best, [d.page_content[:280] for d in docs]

        # Prova OpenAI; se fallisce (es. 429/quota), fallback a local
        try:
            chain = self.prompt | llm | StrOutputParser()
            answer = chain.invoke({"question": question, "context": context})
            return answer, [d.page_content[:280] for d in docs]
        except Exception as e:
            # Fallback “graceful”: usa il miglior chunk come risposta
            fallback = docs[0].page_content if docs else "No relevant context found."
            # (volendo potremmo loggare e includere meta, ma lo teniamo semplice per Day 1)
            return fallback, [d.page_content[:280] for d in docs]

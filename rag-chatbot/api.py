"""
api.py — FastAPI application

Endpoints:
- GET  /          → serves chat UI
- POST /chat      → RAG query
- GET  /persona   → full persona JSON
- GET  /stats     → pipeline stats
- GET  /health    → health check
- GET  /topics    → list all topic checkpoints
"""
import os
import json
import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load env
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
load_dotenv(".env")

from src.indexer import VectorStore
from src.rag_engine import answer_query

# Paths
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vector_store")
PERSONA_PATH = os.getenv("PERSONA_PATH", "./data/persona.json")
CHECKPOINTS_PATH = os.getenv("CHECKPOINTS_PATH", "./data/checkpoints.json")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Global state
store: Optional[VectorStore] = None
persona: Optional[dict] = None
checkpoints_meta: Optional[dict] = None
topic_checkpoints: list = []
hundred_checkpoints: list = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all data on startup."""
    global store, persona, checkpoints_meta, topic_checkpoints, hundred_checkpoints
    
    print("[API] Loading vector store...")
    try:
        store = VectorStore(persist_dir=VECTOR_STORE_PATH)
        stats = store.get_stats()
        print(f"[API] Vector store loaded: {stats}")
    except Exception as e:
        print(f"[API] Warning: Could not load vector store: {e}")
        store = None

    print("[API] Loading persona...")
    if os.path.exists(PERSONA_PATH):
        with open(PERSONA_PATH, "r") as f:
            persona = json.load(f)
        print("[API] Persona loaded.")
    else:
        print("[API] Warning: persona.json not found. Run pipeline.py first.")

    if os.path.exists(CHECKPOINTS_PATH):
        with open(CHECKPOINTS_PATH, "r") as f:
            checkpoints_meta = json.load(f)

    # Load topic checkpoints for /topics endpoint
    topic_path = "./data/topic_checkpoints.json"
    if os.path.exists(topic_path):
        with open(topic_path, "r") as f:
            topic_checkpoints = json.load(f)

    hundred_path = "./data/hundred_checkpoints.json"
    if os.path.exists(hundred_path):
        with open(hundred_path, "r") as f:
            hundred_checkpoints = json.load(f)

    print("[API] Ready!")
    yield
    print("[API] Shutting down.")


app = FastAPI(
    title="RAG Conversation Chatbot",
    description="A RAG system with topic checkpoints and user persona extraction",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Models ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: list = []


class ChatResponse(BaseModel):
    answer: str
    context_used: dict
    processing_time: float


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the chat UI."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "RAG Chatbot API is running. UI not found."})


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "vector_store": store is not None,
        "persona_loaded": persona is not None,
        "pipeline_stats": checkpoints_meta,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Answer a user query using RAG."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    start = time.time()

    # Get context info for response metadata
    context_used = {
        "topic_results": 0,
        "raw_results": 0,
        "persona_used": False,
    }

    if store:
        topic_hits = store.query_topics(req.message, n_results=3)
        raw_hits = store.query_raw(req.message, n_results=4)
        context_used["topic_results"] = len(topic_hits)
        context_used["raw_results"] = len(raw_hits)

    persona_keywords = ["person", "habit", "personality", "talk", "communicate", "who", "like", "enjoy"]
    context_used["persona_used"] = any(kw in req.message.lower() for kw in persona_keywords)

    answer = answer_query(
        query=req.message,
        store=store,
        persona=persona,
        chat_history=req.history,
    )

    return ChatResponse(
        answer=answer,
        context_used=context_used,
        processing_time=round(time.time() - start, 2),
    )


@app.get("/persona")
async def get_persona():
    """Return the extracted user persona."""
    if not persona:
        raise HTTPException(
            status_code=404,
            detail="Persona not yet built. Run pipeline.py first.",
        )
    return persona


@app.get("/stats")
async def get_stats():
    """Return pipeline statistics."""
    vector_stats = store.get_stats() if store else {}
    return {
        "pipeline": checkpoints_meta or {},
        "vector_store": vector_stats,
        "topic_checkpoints_count": len(topic_checkpoints),
        "hundred_checkpoints_count": len(hundred_checkpoints),
    }


@app.get("/topics")
async def get_topics(limit: int = 50, offset: int = 0):
    """Return topic checkpoints with pagination."""
    total = len(topic_checkpoints)
    page = topic_checkpoints[offset: offset + limit]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "topics": page,
    }


@app.get("/topics/{checkpoint_id}")
async def get_topic(checkpoint_id: str):
    """Return a specific topic checkpoint."""
    for cp in topic_checkpoints:
        if cp["checkpoint_id"] == checkpoint_id:
            return cp
    raise HTTPException(status_code=404, detail="Topic checkpoint not found")


@app.get("/hundreds")
async def get_hundreds(limit: int = 50, offset: int = 0):
    """Return 100-message checkpoints with pagination."""
    total = len(hundred_checkpoints)
    page = hundred_checkpoints[offset: offset + limit]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "checkpoints": page,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)

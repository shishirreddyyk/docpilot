"""FastAPI service wrapping the RAG pipeline, plus the web chat UI.

Run with:  uvicorn app.api:app --reload
Then open http://localhost:8000 in your browser, or POST to /ask directly.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.ingest import ingest as run_ingest
from app.rag import answer as run_answer

app = FastAPI(title="DocPilot RAG API")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class AskRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def chat_ui():
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest_endpoint():
    chunks = run_ingest()
    return {"chunks_indexed": chunks}


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    return run_answer(req.question)

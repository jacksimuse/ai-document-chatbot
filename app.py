# -*- coding: utf-8 -*-
"""문서 기반 AI 상담 챗봇 — FastAPI 서버.

실행:
  pip install -r requirements.txt
  uvicorn app:app --reload
  → http://localhost:8000

docs/ 폴더의 문서(md·txt·pdf)를 자동 인덱싱하며,
웹 UI에서 문서를 추가 업로드할 수도 있다.
"""
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from llm import generate_answer
from rag import DocumentIndex

BASE = Path(__file__).parent
DOCS_DIR = BASE / "docs"

app = FastAPI(title="문서 기반 AI 상담 챗봇")
index = DocumentIndex()


@app.on_event("startup")
def startup():
    DOCS_DIR.mkdir(exist_ok=True)
    index.build(DOCS_DIR)


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/status")
def status():
    return {"documents": index.sources, "chunks": len(index.chunks)}


@app.post("/api/ask")
def ask(q: Question):
    results = index.search(q.question, k=4)
    contexts = [{"source": c.source, "text": c.text, "score": s} for c, s in results]
    result = generate_answer(q.question, contexts)
    return {
        "answer": result["answer"],
        "mode": result["mode"],
        "sources": [
            {"source": c["source"], "score": c["score"], "snippet": c["text"][:160] + "…"}
            for c in contexts
        ],
    }


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    dest = DOCS_DIR / Path(file.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    index.add_file(dest)
    index.build()
    return {"ok": True, "documents": index.sources, "chunks": len(index.chunks)}

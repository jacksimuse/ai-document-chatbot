# -*- coding: utf-8 -*-
"""Level 3 — 상담 운영 시스템.

Level 2(문서 RAG 챗봇)에 '운영'을 더한다:
  · 모든 대화를 SQLite에 기록 (질문, 답변 모드, 매칭 점수, 시각)
  · 미답변 질문 자동 수집 → FAQ/문서 보강 대상 제안
  · 관리자 대시보드(/admin): 응답률, 질문 추이, 자주 묻는 키워드

실행:  uvicorn app_pro:app --reload  (level3_상담운영 폴더에서)
접속:  http://localhost:8000        (챗봇 — Level 2와 동일 UI)
       http://localhost:8000/admin  (관리자 대시보드)
"""
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))
from llm import generate_answer  # noqa: E402
from rag import DocumentIndex    # noqa: E402

DB = BASE / "chat_log.db"
app = FastAPI(title="상담 운영 시스템")
index = DocumentIndex()


def db():
    conn = sqlite3.connect(DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS chat_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, question TEXT, mode TEXT, top_score REAL, answered INTEGER)""")
    return conn


@app.on_event("startup")
def startup():
    index.build(ROOT / "docs")
    db().close()


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/admin")
def admin():
    return FileResponse(BASE / "admin.html")


@app.post("/api/ask")
def ask(q: Question):
    results = index.search(q.question, k=4)
    contexts = [{"source": c.source, "text": c.text, "score": s} for c, s in results]
    result = generate_answer(q.question, contexts)
    answered = int(result["mode"] != "no_match")

    conn = db()
    conn.execute("INSERT INTO chat_log (ts, question, mode, top_score, answered) VALUES (?,?,?,?,?)",
                 (datetime.now().isoformat(timespec="seconds"), q.question,
                  result["mode"], contexts[0]["score"] if contexts else 0, answered))
    conn.commit()
    conn.close()

    return {"answer": result["answer"], "mode": result["mode"],
            "sources": [{"source": c["source"], "score": c["score"],
                         "snippet": c["text"][:160] + "…"} for c in contexts]}


@app.get("/api/status")
def status():
    return {"documents": index.sources, "chunks": len(index.chunks)}


@app.get("/api/stats")
def stats():
    conn = db()
    rows = conn.execute("SELECT ts, question, answered FROM chat_log ORDER BY id DESC").fetchall()
    conn.close()

    total = len(rows)
    unanswered = [r for r in rows if not r[2]]
    words = Counter()
    for _, q, _ in rows:
        words.update(w for w in re.findall(r"[가-힣]{2,}", q)
                     if w not in ("어떻게", "얼마", "언제", "가능", "인가요", "하나요"))

    return {
        "total": total,
        "answered": total - len(unanswered),
        "answer_rate": round((total - len(unanswered)) / total * 100, 1) if total else 0,
        "top_keywords": words.most_common(8),
        "unanswered": [{"ts": r[0], "question": r[1]} for r in unanswered[:20]],
        "recent": [{"ts": r[0], "question": r[1], "answered": bool(r[2])} for r in rows[:15]],
    }

# -*- coding: utf-8 -*-
"""RAG 검색 엔진 — 문서 로딩, 청킹, BM25 기반 검색.

한국어 형태소 분석기 없이도 잘 동작하도록 '단어 + 2글자 조각(bigram)'
혼합 토크나이저를 사용한다. 임베딩 벡터 검색으로 교체하기 쉽게
Index 인터페이스(build/search)를 분리해 두었다.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNK_SIZE = 600      # 청크 최대 글자 수
CHUNK_OVERLAP = 120   # 청크 간 중첩 글자 수


@dataclass
class Chunk:
    text: str
    source: str   # 파일명
    order: int    # 문서 내 순서


def tokenize(text):
    """단어 토큰 + 한글 bigram — 조사·어미 변형에 강한 매칭."""
    text = text.lower()
    words = re.findall(r"[가-힣a-z0-9]+", text)
    tokens = list(words)
    for w in words:
        if re.match(r"[가-힣]", w) and len(w) >= 2:
            tokens.extend(w[i:i + 2] for i in range(len(w) - 1))
    return tokens


def load_text(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def _split_sections(text):
    """마크다운 제목(#, ##…) 기준으로 섹션 분할 — 주제 단위 검색 정밀도 향상."""
    sections, buf = [], []
    for line in text.splitlines():
        if re.match(r"^#{1,4}\s", line) and buf:
            sections.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)
    if buf:
        sections.append("\n".join(buf).strip())
    return [s for s in sections if s]


def chunk_text(text, source):
    """섹션(제목) 경계 우선, 그 안에서 CHUNK_SIZE 이내로 분할."""
    chunks = []
    for sec in _split_sections(text):
        while len(sec) > CHUNK_SIZE:
            chunks.append(sec[:CHUNK_SIZE])
            sec = sec[CHUNK_SIZE - CHUNK_OVERLAP:]
        if sec.strip():
            chunks.append(sec.strip())
    return [Chunk(text=c, source=source, order=i) for i, c in enumerate(chunks)]


class DocumentIndex:
    def __init__(self):
        self.chunks = []
        self._bm25 = None

    @property
    def sources(self):
        return sorted({c.source for c in self.chunks})

    def add_file(self, path):
        self.chunks = [c for c in self.chunks if c.source != path.name]  # 재업로드 시 교체
        self.chunks.extend(chunk_text(load_text(path), path.name))

    def build(self, doc_dir=None):
        if doc_dir:
            for path in sorted(Path(doc_dir).glob("*")):
                if path.suffix.lower() in (".txt", ".md", ".pdf"):
                    self.add_file(path)
        if self.chunks:
            self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search(self, query, k=4):
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c, round(float(s), 2)) for c, s in ranked[:k] if s > 0]

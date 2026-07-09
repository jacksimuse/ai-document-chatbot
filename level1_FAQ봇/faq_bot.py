# -*- coding: utf-8 -*-
"""Level 1 — FAQ 매칭 챗봇.

faq.csv에 정리된 질문-답변 쌍에서 가장 가까운 답을 찾아준다.
LLM 불필요, API 비용 0원, 답변이 항상 검수된 내용 그대로 나간다.

  python faq_bot.py            # 대화 모드
  python faq_bot.py --demo     # 데모 질문 자동 실행
"""
import csv
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE.parent))
from rag import tokenize  # noqa: E402 — 상위 레벨과 동일한 한국어 토크나이저 재사용

MATCH_THRESHOLD = 1.5  # 이 점수 미만이면 "모르겠다"고 답한다 (지어내지 않음)


class FaqBot:
    def __init__(self, faq_path: Path = BASE / "faq.csv"):
        with open(faq_path, encoding="utf-8") as f:
            self.faqs = list(csv.DictReader(f))
        # 대표질문·유사질문에 가중치(2배) — 답변 본문보다 질문 매칭을 우선
        self._bm25 = BM25Okapi([
            tokenize(f"{r['질문']} {r['유사질문']} {r['질문']} {r['유사질문']} {r['답변']}")
            for r in self.faqs
        ])

    def reply(self, question: str) -> dict:
        scores = self._bm25.get_scores(tokenize(question))
        best = max(range(len(scores)), key=lambda i: scores[i])
        if scores[best] < MATCH_THRESHOLD:
            return {"answer": "죄송합니다, 해당 내용은 준비된 답변이 없습니다. 고객센터(1544-0000)로 연락 주시면 도와드리겠습니다.",
                    "matched": None, "score": round(float(scores[best]), 2)}
        return {"answer": self.faqs[best]["답변"],
                "matched": self.faqs[best]["질문"], "score": round(float(scores[best]), 2)}


def main():
    bot = FaqBot()
    print(f"FAQ 챗봇 시작 (등록 답변 {len(bot.faqs)}개)\n")

    if "--demo" in sys.argv:
        for q in ["반품하고 싶어요", "택배 언제 와요?", "에이에스 되나요?", "포인트 사용법 알려줘"]:
            r = bot.reply(q)
            print(f"Q: {q}")
            print(f"A: {r['answer']}")
            print(f"   (매칭: {r['matched']}, 점수: {r['score']})\n")
        return

    while True:
        q = input("질문 (종료: q) > ").strip()
        if q.lower() == "q":
            break
        r = bot.reply(q)
        print(f"→ {r['answer']}\n")


if __name__ == "__main__":
    main()

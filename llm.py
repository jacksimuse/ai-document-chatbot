# -*- coding: utf-8 -*-
"""답변 생성 모듈.

- ANTHROPIC_API_KEY 설정 시: Claude API로 문서 기반 답변 생성 (권장)
- 미설정 시: 검색된 문서 원문을 그대로 보여주는 '문서 검색 모드'로 동작
  → API 키 없이도 데모가 완전히 작동한다.
"""
import os

SYSTEM_PROMPT = (
    "당신은 회사 문서 기반 고객 상담 챗봇입니다. 규칙:\n"
    "1. 반드시 제공된 문서 내용에 근거해서만 답하세요.\n"
    "2. 문서에 없는 내용은 '문서에서 해당 내용을 찾지 못했습니다. 상담원 연결을 도와드릴까요?'라고 답하세요.\n"
    "3. 답변은 친절한 한국어로, 3~5문장 이내로 간결하게.\n"
    "4. 추측하거나 지어내지 마세요."
)


def generate_answer(question: str, contexts: list[dict]) -> dict:
    """contexts: [{"source": 파일명, "text": 청크 내용, "score": 점수}]"""
    if not contexts:
        return {
            "answer": "문서에서 관련 내용을 찾지 못했습니다. 질문을 조금 바꿔서 다시 시도해 보세요.",
            "mode": "no_match",
        }

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        return _claude_answer(question, contexts, api_key)
    return _fallback_answer(contexts)


def _claude_answer(question: str, contexts: list[dict], api_key: str) -> dict:
    import anthropic

    docs = "\n\n".join(
        f"[문서 {i+1}: {c['source']}]\n{c['text']}" for i, c in enumerate(contexts)
    )
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"<문서>\n{docs}\n</문서>\n\n고객 질문: {question}",
        }],
    )
    return {"answer": msg.content[0].text, "mode": "claude"}


def _fallback_answer(contexts: list[dict]) -> dict:
    top = contexts[0]
    answer = (
        f"📄 문서에서 찾은 관련 내용입니다 (출처: {top['source']}):\n\n{top['text']}\n\n"
        "※ 현재 '문서 검색 모드'로 동작 중입니다. ANTHROPIC_API_KEY를 설정하면 "
        "AI가 문서를 읽고 자연스러운 문장으로 답변합니다."
    )
    return {"answer": answer, "mode": "search_only"}

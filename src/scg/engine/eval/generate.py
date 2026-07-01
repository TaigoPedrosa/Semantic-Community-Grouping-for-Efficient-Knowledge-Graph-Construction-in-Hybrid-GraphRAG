from __future__ import annotations

from openai import OpenAI

_SYSTEM = (
    "Answer the question using only the provided context. Be concise and factual. "
    "If the context does not contain the answer, say what it does support and nothing more."
)


def answer(question: str, contexts: list[str], *, client: OpenAI, model: str) -> str:
    context_block = "\n".join(f"- {c}" for c in contexts)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip()

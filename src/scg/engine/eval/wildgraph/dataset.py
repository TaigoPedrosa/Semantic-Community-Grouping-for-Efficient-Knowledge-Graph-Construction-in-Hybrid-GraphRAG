from __future__ import annotations

import json
from dataclasses import dataclass

from scg.engine.eval.wildgraph import paths


@dataclass
class WGBQuestion:
    question: str
    question_type: str
    answer: str
    gold_statements: list[str]
    ref_urls: list[str]


def load_reference_pages() -> list[tuple[str, str]]:
    pages = sorted(paths.REFERENCE_PAGES_DIR.glob("*.txt"), key=lambda p: p.name)
    return [(p.stem, p.read_text(encoding="utf-8")) for p in pages]


def load_questions() -> list[WGBQuestion]:
    results: list[WGBQuestion] = []
    with paths.QUESTIONS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qt_raw = r["question_type"]
            qt = qt_raw[0] if isinstance(qt_raw, list) else qt_raw
            results.append(
                WGBQuestion(
                    question=r["question"],
                    question_type=qt,
                    answer=r.get("answer") or "",
                    gold_statements=r.get("gold_statements") or [],
                    ref_urls=r.get("ref_urls") or [],
                )
            )
    return results


def gold_rows_for_eval(questions: list[WGBQuestion]) -> list[dict]:
    rows: list[dict] = []
    for q in questions:
        if q.question_type == "summary":
            rows.append(
                {
                    "question": q.question,
                    "question_type": ["summary"],
                    "gold_statements": q.gold_statements,
                    "answer": " ".join(q.gold_statements),
                }
            )
        else:
            rows.append(
                {
                    "question": q.question,
                    "question_type": [q.question_type],
                    "answer": q.answer,
                }
            )
    return rows

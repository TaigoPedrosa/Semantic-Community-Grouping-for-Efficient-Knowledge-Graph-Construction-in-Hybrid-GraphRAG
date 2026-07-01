import json
from pathlib import Path


def write_predictions(records: list[dict], path: Path) -> None:
    rows = [
        {
            "question": r["question"],
            "pred_answer": r["answer"],
            "question_type": (
                r["question_type"] if isinstance(r.get("question_type"), list)
                else [r["question_type"]] if isinstance(r.get("question_type"), str)
                else []
            ),
        }
        for r in records
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")


def write_gold(rows: list[dict], path: Path) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")

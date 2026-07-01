from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[5]  # repo root (src/scg/engine/eval/wildgraph/paths.py)
WGB_DIR = Path(os.environ.get("WGB_DIR", str(_REPO_ROOT / "benchmark" / "wildgraphbench" / "repo")))
WGB_VENV_PY = WGB_DIR / ".venv" / "bin" / "python"
EVAL_PY = WGB_DIR / "tools" / "eval.py"
TOPIC_DIR = WGB_DIR / "corpus" / "people" / "Donald Trump"
REFERENCE_PAGES_DIR = TOPIC_DIR / "reference_pages"
QUESTIONS_PATH = WGB_DIR / "QA" / "people" / "questions.jsonl"
STATEMENTS_DIR = WGB_DIR / "statements" / "people"

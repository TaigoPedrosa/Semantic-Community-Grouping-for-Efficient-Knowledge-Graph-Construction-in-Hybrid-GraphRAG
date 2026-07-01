from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from scg.engine.eval.wildgraph import paths


def build_eval_cmd(
    gold_path: Path,
    pred_path: Path,
    outdir: Path,
    *,
    model: str,
) -> list[str]:
    return [
        str(paths.WGB_VENV_PY),
        str(paths.EVAL_PY),
        "--gold",
        str(gold_path),
        "--pred",
        str(pred_path),
        "--outdir",
        str(outdir),
    ]


def run_eval(
    gold_path: Path,
    pred_path: Path,
    outdir: Path,
    *,
    model: str = "gpt-5-mini",
    base_url: str | None = None,
) -> dict:
    cmd = build_eval_cmd(gold_path, pred_path, outdir, model=model)
    env = os.environ.copy()
    env["EVAL_MODEL"] = model
    env["EVAL_BASE_URL"] = base_url or "http://localhost:8080/v1"
    env["EVAL_API_KEY"] = os.environ.get("LLM_API_KEY", "local-proxy")
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=str(paths.WGB_DIR), check=True, env=env)
    return json.loads((outdir / "report2.json").read_text())

from __future__ import annotations

import os

from openai import OpenAI

from scg.spark.config import SparkPipelineConfig


def proxy_client(cfg: SparkPipelineConfig, tag: str) -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY", "sk-proxy")
    return OpenAI(base_url=cfg.proxy_base_url, api_key=key,
                  default_headers={"x-scg-run": f"{cfg.audit_tag_prefix}-{tag}"})

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    load_dotenv(find_dotenv(usecwd=True))
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])

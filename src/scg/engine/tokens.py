from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

TokenMethod = Literal["tiktoken", "chars"]


@lru_cache(maxsize=8)
def _encoding(name: str):  # noqa: ANN202  (tiktoken.Encoding, imported lazily)
    import tiktoken

    return tiktoken.get_encoding(name)


class TokenCounter(BaseModel):
    method: TokenMethod = "tiktoken"
    encoding: str = "cl100k_base"
    chars_per_token: float = 4.0

    def count(self, text: str) -> int:
        if self.method == "chars":
            return round(len(text) / self.chars_per_token)
        try:
            return len(_encoding(self.encoding).encode(text))
        except Exception:
            return round(len(text) / self.chars_per_token)

    def count_many(self, texts: list[str]) -> int:
        return sum(self.count(text) for text in texts)

    def truncate(self, text: str, max_tokens: int) -> str:
        if self.method == "chars":
            return text[: int(max_tokens * self.chars_per_token)]
        try:
            encoding = _encoding(self.encoding)
            tokens = encoding.encode(text)
            return encoding.decode(tokens[:max_tokens]) if len(tokens) > max_tokens else text
        except Exception:
            return text[: int(max_tokens * self.chars_per_token)]

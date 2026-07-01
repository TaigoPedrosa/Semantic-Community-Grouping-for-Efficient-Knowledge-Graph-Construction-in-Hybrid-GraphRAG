from __future__ import annotations

import re

from scg.engine.types import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def bound_chunks(blocks: list[Chunk], max_block_tokens: int) -> list[Chunk]:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    out: list[Chunk] = []
    for b in blocks:
        ids = enc.encode(b.text, disallowed_special=())
        if len(ids) <= max_block_tokens:
            out.append(b)
            continue
        out.extend(
            Chunk(id=f"{b.id}_s{j}", doc_id=b.doc_id,
                  text=enc.decode(ids[start:start + max_block_tokens]),
                  order=b.order, page=b.page, parent_path=b.parent_path)
            for j, start in enumerate(range(0, len(ids), max_block_tokens))
        )
    return out


def markdown_to_chunks(text: str, *, doc_id: str) -> list[Chunk]:
    lines = text.splitlines(keepends=True)
    sections: list[tuple[list[str], list[str]]] = []
    stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_parent: list[str] = []

    for line in lines:
        m = _HEADING.match(line.rstrip("\n"))
        if m:
            sections.append((current_parent, current_lines))
            level = len(m.group(1))
            title = m.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            current_parent = [t for _, t in stack]
            stack.append((level, title))
            current_lines = [line]
        else:
            current_lines.append(line)

    sections.append((current_parent, current_lines))

    chunks: list[Chunk] = []
    order = 0
    for parent_path, block_lines in sections:
        if not block_lines:
            continue
        chunk = Chunk(
            id=f"{doc_id}:s{order}",
            doc_id=doc_id,
            text="".join(block_lines),
            order=order,
            parent_path=parent_path,
        )
        chunks.append(chunk)
        order += 1

    return chunks

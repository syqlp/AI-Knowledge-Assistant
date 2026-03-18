from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_id: int
    start_char: int
    end_char: int
    paragraph_id: int


_PARA_SPLIT_RE = re.compile(r"\n\s*\n+", re.MULTILINE)


def _clean(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def chunk_text(
    text: str,
    *,
    target_chars: int = 900,
    overlap_chars: int = 200,
    min_chars: int = 200,
) -> List[Chunk]:
    """
    段落边界 + 滑动窗口 Chunk：
    - 优先按空行切段落
    - 段落过长时再做滑动窗口切分
    - 段落较短时尝试合并到接近 target_chars
    """
    raw = text or ""
    if not raw.strip():
        return []

    paragraphs = [p for p in _PARA_SPLIT_RE.split(raw) if p and p.strip()]

    chunks: List[Chunk] = []
    chunk_id = 0
    cursor = 0  # 近似 char 偏移（用于调试/溯源，不追求完全精确）

    def emit(txt: str, start: int, end: int, para_id: int):
        nonlocal chunk_id
        cleaned = _clean(txt)
        if len(cleaned) < min_chars:
            return
        chunks.append(
            Chunk(
                text=cleaned,
                chunk_id=chunk_id,
                start_char=start,
                end_char=end,
                paragraph_id=para_id,
            )
        )
        chunk_id += 1

    buf = ""
    buf_start = 0
    buf_para_id = 0

    for para_id, para in enumerate(paragraphs):
        p = para.strip()
        if not p:
            cursor += len(para) + 2
            continue

        # 超长段落：滑窗切
        if len(p) > target_chars * 1.5:
            # 先把缓冲区吐出去，避免混入长段
            if buf:
                emit(buf, buf_start, buf_start + len(buf), buf_para_id)
                buf = ""

            step = max(1, target_chars - overlap_chars)
            i = 0
            while i < len(p):
                window = p[i : i + target_chars]
                emit(window, cursor + i, cursor + min(i + target_chars, len(p)), para_id)
                i += step
            cursor += len(para) + 2
            continue

        # 正常段落：尽量按段落合并到 target_chars
        if not buf:
            buf_start = cursor
            buf_para_id = para_id
            buf = p
        else:
            candidate = buf + "\n\n" + p
            if len(candidate) <= target_chars:
                buf = candidate
            else:
                emit(buf, buf_start, buf_start + len(buf), buf_para_id)
                buf_start = cursor
                buf_para_id = para_id
                buf = p

        cursor += len(para) + 2

    if buf:
        emit(buf, buf_start, buf_start + len(buf), buf_para_id)

    return chunks


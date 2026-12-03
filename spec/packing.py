"""Token-budget packing (Section 3.2 of the paper).

A unit costs the o200k_base tokens of the line it occupies in the reader prompt, ``"[10] {title}: {text}\\n"``.
Packing is first-fit in ranked order: a unit that does not fit in the remaining budget is skipped and packing
continues with the next unit; delivered units keep their ranked order.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

_ENC = None


def unit_tokens(title: str, text: str) -> int:
    """o200k_base cost of one evidence line (requires ``tiktoken``)."""
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("o200k_base")
    return len(_ENC.encode(f"[10] {title}: {text}\n"))


def pack(ranked: Iterable[dict], budget: int | None) -> list[dict]:
    """First-fit packing of ranked units (each with a ``tokens`` field). ``budget=None`` returns all units."""
    ranked = list(ranked)
    if budget is None:
        return ranked
    out, used = [], 0
    for u in ranked:
        if used + u["tokens"] <= budget:
            out.append(u)
            used += u["tokens"]
    return out


def used_tokens(units: Sequence[dict]) -> int:
    return sum(u["tokens"] for u in units)

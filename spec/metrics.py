"""Coverage and ranking metrics.

Gold support is sentence-level on HotpotQA and 2WikiMultiHopQA and annotated-paragraph-level on MuSiQue and on
IRCoT pools (``record["unit_level"]``, ``record["gold"]``).
"""
from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np


def unit_key(u: dict, level: str) -> str:
    return u["sentence_id"] if level == "sentence" else u["paragraph_id"]


def complete_support(delivered: list[dict], gold, level: str) -> bool:
    """CS@B for one question: every gold unit is among the delivered units."""
    gold = set(gold)
    return bool(gold) and gold <= {unit_key(u, level) for u in delivered}


def deliverable(pool: list[dict], gold, level: str, budget: int) -> bool:
    """Deliverable ceiling: all gold units are in the pool and their cheapest copies fit together in the budget.
    For paragraph-level gold the cost of a paragraph is its cheapest pool unit."""
    gold = set(gold)
    if not gold:
        return False
    best: dict[str, int] = {}
    for u in pool:
        k = unit_key(u, level)
        if k in gold:
            best[k] = min(best.get(k, 10 ** 9), u["tokens"])
    return set(best) == gold and sum(best.values()) <= budget


def late_gold_pairs(pool: list[dict], gold, level: str, field: str) -> list[tuple[float, float]]:
    """(gold, non-gold) score pairs where the gold unit was admitted at a later step than the non-gold unit."""
    gold = set(gold)
    act = [u for u in pool if u["admitted"]]
    pairs = []
    for g in act:
        if unit_key(g, level) not in gold:
            continue
        for n in act:
            if unit_key(n, level) in gold or g["admit_step"] <= n["admit_step"]:
                continue
            pairs.append((g[field], n[field]))
    return pairs


def auc(pairs) -> float:
    a = np.asarray(pairs, float)
    if not len(a):
        return float("nan")
    return float(np.mean((a[:, 0] > a[:, 1]) + 0.5 * (a[:, 0] == a[:, 1])))


# ----------------------------------------------------------------------------- answers (EAGER evaluation code)
_ARTICLES = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    return " ".join(_ARTICLES.sub(" ", text.casefold().translate(_PUNCT)).split())


def conacc(prediction: str, references) -> float:
    """Containment accuracy: a normalised reference occurs in the normalised prediction.
    The paper's ConAcc passes only the canonical answer; aliases enter Alias-F1 and EM only."""
    p = normalize_answer(prediction or "")
    return float(any((normalize_answer(r) in p) if normalize_answer(r) else not p for r in references))


def exact_match(prediction: str, references) -> float:
    return float(any(normalize_answer(prediction or "") == normalize_answer(r) for r in references))


def token_f1(prediction: str, reference: str) -> float:
    p, g = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not p or not g:
        return float(p == g)
    m = sum((Counter(p) & Counter(g)).values())
    if m == 0:
        return 0.0
    pr, rc = m / len(p), m / len(g)
    return 2 * pr * rc / (pr + rc)


def alias_f1(prediction: str, references) -> float:
    return max(token_f1(prediction or "", r) for r in references)

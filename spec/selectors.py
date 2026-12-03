"""Selectors: each maps a pool (list of unit dicts) to a ranked list; delivery = ``pack(ranked, budget)``.

Unit fields used (names as in the released pools, ``data/pools/*.jsonl.gz``):
  rank           position in the retriever's terminal pool (retrieval order; ties are broken by it everywhere)
  admitted       True if a retrieval step admitted the unit, False for completion units added afterwards
  admit_step     index of the admitting step
  paragraph_id   source paragraph
  s_adm          admission score cached by the retriever (Qwen3-Reranker-0.6B on the step query, + title bonus)
  s_adm_nobonus  the same score without the 0.1 title-match bonus
  s_q_colon      R(q, "title: text")          -> Q, Q+P (final reranking step of Ammann et al.)
  s_q            R(q, "title [SEP] text")     -> M-q, M-q-C
  s_joint        R(q_J, "title [SEP] text")   -> SPEC-J
  s_steps        [R(s_t, "title [SEP] text") for each distinct step query s_t] -> CombMAX
  s_qe           R(q + query2doc passage, .)  -> QE
  s_shuf         R(q + another question's trajectory, .) -> shuffled control
  s_noH          R(q + own step queries, without intermediate answers, .)   (SC only)
  s_prfT/s_prfU  pool pseudo-relevance feedback controls (trajectory-free)
R is Qwen3-Reranker-0.6B (``spec.scoring``).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence


def joint_query(question: str, step_queries: Sequence[str], intermediate_answers: Sequence[str] = ()) -> str:
    """q_J = q (+) distinct step queries (exact-match de-duplication, first occurrence kept) (+) intermediate answers.

    The question is always prepended, so it appears twice when the first step query repeats it (as with the
    EAGER IQ controller). Pass ``intermediate_answers=()`` to omit H_T (recommended for new deployments: it does
    not contribute to the gain, Section 7.4).
    """
    steps = list(dict.fromkeys(s for s in step_queries if s))
    return " ".join([question, *steps, *intermediate_answers])


def _key(u, field):
    return (-u[field], u["rank"])


def by_score(field: str) -> Callable[[list[dict]], list[dict]]:
    """Untiered ("compete"): every unit ranked by one score."""
    return lambda pool: sorted(pool, key=lambda u: _key(u, field))


def tiered(field: str) -> Callable[[list[dict]], list[dict]]:
    """Admitted units ranked by ``field``; completion units after them in retrieval order ("last")."""
    def f(pool):
        act = sorted((u for u in pool if u["admitted"]), key=lambda u: _key(u, field))
        rest = sorted((u for u in pool if not u["admitted"]), key=lambda u: u["rank"])
        return act + rest
    return f


def compete2(admitted_field: str, completion_field: str):
    """Untiered, admitted units scored by one field and completion units by another."""
    return lambda pool: sorted(
        pool, key=lambda u: (-(u[admitted_field] if u["admitted"] else u[completion_field]), u["rank"]))


def paragraph_first(ranked: list[dict]) -> list[dict]:
    """Paragraph diversity: the best unit of each paragraph first, then the rest, both in ranked order."""
    seen, first, rest = set(), [], []
    for u in ranked:
        (first if u["paragraph_id"] not in seen else rest).append(u)
        seen.add(u["paragraph_id"])
    return first + rest


def combmax(pool: list[dict]) -> list[dict]:
    """CombMAX fusion: max of R(x, c) over the question and every step query, all units ranked together."""
    def s(u):
        return max([u["s_q"], *u.get("s_steps", [])])
    return sorted(pool, key=lambda u: (-s(u), u["rank"]))


def provence_order(pool: list[dict], order: Sequence[int]) -> list[dict]:
    """Provence ordering as released (unit indices into the pool, kept sentences first)."""
    by_rank = sorted(pool, key=lambda u: u["rank"])
    return [by_rank[i] for i in order]


spec_j = by_score("s_joint")                 # SPEC-J (primary): R(q_J, c), untiered
spec_c = tiered("s_adm")                     # SPEC-C: cached admission score, completion units last

SELECTORS: dict[str, Callable[[list[dict]], list[dict]]] = {
    "Orig": lambda p: sorted(p, key=lambda u: u["rank"]),
    "Q": by_score("s_q_colon"),
    "Q+P": lambda p: paragraph_first(by_score("s_q_colon")(p)),
    "M-q": tiered("s_q"),
    "QE": by_score("s_qe"),
    "SPEC-C": spec_c,
    "SPEC-J": spec_j,
    # ablations / factorial (Table 6)
    "M-q-C": by_score("s_q"),
    "M-adm": tiered("s_adm_nobonus"),
    "M-adm-C": compete2("s_adm_nobonus", "s_q"),
    "SPEC-J-T": tiered("s_joint"),
    "SPEC-J+P": lambda p: paragraph_first(spec_j(p)),
    "CombMAX": combmax,
    "Shuffled": by_score("s_shuf"),
    "SPEC-J-noH": by_score("s_noH"),
    "Steps-only": by_score("s_steps_only"),
    "PRF-T": by_score("s_prfT"),
    "PRF-U": by_score("s_prfU"),
}
# IRCoT pools have no admission tiers: Q, QE and SPEC-J are all untiered on R(., "title [SEP] text").
IRCOT_SELECTORS = {"Orig": SELECTORS["Orig"], "Q": by_score("s_q"), "QE": by_score("s_qe"), "SPEC-J": spec_j}


def order(pool: list[dict], selector: str, record: dict | None = None) -> list[dict]:
    if selector == "Provence":
        return provence_order(pool, record["provence"]["order"])
    if record is not None and record.get("retriever") == "ircot":
        return IRCOT_SELECTORS[selector](pool)
    return SELECTORS[selector](pool)

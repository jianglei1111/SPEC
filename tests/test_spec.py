import math

from spec import joint_query, pack
from spec.metrics import auc, complete_support, conacc, deliverable, late_gold_pairs
from spec.selectors import SELECTORS
from spec.stats import holm, mcnemar


def unit(i, sid, pid, tok, admitted=True, step=0, **s):
    return {"id": sid, "sentence_id": sid, "paragraph_id": pid, "title": pid, "text": sid, "tokens": tok,
            "rank": i, "admitted": admitted, "admit_step": step if admitted else None, **s}


def test_joint_query_dedup_and_question_first():
    q = "Who?"
    assert joint_query(q, ["Who?", "a", "a", "", "b"]) == "Who? Who? a b"
    assert joint_query(q, ["a"], ["x"]) == "Who? a x"


def test_pack_first_fit_skips_and_continues():
    us = [{"tokens": 5}, {"tokens": 10}, {"tokens": 3}]
    assert [u["tokens"] for u in pack(us, 9)] == [5, 3]
    assert len(pack(us, None)) == 3


def test_selectors_order_and_tiers():
    pool = [unit(0, "s0", "p0", 1, s_joint=0.1, s_adm=0.9, s_q=0.5, s_q_colon=0.5),
            unit(1, "s1", "p1", 1, s_joint=0.9, s_adm=0.2, s_q=0.1, s_q_colon=0.1),
            unit(2, "s2", "p2", 1, admitted=False, s_joint=0.5, s_adm=None, s_q=0.9, s_q_colon=0.9)]
    assert [u["id"] for u in SELECTORS["SPEC-J"](pool)] == ["s1", "s2", "s0"]
    assert [u["id"] for u in SELECTORS["SPEC-C"](pool)] == ["s0", "s1", "s2"]  # completion units last
    assert [u["id"] for u in SELECTORS["M-q"](pool)] == ["s0", "s1", "s2"]
    assert [u["id"] for u in SELECTORS["Q"](pool)] == ["s2", "s0", "s1"]


def test_coverage_ceiling_and_late_gold():
    pool = [unit(0, "a", "p", 4, step=0, f=0.9), unit(1, "b", "p", 2, step=0, f=0.8), unit(2, "g", "q", 3, step=1, f=0.5)]
    assert complete_support(pool[:1] + pool[2:], {"a", "g"}, "sentence")
    assert not complete_support(pool[:2], {"a", "g"}, "sentence")
    assert deliverable(pool, {"p", "q"}, "paragraph", 5)  # cheapest unit of paragraph p costs 2
    assert not deliverable(pool, {"p", "q"}, "paragraph", 4)
    pairs = late_gold_pairs(pool, {"g"}, "sentence", "f")
    assert pairs == [(0.5, 0.9), (0.5, 0.8)] and auc(pairs) == 0.0
    assert math.isnan(auc([]))


def test_answers_and_stats():
    assert conacc("It is The Paris.", ["paris"]) == 1.0
    assert conacc("London", ["Paris", "City of Light"]) == 0.0
    assert mcnemar([1, 1, 0], [0, 1, 0]) == {"wins": 1, "losses": 0, "p": 1.0}
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]

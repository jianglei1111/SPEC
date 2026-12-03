"""Apply SPEC-J to your own multi-step retrieval trajectory.

Input: the question, the step queries your retriever issued (in order), optionally its intermediate answers, and
the terminal pool of units (title, text). Output: the units to put in the reader prompt under a token budget.

    pip install -e ".[score]"
    python examples/apply_spec.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spec import joint_query, pack, spec_j, unit_tokens  # noqa: E402
from spec.scoring import QwenScorer  # noqa: E402

# toy, fictional example
question = "Where was the director of the film The Glass Orchard born?"
step_queries = ["Who directed The Glass Orchard?", "Where was Mira Sol born?"]
pool = [
    {"title": "The Glass Orchard", "text": "The Glass Orchard is a 1984 drama film directed by Mira Sol."},
    {"title": "The Glass Orchard", "text": "The film stars Tomas Wren and Ada Lune."},
    {"title": "Mira Sol", "text": "Mira Sol was born in Port Elan and studied painting."},
    {"title": "Tomas Wren", "text": "Tomas Wren was born in Northvale."},
]

q_j = joint_query(question, step_queries)          # omit intermediate answers (H_T) in new deployments
scores = QwenScorer().score(q_j, pool)              # 1 x |pool| cross-encoder pairs, no LLM call
for i, (u, s) in enumerate(zip(pool, scores)):
    u.update(rank=i, s_joint=s, tokens=unit_tokens(u["title"], u["text"]))
delivered = pack(spec_j(pool), budget=40)
print("q_J:", q_j)
for u in delivered:
    print(f"{u['s_joint']:.3f}  {u['title']}: {u['text']}")

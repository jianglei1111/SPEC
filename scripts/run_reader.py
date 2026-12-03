"""Re-run the reader on a released pool with any OpenAI-compatible chat endpoint.

    export OPENAI_API_KEY=...            # never stored in the repository
    export OPENAI_BASE_URL=https://api.openai.com/v1
    python scripts/run_reader.py --pool eager_2wiki_iq --selector SPEC-J --model gpt-4o-mini --out tmp/rows.jsonl

Prompt, evidence format, temperature 0, the single format-repair request and the scoring are those of the paper:
the reader sees the question, the resolved intermediate answers (SC only) and the delivered units as
"[i] title: text" lines in ranked order. The answer is the text after the last "Answer:", or the whole
response if that marker is missing; it is *invalid* when empty even after one repair request, and is scored 0. ``--budget 0`` delivers the full pool in retrieval order.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spec.io import load_pools  # noqa: E402
from spec.metrics import alias_f1, complete_support, conacc  # noqa: E402
from spec.packing import pack  # noqa: E402
from spec.selectors import order  # noqa: E402

SYSTEM = (ROOT / "prompts" / "reader_system_prompt.txt").read_text(encoding="utf-8").strip()
REPAIR = ("\n\nYour previous response did not contain a non-empty final answer. Return the response again and end "
          "with `Answer:` followed by the actual supported answer text. Do not write angle brackets or the words "
          "'non-empty answer'.")
MARK = re.compile(r"\bAnswer\s*:\s*", re.IGNORECASE)
PLACEHOLDER = re.compile(r"^<\s*non-empty\s+answer\s*>$", re.IGNORECASE)


def user_prompt(rec, units):
    ev = "\n".join(f"[{i}] {u['title']}: {u['text']}" for i, u in enumerate(units, 1))
    sa = "\n".join(f"{sid}: {ans}" for sid, ans in rec.get("reader_step_answers", []))
    return (f"Question:\n{rec['question']}\n\nResolved intermediate answers:\n{sa or '[none]'}\n\n"
            f"Evidence:\n{ev or '[no retrieved evidence]'}")


def parse(text):
    m = list(MARK.finditer(text.strip()))
    a = (text.strip()[m[-1].end():] if m else text.strip()).strip().strip('"').strip("'").strip()
    return None if (not a or PLACEHOLDER.fullmatch(a)) else a


def chat(model, system, user):
    body = json.dumps({"model": model, "temperature": 0.0,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=body, headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                                                         "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"]["content"] or "", d.get("usage") or {}
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("endpoint unavailable")


def answer(rec, selector, budget, model):
    ranked = order(rec["units"], selector, rec) if selector != "Full" else order(rec["units"], "Orig", rec)
    units = pack(ranked, None if (selector == "Full" or budget == 0) else (budget or rec["budget"]))
    up, ans, tok = user_prompt(rec, units), None, 0
    for attempt in range(2):
        text, usage = chat(model, SYSTEM, up + (REPAIR if attempt else ""))
        tok += usage.get("prompt_tokens") or 0
        ans = parse(text)
        if ans:
            break
    refs = [rec["answer"], *rec["aliases"]]
    return {"qid": rec["qid"], "answer": ans, "invalid": int(ans is None),
            "conacc": conacc(ans, [rec["answer"]]) if ans else 0.0, "alias_f1": alias_f1(ans, refs) if ans else 0.0,
            "cs_at_b": float(complete_support(units, rec["gold"], rec["unit_level"])), "input_tokens": tok,
            "n_evidence": len(units)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--selector", default="SPEC-J")
    ap.add_argument("--budget", type=int, default=None, help="evidence tokens (default: the primary budget)")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = load_pools(a.pool)[: a.limit]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda r: answer(r, a.selector, a.budget, a.model), recs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{a.pool} {a.selector}: ConAcc {100 * sum(r['conacc'] for r in rows) / len(rows):.1f}  "
          f"CS@B {100 * sum(r['cs_at_b'] for r in rows) / len(rows):.1f}  n={len(rows)}")


if __name__ == "__main__":
    main()

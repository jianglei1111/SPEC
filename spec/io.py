"""Loaders for the released data products (``data/``)."""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
EAGER_CONFIGS = ["hotpotqa_iq", "hotpotqa_sc", "2wiki_iq", "2wiki_sc", "musique_iq", "musique_sc"]
LABEL = {"hotpotqa_iq": "HP-IQ", "hotpotqa_sc": "HP-SC", "2wiki_iq": "2W-IQ", "2wiki_sc": "2W-SC",
         "musique_iq": "Mu-IQ", "musique_sc": "Mu-SC", "hotpotqa": "HP", "2wiki": "2W", "musique": "Mu"}


def load_pools(name: str, data: Path = DATA) -> list[dict]:
    """name: 'eager_<config>', 'ircot_<dataset>' or 'million_<dataset>_iq'."""
    with gzip.open(data / "pools" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_reader_outputs(data: Path = DATA) -> dict:
    """{(retriever, config, selector, budget, reader): {qid: row}} with numeric fields converted."""
    cells: dict = defaultdict(dict)
    with gzip.open(data / "reader_outputs.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["conacc"] = float(r["conacc"])
            r["alias_f1"] = float(r["alias_f1"])
            r["invalid"] = int(r["invalid"])
            r["cs_at_b"] = float(r["cs_at_b"]) if r["cs_at_b"] not in ("", "None") else None
            r["input_tokens"] = int(r["input_tokens"]) if r["input_tokens"] not in ("", "None") else None
            key = (r["retriever"], r["config"], r["selector"], int(r["budget"]), r["reader"])
            cells[key][r["qid"]] = r
    return dict(cells)

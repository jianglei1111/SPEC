"""Reproduce the paper's tables from the released frozen pools and reader outputs (no model calls, CPU only).

    python scripts/reproduce_tables.py            # writes results/*.csv and results/tables.md
    python scripts/reproduce_tables.py --check    # also compares every cell with results/expected.json

Coverage (CS@B, ceiling, late-gold AUC) is recomputed from the pools by re-running the selectors and the packing
rule; ConAcc and the tests are recomputed from the per-question reader outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spec.io import EAGER_CONFIGS, LABEL, load_pools, load_reader_outputs  # noqa: E402
from spec.metrics import auc, complete_support, deliverable, late_gold_pairs  # noqa: E402
from spec.packing import pack  # noqa: E402
from spec.selectors import order  # noqa: E402
from spec.stats import holm, mcnemar, paired_ci, pooled_clustered  # noqa: E402

OUT = ROOT / "results"
GPT, QWEN, LLAMA = "gpt-4o-mini", "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"
READERS = [GPT, QWEN, LLAMA]
T2_SEL = ["Orig", "Q", "Q+P", "M-q", "QE", "Provence", "PRF-U", "SPEC-C", "SPEC-J"]
T3_SEL = T2_SEL + ["Full"]


def r1(v, sign=False):
    """Round half up to one decimal (the paper rounds the two-decimal values this way)."""
    from decimal import ROUND_HALF_UP, Decimal
    d = Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return (f"{d:+}" if sign else f"{d}").replace("-", "-")


def pct(x):
    return round(100 * float(np.mean(x)), 1)


def cov_vector(recs, selector, budget=None):
    out = []
    for r in recs:
        b = r["budget"] if budget is None else budget
        out.append(float(complete_support(pack(order(r["units"], selector, r), b), r["gold"], r["unit_level"])))
    return out


def write_csv(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def md(title, header, rows):
    s = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    s += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res, report = {}, []
    pools = {c: load_pools(f"eager_{c}") for c in EAGER_CONFIGS}
    R = load_reader_outputs()

    def cell(cfg, sel, reader=GPT, budget=None, retriever="eager"):
        b = budget or (pools[cfg][0]["budget"] if cfg in pools else None)
        key = (retriever, cfg, sel, b, reader)
        if key not in R:  # the full pool is stored under its config's primary budget
            key = next((k for k in R if k[:3] == (retriever, cfg, sel) and k[4] == reader), None)
        return R.get(key) if key else None

    # ------------------------------------------------------------------ Table 2: CS@B at the primary budget
    rows, res["table2"] = [], {}
    for c in EAGER_CONFIGS:
        recs = pools[c]
        v = {s: cov_vector(recs, s) for s in T2_SEL}
        ceil = pct([deliverable(r["units"], r["gold"], r["unit_level"], r["budget"]) for r in recs])
        tests = {ref: mcnemar(v["SPEC-J"], v[ref])["p"] for ref in ("Q", "M-q")}
        res["table2"][LABEL[c]] = {**{s: pct(v[s]) for s in T2_SEL}, "Ceiling": ceil,
                                   "share_of_ceiling": round(100 * pct(v["SPEC-J"]) / ceil, 1)}
        rows.append([LABEL[c]] + [pct(v[s]) for s in T2_SEL] + [ceil, f"{tests['Q']:.1e}", f"{tests['M-q']:.1e}"])
    hdr = ["Config"] + T2_SEL + ["Ceiling", "p(SPEC-J vs Q)", "p(SPEC-J vs M-q)"]
    write_csv("table2_csb_primary.csv", hdr, rows)
    report.append(md("Table 2 - CS@B (%) at the primary budget", hdr, rows))

    # ------------------------------------------------------------------ Table 3: ConAcc, gpt-4o-mini
    rows, res["table3"] = [], {}
    fam = {h: [] for h in ("Q", "M-q", "QE")}
    for c in EAGER_CONFIGS:
        C = {s: cell(c, s) for s in T3_SEL}
        q = sorted(C["SPEC-J"])
        for h in fam:
            fam[h].append(mcnemar([C["SPEC-J"][x]["conacc"] for x in q], [C[h][x]["conacc"] for x in q])["p"])
        sj = [C["SPEC-J"][x]["conacc"] for x in q]
        fu = [C["Full"][x]["conacc"] for x in q]
        res["table3"][LABEL[c]] = {s: pct([C[s][x]["conacc"] for x in q]) for s in T3_SEL}
        res["table3"][LABEL[c]]["SPEC-J-Full_ci90"] = paired_ci(sj, fu)
        rows.append([LABEL[c]] + [pct([C[s][x]["conacc"] for x in q]) for s in T3_SEL] + [paired_ci(sj, fu)])
    adj = {h: holm(fam[h]) for h in fam}
    for i, r in enumerate(rows):
        mark = "".join(t for t, h in (("a", "Q"), ("b", "M-q"), ("c", "QE")) if adj[h][i] < 0.05 / 3)
        r[T3_SEL.index("SPEC-J") + 1] = f"{r[T3_SEL.index('SPEC-J') + 1]}{('^' + mark) if mark else ''}"
        res["table3"][LABEL[EAGER_CONFIGS[i]]]["marks"] = mark
    hdr = ["Config"] + T3_SEL + ["SPEC-J - Full, 90% CI"]
    write_csv("table3_conacc_gpt.csv", hdr, rows)
    report.append(md("Table 3 - ConAcc (%), gpt-4o-mini (a/b/c: SPEC-J > Q/M-q/QE, Holm p<0.05/3)", hdr, rows))

    # ------------------------------------------------------------------ Table 4: pooled differences, 3 readers
    rows, res["table4"] = [], {}
    for rd in READERS:
        res["table4"][rd], row = {}, [rd]
        for ref in ("Q", "Q+P", "M-q", "QE", "Full"):
            diffs = {}
            for c in EAGER_CONFIGS:
                S, B = cell(c, "SPEC-J", rd), cell(c, ref, rd)
                diffs[c] = {x: S[x]["conacc"] - B[x]["conacc"] for x in S}
            p = pooled_clustered(diffs)
            res["table4"][rd][ref] = p
            row.append(f"{r1(p['mean'], True)} [{r1(p['ci95'][0])}, {r1(p['ci95'][1])}]")
        rows.append(row)
    hdr = ["Reader", "vs Q", "vs Q+P", "vs M-q", "vs QE", "vs Full pool"]
    write_csv("table4_pooled_differences.csv", hdr, rows)
    report.append(md("Table 4 - pooled ConAcc difference SPEC-J - selector (points), clustered 95% CI", hdr, rows))

    # ------------------------------------------------------------------ Table 5: late-gold AUC
    fields = {"Question R(q,c)": "s_q", "Admission score (SPEC-C)": "s_adm",
              "CombMAX over all queries": "combmax", "Joint query (SPEC-J)": "s_joint"}
    res["table5"], cols = {}, {}
    for c in EAGER_CONFIGS:
        for r in pools[c]:
            for u in r["units"]:
                u["combmax"] = max([u["s_q"], *u.get("s_steps", [])])
        col = {}
        for name, f in fields.items():
            pairs = [p for r in pools[c] for p in late_gold_pairs(r["units"], r["gold"], r["unit_level"], f)]
            col[name] = round(auc(pairs), 2)
        col["Pairs"] = len(pairs)
        cols[LABEL[c]] = col
        res["table5"][LABEL[c]] = col
    hdr = ["Scoring"] + [LABEL[c] for c in EAGER_CONFIGS]
    rows = [[n] + [cols[LABEL[c]][n] for c in EAGER_CONFIGS] for n in [*fields, "Pairs"]]
    write_csv("table5_late_gold_auc.csv", hdr, rows)
    report.append(md("Table 5 - late-gold AUC", hdr, rows))
    # mirror pair sets (Section 7.4): is the joint query's advantage specific to gold units?
    mirror = {"early gold vs later non-gold": lambda g, n: g < n, "same-step gold vs non-gold (step > 1)": lambda g, n: g == n and g > 0}
    rows, res["auc_mirror"] = [], {}
    for name, cond in mirror.items():
        for f, lab in (("s_q", "question"), ("s_joint", "joint")):
            vals = []
            for c in EAGER_CONFIGS:
                pairs = []
                for r in pools[c]:
                    act = [u for u in r["units"] if u["admitted"]]
                    gold = set(r["gold"])
                    key = (lambda u: u["sentence_id"]) if r["unit_level"] == "sentence" else (lambda u: u["paragraph_id"])
                    pairs += [(g[f], n[f]) for g in act if key(g) in gold for n in act
                              if key(n) not in gold and cond(g["admit_step"], n["admit_step"])]
                vals.append(round(auc(pairs), 2))
            res["auc_mirror"][f"{name} | {lab}"] = dict(zip([LABEL[c] for c in EAGER_CONFIGS], vals))
            rows.append([name, lab] + vals)
    write_csv("auc_mirror_pairs.csv", ["Pairs", "Scoring"] + [LABEL[c] for c in EAGER_CONFIGS], rows)
    report.append(md("Mirror pair sets - AUC", ["Pairs", "Scoring"] + [LABEL[c] for c in EAGER_CONFIGS], rows))

    # ------------------------------------------------------------------ Table 6: factorial and content control
    t6 = [("Question", "compete", "M-q-C"), ("Question (M-q)", "last", "M-q"),
          ("Admission score (SPEC-C)", "last", "SPEC-C"), ("Joint", "last", "SPEC-J-T"),
          ("Joint, shuffled trajectory", "compete", "Shuffled"), ("Joint (SPEC-J)", "compete", "SPEC-J")]
    rows, res["table6"] = [], {}
    for name, comp, s in t6:
        vals = [pct([v["conacc"] for v in cell(c, s).values()]) for c in EAGER_CONFIGS]
        res["table6"][name] = dict(zip([LABEL[c] for c in EAGER_CONFIGS], vals))
        rows.append([name, comp] + vals)
    tests = {}
    for ref in ("M-q-C", "Shuffled", "SPEC-J-T", "SPEC-C"):
        ps, ds = [], []
        for c in EAGER_CONFIGS:
            S, B = cell(c, "SPEC-J"), cell(c, ref)
            q = sorted(S)
            ps.append(mcnemar([S[x]["conacc"] for x in q], [B[x]["conacc"] for x in q])["p"])
            ds.append(round(100 * np.mean([S[x]["conacc"] - B[x]["conacc"] for x in q]), 1))
        tests[ref] = {LABEL[c]: {"diff": d, "p_holm": p} for c, d, p in zip(EAGER_CONFIGS, ds, holm(ps))}
    res["table6_tests"] = tests
    hdr = ["Query", "Completion"] + [LABEL[c] for c in EAGER_CONFIGS]
    write_csv("table6_factorial.csv", hdr, rows)
    report.append(md("Table 6 - factorial and content control, ConAcc (%), gpt-4o-mini", hdr, rows))

    # ------------------------------------------------------------------ Table 7: IRCoT and million-unit corpora
    rows, res["table7"] = [], {}
    for kind, names in (("ircot", ["hotpotqa", "2wiki", "musique"]), ("eager-million", ["2wiki", "musique"])):
        for ds in names:
            recs = load_pools(f"ircot_{ds}" if kind == "ircot" else f"million_{ds}_iq")
            cfg = ds if kind == "ircot" else f"{ds}_iq"
            B = recs[0]["budget"]
            ceil = pct([deliverable(r["units"], r["gold"], r["unit_level"], B) for r in recs])
            cq, cj = cov_vector(recs, "Q"), cov_vector(recs, "SPEC-J")

            def acc(sel, rd):
                x = cell(cfg, sel, rd, B, kind)
                return pct([v["conacc"] for v in x.values()]) if x else "-"
            row = {"CS@B Q": pct(cq), "CS@B SPEC-J": pct(cj), "Ceiling": ceil,
                   "gpt Q": acc("Q", GPT), "gpt SPEC-J": acc("SPEC-J", GPT),
                   "Llama Q": acc("Q", LLAMA), "Llama SPEC-J": acc("SPEC-J", LLAMA),
                   "Llama M-q": acc("M-q", LLAMA) if kind != "ircot" else "n/a", "Llama Full": acc("Full", LLAMA)}
            res["table7"][f"{kind}|{LABEL[ds]}"] = row
            rows.append([kind, LABEL[ds]] + list(row.values()))
    hdr = ["Trajectories", "Data", "CS@B Q", "CS@B SPEC-J", "Ceiling", "gpt Q", "gpt SPEC-J", "Llama Q",
           "Llama SPEC-J", "Llama M-q", "Llama Full"]
    write_csv("table7_ircot_million.csv", hdr, rows)
    report.append(md("Table 7 - IRCoT and million-unit corpora", hdr, rows))

    # ------------------------------------------------------------------ Table 8: Llama-3.1-8B at three budgets
    rows, res["table8"] = [], {}
    for c in EAGER_CONFIGS:
        B = pools[c][0]["budget"]
        row = {}
        for b, tag in ((250, "250"), (B, "Primary"), (700, "700")):
            for s in ("Q", "SPEC-J"):
                row[f"{tag} {s}"] = pct([v["conacc"] for v in cell(c, s, LLAMA, b).values()])
        row["Full"] = pct([v["conacc"] for v in cell(c, "Full", LLAMA).values()])
        res["table8"][LABEL[c]] = row
        rows.append([LABEL[c]] + list(row.values()))
    hdr = ["Config", "250 Q", "250 SPEC-J", "Primary Q", "Primary SPEC-J", "700 Q", "700 SPEC-J", "Full"]
    write_csv("table8_llama_budgets.csv", hdr, rows)
    report.append(md("Table 8 - ConAcc (%), Llama-3.1-8B, three budgets", hdr, rows))

    # ------------------------------------------------------------------ Pool PRF control (CS@B only), if released
    if all("s_prfT" in pools[c][0]["units"][0] for c in EAGER_CONFIGS):
        rows, res["prf_control"] = [], {}
        sels = ["Q", "M-q-C", "PRF-T", "PRF-U", "SPEC-J"]
        fam = {s: [] for s in ("PRF-T", "PRF-U")}
        for c in EAGER_CONFIGS:
            v = {s: cov_vector(pools[c], s) for s in sels}
            for s in fam:
                fam[s].append(mcnemar(v["SPEC-J"], v[s])["p"])
            res["prf_control"][LABEL[c]] = {s: pct(v[s]) for s in sels}
            rows.append([LABEL[c]] + [pct(v[s]) for s in sels])
        for s in fam:
            for c, p in zip(EAGER_CONFIGS, holm(fam[s])):
                res["prf_control"][LABEL[c]][f"p_holm SPEC-J vs {s}"] = p
        hdr = ["Config"] + sels
        write_csv("prf_control_csb.csv", hdr, rows)
        report.append(md("Pool pseudo-relevance feedback control - CS@B (%) at the primary budget", hdr, rows))
        if all(cell(c, "PRF-U") for c in EAGER_CONFIGS):  # gpt-4o-mini accuracy of PRF-U
            rows, pj, pq = [], [], []
            for c in EAGER_CONFIGS:
                C = {s: cell(c, s) for s in ("Q", "PRF-U", "SPEC-J")}
                hs = sorted(C["Q"])
                v = {s: [C[s][h]["conacc"] for h in hs] for s in C}
                pj.append(mcnemar(v["SPEC-J"], v["PRF-U"])["p"])
                pq.append(mcnemar(v["PRF-U"], v["Q"])["p"])
                res["prf_control"][LABEL[c]].update({f"ConAcc {s}": pct(v[s]) for s in v})
                rows.append([LABEL[c]] + [pct(v[s]) for s in ("Q", "PRF-U", "SPEC-J")])
            for c, x, y in zip(EAGER_CONFIGS, holm(pj), holm(pq)):
                res["prf_control"][LABEL[c]]["p_holm ConAcc SPEC-J vs PRF-U"] = x
                res["prf_control"][LABEL[c]]["p_holm ConAcc PRF-U vs Q"] = y
                rows[EAGER_CONFIGS.index(c)] += [f"{x:.2g}", f"{y:.2g}"]
            hdr = ["Config", "Q", "PRF-U", "SPEC-J", "p_holm SPEC-J vs PRF-U", "p_holm PRF-U vs Q"]
            write_csv("prf_control_conacc.csv", hdr, rows)
            report.append(md("Pool pseudo-relevance feedback control - ConAcc (%), gpt-4o-mini", hdr, rows))

    (OUT / "tables.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "reproduced.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(report))
    if a.check:
        sys.exit(check(res))


def check(res) -> int:
    exp = json.loads((OUT / "expected.json").read_text(encoding="utf-8"))
    bad = n = 0
    for t, rows in exp.items():
        for r, cols in rows.items():
            for k, v in cols.items():
                n += 1
                got = res.get(t, {}).get(r, {}).get(k)
                if isinstance(got, dict):  # pooled difference: compare the point estimate
                    got = got["mean"]
                ok = (got == v) if isinstance(v, (str, list)) else (got is not None and abs(float(got) - v) < 0.051)
                if not ok:
                    bad += 1
                    print(f"MISMATCH {t} {r} {k}: expected {v}, got {got}")
    print(f"checked {n} cells against the paper: {n - bad} match, {bad} differ")
    return int(bad > 0)


if __name__ == "__main__":
    main()

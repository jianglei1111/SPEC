# SPEC: Rank by the Trajectory, Not the Question

Code and frozen data for the paper **"Rank by the Trajectory, Not the Question: Budgeted Evidence Delivery after
Multi-Step Retrieval"** (Lei Jiang, Hongzhe Liu). The paper extends the WSDM 2027 Findings paper
[EAGER](https://github.com/jianglei1111/EAGER) with a method for the delivery stage.

**The problem.** A multi-step retriever ends with a pool of evidence, and only part of that pool fits in the
reader's token budget. Selectors that rerank the pool against the question tend to drop *late bridge facts*:
units the retriever found in later steps, after it had learned an entity that the question does not name.

**The method (SPEC-J).** Rank every unit with one cross-encoder pass against the *joint trajectory query*: the
question followed by the retriever's own step queries. Then pack the ranked units greedily into the budget.
- It makes no extra LLM calls.
- It uses no trained component or tuned threshold.
- It costs the same number of cross-encoder pairs as question reranking.

The code is released under the [MIT License](LICENSE). The released data is derived from public benchmarks and
keeps their licences; see [`data/README.md`](data/README.md).

## Contents

| Path | What it is |
| --- | --- |
| `spec/` | Self-contained package (numpy + scipy) with selectors, the packing rule, metrics, statistics, data loaders and an optional Qwen3-Reranker scorer. |
| `data/pools/` | Frozen terminal pools (up to 30 units) with trajectories, gold support and every cross-encoder score the paper uses (see the list below). |
| `data/reader_outputs.csv.gz` | All 327,000 reader outputs behind the ConAcc results: 291,000 EAGER + 24,000 IRCoT + 12,000 million-unit. |
| `data/qe_passages.jsonl.gz` | The query2doc pseudo passages written by gpt-4o-mini. |
| `scripts/reproduce_tables.py` | Recomputes Tables 2–8 and the pool pseudo-relevance-feedback control, offline on a CPU. |
| `scripts/run_reader.py` | Re-runs the reader on any released pool through an OpenAI-compatible endpoint. |
| `examples/apply_spec.py` | Applies SPEC-J to your own trajectory. |
| `prompts/` | The reader system prompt and the query2doc prompt (gpt-4o-mini, temperature 0, at most 128 tokens). |
| `results/` | Reproduced tables (`tables.md`, CSV files) and the values printed in the paper (`expected.json`). |

The frozen pools cover:
- 6 EAGER configurations × 1,000 questions;
- 3 IRCoT datasets × 1,000 questions;
- 2 million-unit EAGER runs.

## Quick start

Python 3.10–3.12.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/reproduce_tables.py --check     # about 15 s; compares 341 cells with the paper
```

`--check` prints `checked 341 cells against the paper: 341 match, 0 differ`. The script recomputes:
- coverage (CS@B, deliverable ceiling, late-gold AUC), by re-running the selectors and the packing rule on the
  frozen pools;
- answer accuracy and the statistical tests (exact McNemar, Holm, question-clustered bootstrap), from the
  per-question reader outputs.

## Using SPEC on your own retriever

```python
from spec import joint_query, pack, spec_j, unit_tokens
from spec.scoring import QwenScorer          # pip install -e ".[score]"

q_j = joint_query(question, step_queries)    # q + distinct step queries; intermediate answers optional
scores = QwenScorer().score(q_j, pool)       # Qwen3-Reranker-0.6B on "title [SEP] text"
for i, (u, s) in enumerate(zip(pool, scores)):
    u.update(rank=i, s_joint=s, tokens=unit_tokens(u["title"], u["text"]))
evidence = pack(spec_j(pool), budget=400)    # first-fit packing in ranked order
```

What SPEC-J needs from the retriever:
- the step queries it issued;
- its terminal pool.

It needs no retrieval scores, so it also applies to retrievers whose scores cannot be compared across steps, such
as IRCoT with BM25. In the paper, adding the intermediate answers to the joint query did not raise accuracy, so
new deployments can leave them out.

## Reproducing from scratch

The released pools are the canonical inputs to every table. They were produced as follows.

1. **EAGER trajectories.** These are the six main 1,000-question runs of the public EAGER release (commit
   `ff34584`). They use the IQ and SC controllers on HotpotQA, 2WikiMultiHopQA and MuSiQue, with gpt-4o-mini as
   the controller LLM.
2. **IRCoT trajectories.** These come from the official IRCoT implementation with BM25 on the same questions, with
   gpt-4o-mini generating the chain of thought.
3. **Cross-encoder scores.** All released scores were computed with Qwen3-Reranker-0.6B in bf16 (`spec/scoring.py` has the
   same prompt and scoring rule). Re-scoring a released pool gives the released scores up to bf16 batch-padding
   noise: identical at the original batch size, and within about 0.1 otherwise. Scores of the two further
   cross-encoders (Qwen3-Reranker-4B, BGE-reranker-v2-m3) and the run-to-run replicate are summarised in Online
   Resource 2 of the paper and are not released here.
4. **Readers.** The paper uses three readers:
   - gpt-4o-mini (2024-07-18), through the OpenAI API;
   - Qwen2.5-7B-Instruct, through the SiliconFlow API;
   - Llama-3.1-8B-Instruct, self-hosted with vLLM 0.6.1 in bf16.

   All three ran at temperature 0 with the prompt in `prompts/`; `scripts/run_reader.py` re-runs any cell. Hosted
   models can change over time, so re-runs may differ slightly from the released outputs.

## Citation

The bibliographic record will be added when it is available.

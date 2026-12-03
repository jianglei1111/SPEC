# Released data

All files are gzip-compressed UTF-8. One JSON object per line, except the reader outputs, which are a CSV file.

## `pools/*.jsonl.gz`: frozen terminal pools

| File | Retriever / controller | Questions | Unit | Gold support | Primary budget (o200k tokens) |
| --- | --- | --- | --- | --- | --- |
| `eager_hotpotqa_iq` / `_sc` | EAGER, IQ / SC controller | 1,000 each | sentence | supporting sentences | 400 / 420 |
| `eager_2wiki_iq` / `_sc` | EAGER, IQ / SC controller | 1,000 each | sentence | supporting sentences | 370 / 380 |
| `eager_musique_iq` / `_sc` | EAGER, IQ / SC controller | 1,000 each | paragraph | annotated paragraphs | 410 / 410 |
| `ircot_{hotpotqa,2wiki,musique}` | IRCoT, BM25 | 1,000 each | paragraph | supporting paragraphs | 400 / 370 / 410 |
| `million_{2wiki,musique}_iq` | EAGER-IQ on ~1M-unit corpora | 1,000 each | as above | as above | 370 / 410 |

### Per-question fields

| Field | Meaning |
| --- | --- |
| `qid` | Question identifier. |
| `question` | The question text. |
| `answer`, `aliases` | Gold answer and accepted aliases. |
| `gold_type` | HotpotQA bridge or comparison label, where available. |
| `supporting_titles` | Titles of the supporting documents. |
| `unit_level` | `sentence` or `paragraph`. |
| `gold` | Gold unit ids at that level. |
| `budget` | The primary evidence budget. |
| `trajectory.step_queries` | The queries the retriever issued, in order. |
| `trajectory.intermediate_answers` | H_T; SC only. |
| `queries.joint` | The joint query q_J that the `s_joint` scores were computed with. |
| `queries.step` | The distinct step queries that the `s_steps` scores use. |
| `queries.shuf`, `queries.prfT`, … | The query text behind each control score. |
| `reader_step_answers` | The "Resolved intermediate answers" shown to the reader; SC only. |
| `provence` | `order`: unit indices in Provence order, kept sentences first. `n_kept`: number of kept units. |

### Per-unit fields (`units`)

The units are listed in retrieval order.

| Field | Meaning |
| --- | --- |
| `id`, `sentence_id`, `paragraph_id`, `title`, `text` | Unit identity and content. |
| `tokens` | o200k_base cost of the unit's prompt line `"[10] title: text\n"`. |
| `rank` | Position in the retriever's terminal pool. |
| `admitted` | Admitted by a retrieval step (`true`) or a completion unit (`false`). `null` on IRCoT. |
| `admit_step` | Index of the admitting step. |
| `s_adm` | Admission score cached by EAGER: the cross-encoder on the step query, plus a 0.1 title-match bonus. |
| `s_adm_nobonus` | The same score without the title-match bonus. |
| `s_q_colon` | R(q, `title: text`). Used by Q and Q+P. |
| `s_q` | R(q, `title [SEP] text`). Used by M-q and M-q-C. |
| `s_joint` | R(q_J, `title [SEP] text`). Used by SPEC-J. |
| `s_steps` | R(s_t, ·) for each distinct step query. Used by CombMAX. |
| `s_qe` | R(q + query2doc passage, ·). Used by QE. |
| `s_shuf` | Shuffled-trajectory control. |
| `s_noH` | Joint query without intermediate answers. SC only. |
| `s_steps_only` | Step queries only, without q or H_T. SC only. |
| `s_prfT`, `s_prfU` | Trajectory-free pool pseudo-relevance-feedback controls (see below). |

R is Qwen3-Reranker-0.6B, giving P(yes) in [0, 1].

The two PRF controls are:
- **prfT**: q followed by the titles of the top-3 distinct paragraphs under R(q, ·).
- **prfU**: q followed by the text of the top-2 units under R(q, ·).

`spec/selectors.py` maps every selector of the paper to these fields.

## `reader_outputs.csv.gz`

One row per question and evaluated cell. The columns are:

| Column | Meaning |
| --- | --- |
| `retriever` | `eager`, `ircot` or `eager-million`. |
| `config` | Configuration, for example `2wiki_iq`, or the dataset name for IRCoT. |
| `selector` | Paper names, for example `SPEC-J`, `Q`, `M-q`, `SPEC-C`, `Provence`, `Full`, `Shuffled`, `M-adm`, `PRF-U`. |
| `budget` | Evidence budget in o200k tokens. |
| `reader` | The reader model. |
| `qid` | Question identifier. |
| `answer` | The parsed answer. Empty when invalid. |
| `conacc` | Containment accuracy: the normalised canonical answer occurs in the normalised prediction (aliases are not used; they enter `alias_f1`). |
| `alias_f1` | Best token F1 over the answer and its aliases. |
| `invalid` | 1 if the answer (the text after the last "Answer:", or the whole response if that marker is missing) was empty, even after one repair request. The raw response text was not stored. |
| `input_tokens`, `output_tokens` | Reader token usage; 0 for invalid answers, which the paper's prompt-length averages exclude. |
| `n_evidence` | Number of delivered units. |
| `cs_at_b` | Whether the delivered units contain the complete gold support. |

Some selector names carry the suffix `|reader-noH`. These cells use the same selection, but the reader is not
shown the intermediate answers.

## Licences and attribution

The pools contain question, answer and support annotations, and Wikipedia-derived passage text, from three
benchmarks:

| Benchmark | Licence |
| --- | --- |
| HotpotQA (Yang et al., 2018) | CC BY-SA 4.0 |
| 2WikiMultiHopQA (Ho et al., 2020) | Apache License 2.0 |
| MuSiQue (Trivedi et al., 2022) | CC BY 4.0 |

Wikipedia text is CC BY-SA. The derived files in `data/` are therefore distributed under CC BY-SA 4.0, with
attribution to these sources.

Model outputs are included for research reproducibility:
- answers from gpt-4o-mini, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct;
- query2doc passages and IRCoT chains of thought from gpt-4o-mini.

Using these outputs remains subject to the respective model terms.

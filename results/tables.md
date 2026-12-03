### Table 2 - CS@B (%) at the primary budget

| Config | Orig | Q | Q+P | M-q | QE | Provence | PRF-U | SPEC-C | SPEC-J | Ceiling | p(SPEC-J vs Q) | p(SPEC-J vs M-q) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HP-IQ | 52.1 | 70.2 | 51.0 | 71.1 | 73.4 | 67.8 | 79.3 | 69.0 | 77.6 | 87.2 | 1.2e-12 | 5.7e-10 |
| HP-SC | 59.2 | 73.9 | 44.3 | 64.4 | 74.0 | 69.2 | 78.7 | 63.7 | 80.5 | 85.6 | 2.1e-12 | 1.4e-36 |
| 2W-IQ | 41.8 | 51.5 | 53.4 | 51.2 | 53.8 | 50.4 | 73.0 | 67.3 | 82.3 | 90.2 | 1.0e-85 | 1.3e-86 |
| 2W-SC | 54.2 | 48.3 | 43.0 | 58.7 | 51.3 | 49.0 | 73.9 | 68.6 | 84.6 | 88.5 | 9.7e-108 | 2.5e-68 |
| Mu-IQ | 30.3 | 36.2 | 43.6 | 36.8 | 36.9 | 29.5 | 41.7 | 40.7 | 42.3 | 52.4 | 7.1e-09 | 6.9e-08 |
| Mu-SC | 42.9 | 41.3 | 49.6 | 48.8 | 42.9 | 37.0 | 49.4 | 50.0 | 55.5 | 65.4 | 5.7e-27 | 8.7e-09 |

### Table 3 - ConAcc (%), gpt-4o-mini (a/b/c: SPEC-J > Q/M-q/QE, Holm p<0.05/3)

| Config | Orig | Q | Q+P | M-q | QE | Provence | PRF-U | SPEC-C | SPEC-J | Full | SPEC-J - Full, 90% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HP-IQ | 56.3 | 63.8 | 62.5 | 63.5 | 64.0 | 64.3 | 66.2 | 62.5 | 64.3 | 65.2 | [-2.2, 0.4] |
| HP-SC | 63.2 | 65.2 | 61.9 | 64.0 | 64.4 | 64.1 | 65.8 | 65.0 | 66.5^b | 65.3 | [-0.0, 2.4] |
| 2W-IQ | 54.7 | 60.4 | 64.1 | 60.3 | 60.4 | 62.5 | 71.1 | 70.4 | 75.5^abc | 76.1 | [-2.1, 0.9] |
| 2W-SC | 67.7 | 61.1 | 61.6 | 67.3 | 60.3 | 64.6 | 71.7 | 71.4 | 75.9^abc | 75.3 | [-0.9, 2.1] |
| Mu-IQ | 28.6 | 33.8 | 32.2 | 35.0 | 35.0 | 33.5 | 38.8 | 36.5 | 38.8^abc | 38.9 | [-1.7, 1.5] |
| Mu-SC | 32.6 | 36.9 | 36.7 | 36.2 | 36.1 | 38.6 | 39.4 | 35.8 | 41.6^abc | 43.0 | [-3.1, 0.3] |

### Table 4 - pooled ConAcc difference SPEC-J - selector (points), clustered 95% CI

| Reader | vs Q | vs Q+P | vs M-q | vs QE | vs Full pool |
| --- | --- | --- | --- | --- | --- |
| gpt-4o-mini | +6.9 [5.9, 7.9] | +7.3 [6.2, 8.3] | +6.1 [5.2, 7.0] | +7.1 [6.0, 8.2] | -0.2 [-1.0, 0.6] |
| Qwen2.5-7B-Instruct | +7.2 [6.1, 8.4] | +6.9 [5.7, 8.1] | +5.5 [4.4, 6.6] | +6.3 [5.1, 7.5] | +0.4 [-0.7, 1.4] |
| Llama-3.1-8B-Instruct | +6.6 [5.5, 7.7] | +7.1 [5.9, 8.3] | +5.2 [4.2, 6.3] | +6.5 [5.3, 7.6] | +2.6 [1.6, 3.7] |

### Table 5 - late-gold AUC

| Scoring | HP-IQ | HP-SC | 2W-IQ | 2W-SC | Mu-IQ | Mu-SC |
| --- | --- | --- | --- | --- | --- | --- |
| Question R(q,c) | 0.67 | 0.8 | 0.41 | 0.64 | 0.52 | 0.83 |
| Admission score (SPEC-C) | 0.83 | 0.85 | 0.84 | 0.92 | 0.69 | 0.82 |
| CombMAX over all queries | 0.82 | 0.88 | 0.88 | 0.93 | 0.7 | 0.88 |
| Joint query (SPEC-J) | 0.84 | 0.91 | 0.89 | 0.96 | 0.72 | 0.89 |
| Pairs | 4856 | 3960 | 8280 | 5111 | 23043 | 9180 |

### Mirror pair sets - AUC

| Pairs | Scoring | HP-IQ | HP-SC | 2W-IQ | 2W-SC | Mu-IQ | Mu-SC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| early gold vs later non-gold | question | 0.99 | 0.96 | 0.96 | 0.91 | 0.91 | 0.9 |
| early gold vs later non-gold | joint | 0.99 | 0.97 | 0.99 | 0.98 | 0.9 | 0.91 |
| same-step gold vs non-gold (step > 1) | question | 0.9 | 0.88 | 0.79 | 0.7 | 0.69 | 0.83 |
| same-step gold vs non-gold (step > 1) | joint | 0.94 | 0.95 | 0.95 | 0.97 | 0.79 | 0.88 |

### Table 6 - factorial and content control, ConAcc (%), gpt-4o-mini

| Query | Completion | HP-IQ | HP-SC | 2W-IQ | 2W-SC | Mu-IQ | Mu-SC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Question | compete | 63.9 | 63.4 | 59.6 | 60.0 | 34.4 | 37.9 |
| Question (M-q) | last | 63.5 | 64.0 | 60.3 | 67.3 | 35.0 | 36.2 |
| Admission score (SPEC-C) | last | 62.5 | 65.0 | 70.4 | 71.4 | 36.5 | 35.8 |
| Joint | last | 63.7 | 64.5 | 75.8 | 71.5 | 38.3 | 38.5 |
| Joint, shuffled trajectory | compete | 63.5 | 63.2 | 58.5 | 58.9 | 32.1 | 35.8 |
| Joint (SPEC-J) | compete | 64.3 | 66.5 | 75.5 | 75.9 | 38.8 | 41.6 |

### Table 7 - IRCoT and million-unit corpora

| Trajectories | Data | CS@B Q | CS@B SPEC-J | Ceiling | gpt Q | gpt SPEC-J | Llama Q | Llama SPEC-J | Llama M-q | Llama Full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ircot | HP | 72.3 | 83.1 | 87.2 | 60.0 | 65.9 | 52.1 | 60.5 | n/a | 55.6 |
| ircot | 2W | 35.1 | 55.2 | 56.4 | 53.0 | 66.9 | 37.2 | 50.5 | n/a | 51.5 |
| ircot | Mu | 23.3 | 34.5 | 44.5 | 30.0 | 37.7 | 25.3 | 32.1 | n/a | 30.1 |
| eager-million | 2W | 46.4 | 73.9 | 78.8 | - | - | 41.2 | 53.0 | 41.9 | 47.5 |
| eager-million | Mu | 28.0 | 35.4 | 40.1 | - | - | 24.2 | 27.4 | 24.6 | 23.8 |

### Table 8 - ConAcc (%), Llama-3.1-8B, three budgets

| Config | 250 Q | 250 SPEC-J | Primary Q | Primary SPEC-J | 700 Q | 700 SPEC-J | Full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HP-IQ | 52.1 | 57.5 | 54.5 | 56.5 | 56.9 | 59.1 | 56.2 |
| HP-SC | 52.9 | 58.3 | 57.3 | 58.6 | 57.1 | 57.8 | 58.5 |
| 2W-IQ | 40.2 | 57.4 | 41.9 | 57.7 | 48.9 | 54.0 | 50.1 |
| 2W-SC | 43.0 | 58.2 | 46.8 | 58.9 | 51.0 | 55.4 | 53.3 |
| Mu-IQ | 24.1 | 30.8 | 27.8 | 32.0 | 30.5 | 30.7 | 27.1 |
| Mu-SC | 25.6 | 32.8 | 29.3 | 33.3 | 32.5 | 36.1 | 36.1 |

### Pool pseudo-relevance feedback control - CS@B (%) at the primary budget

| Config | Q | M-q-C | PRF-T | PRF-U | SPEC-J |
| --- | --- | --- | --- | --- | --- |
| HP-IQ | 70.2 | 70.7 | 71.4 | 79.3 | 77.6 |
| HP-SC | 73.9 | 73.5 | 75.0 | 78.7 | 80.5 |
| 2W-IQ | 51.5 | 50.4 | 47.8 | 73.0 | 82.3 |
| 2W-SC | 48.3 | 47.6 | 51.1 | 73.9 | 84.6 |
| Mu-IQ | 36.2 | 36.1 | 36.0 | 41.7 | 42.3 |
| Mu-SC | 41.3 | 42.2 | 41.5 | 49.4 | 55.5 |

### Pool pseudo-relevance feedback control - ConAcc (%), gpt-4o-mini

| Config | Q | PRF-U | SPEC-J | p_holm SPEC-J vs PRF-U | p_holm PRF-U vs Q |
| --- | --- | --- | --- | --- | --- |
| HP-IQ | 63.8 | 66.2 | 64.3 | 0.082 | 0.017 |
| HP-SC | 65.2 | 65.8 | 66.5 | 0.91 | 0.54 |
| 2W-IQ | 60.4 | 71.1 | 75.5 | 0.0002 | 4.8e-15 |
| 2W-SC | 61.1 | 71.7 | 75.9 | 0.00028 | 1.7e-15 |
| Mu-IQ | 33.8 | 38.8 | 38.8 | 1 | 3.9e-06 |
| Mu-SC | 36.9 | 39.4 | 41.6 | 0.12 | 0.047 |

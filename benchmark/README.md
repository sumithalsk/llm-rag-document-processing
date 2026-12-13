# Evidence gate evaluation

The fixture has 8 fictional support documents, 8 calibration questions and 8 separately worded holdout questions. Each split has 4 supported questions and 4 unsupported ones, including two near-matches. Supported cases are labelled with one expected document. Calibration and holdout share the same corpus, so this is not an evaluation of transfer to unseen documents.

Use `python -m benchmark.evidence_eval` from the repository root, or add `--output report.json` to save the full per-question results. It uses the real pipeline and local MiniLM embeddings with top-k 3, but substitutes an in-process counter for the answer model. The score floor is selected using only the calibration questions: maximize the mean of correct-source retention and unsupported rejection. Ties prefer supported-source retention, then the lower score floor. The same held-out questions are replayed with and without this fixed floor.

## Measured result

Linux x86-64 cloud, Python 3.12.16, NumPy 1.26.4, PyTorch 2.7.1 CPU, sentence-transformers 3.0.1 and cached MiniLM weights. This was not a Mac performance test. No paid API was called. The selected floor was **0.572077**.

| Held-out run | Supported source retained | Supported abstentions | Unsupported abstentions | Near-match abstentions | Offline stub calls |
|---|---:|---:|---:|---:|---:|
| Floor disabled | 4/4 | 0/4 | 0/4 | 0/2 | 8 |
| Calibrated floor | 4/4 | 0/4 | 3/4 | 1/2 | 5 |

**False accepts:**

- **How much does express shipping cost in Bengaluru?** The top result was `shipping` at cosine 0.685.

Ranking related text is different from establishing that the text contains the requested fact. The experiment did not generate or grade natural-language answers; a stub call is evidence that a query reached the generation path, not proof a live model would invent an answer. These eight questions are a regression example, not a production accuracy estimate. For real use, label more near-matches and evaluate on new documents before choosing a deployment floor.

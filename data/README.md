# Data

Chat-style JSONL for MLX-LM and evaluation fixtures.

| File | Role |
| ---- | ---- |
| `train.jsonl` | Training examples |
| `valid.jsonl` | Validation during LoRA |
| `test.jsonl` | Held-out MLX-LM test split |
| `eval_cases.jsonl` | Intent evaluation (utterance → expected intent) |

Regenerate seed files:

```bash
uv run python training/prepare_data.py
uv run python training/validate_data.py
```

Do not commit private conversation logs or raw audio.

## Evaluation sets

| File | Requests | Written by | Used for |
| ---- | ----: | ---- | ---- |
| `eval_heldout.jsonl` (dev) | 40 | the authors | while designing the prompt |
| `eval_fresh.jsonl` | 24 | the authors | before the final prompt revision |
| `eval_test.jsonl` | 60 | the authors | later, aimed at known weak spots |
| `eval_extended.jsonl` | 195 | drafted and labelled by an AI assistant (see `labels/label_record.json`) | revision 4 |
| `eval_massive.jsonl` | 116 | crowd workers (MASSIVE); 4 of 120 sampled requests left out as ambiguous | revision 4, refusal of out-of-scope requests |

No new request shares 60% or more of its words (Jaccard) with a prompt example, an earlier
evaluation request or a LoRA training example. The prompt, the adapter and the grading rules did
not change after the new sets were written.

**Labels (revision 4).** The current labels were made by the AI assistant that drafted the requests
and frozen before any model saw them. For a human check, open `labels/review.html`, correct the
labels and export. For independent labels instead, open `labels/annotator_A.html` and `annotator_B.html` in a browser. Each
annotator labels alone, exports a CSV into `labels/`, and then:

```bash
uv run python training/label_agreement.py           # Cohen's kappa, list of disagreements
# fill in data/labels/adjudication.csv together
uv run python training/label_agreement.py --apply   # final labels and their SHA-256
```

**MASSIVE.** `eval_massive.jsonl` holds text from MASSIVE 1.1 (en-US, test partition), copyright
Amazon.com Inc. or its affiliates, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We sampled it, added our own labels and
kept the original ids in `source`. To recreate the sample, download
`https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz` and run
`training/sample_massive.py --source <dir>/1.1/data/en-US.jsonl`.

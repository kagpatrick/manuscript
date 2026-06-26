# Medication-Adherence Video Classification

Two approaches for labeling short medication-taking videos:

- **`qwen3_zeroshot/`** — zero-shot inference with Qwen3-VL. The model answers
  4 medical-context questions per video; a decision tree then maps those
  answers to a final label.
- **`videomae_finetune/`** — fine-tunes a VideoMAE classifier on the same task.

The two folders are independent — each has its own `requirements.txt` and
`README.md`.

## Repository layout

```
.
├── README.md                       (this file)
├── qwen3_zeroshot/
│   ├── README.md                   how to run the zero-shot pipeline
│   ├── requirements.txt
│   ├── qwen3.py                step 1: run Qwen3-VL on each video, dump *_results.json
│   └── process_json.py             step 2: walk the decision tree, write labels.csv
└── videomae_finetune/
    ├── README.md                   how to train / evaluate the VideoMAE model
    ├── requirements.txt
    ├── main.py                     training + evaluation entry point
    └── run.sh                      example launch script
```

## Labels

Both pipelines emit the same four classes:

| Label | Meaning |
| --- | --- |
| `Positive` | Person clearly takes medication on camera. |
| `Negative` | Person is clearly visible and does not take medication. |
| `Uncertain` | Some evidence of medication-taking but not enough to commit. |
| `Poor Quality` | Lighting / framing / occlusion makes the video unjudgable. |

See each folder's README for setup, data format, and run commands.

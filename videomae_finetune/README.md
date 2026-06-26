# VideoMAEv2 Finetune for 4-Class Video Classification

Finetunes **VideoMAEv2 ViT-B** (HuggingFace `VideoMAEForVideoClassification`,
initialized from the `vit_b_k710_dl_from_giant` checkpoint) on a 4-class
video classification task: `positive`, `negative`, `uncertain video`,
`poor quality`.

## Folder layout

```
.
├── README.md            # this file
├── requirements.txt     # python deps
├── main.py           # training + final evaluation
├── run.sh               # one-line launcher
├── data/                # (you place this) video files + labels.xlsx
└── model_zoo/           # (you place this) pretrained K710 checkpoint
```

## Prereqs

- Python 3.10 or newer with a working CUDA-enabled PyTorch install.
- A GPU is required for training (~25 h wall time on a single 80 GB A100
  for the default 30 epochs / batch size 8). Inference also runs on CPU
  but is much slower.
- Install Python dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Place your data

Expected layout under the repo root:

```
./data/                                       # video files (mp4)
./data/labels.xlsx                            # columns: video_name, original_label
./model_zoo/vit_b_k710_dl_from_giant.pth      # pretrained VideoMAEv2 K710 ckpt
```

The label column accepts the strings `positive`, `negative`,
`uncertain video`, `poor quality` (case-insensitive). 

## How to run

### Train

```bash
./run.sh
```

`run.sh` does not activate any environment — activate yours first
(e.g. `conda activate <env>` or `source <venv>/bin/activate`). It calls
`python main.py` with the default hyperparameters. Adjust by
editing the script or by overriding flags at the command line:

```bash
python main.py --epochs 10 --batch_size 4 \
  --data_path /your/videos \
  --excel_path /your/labels.xlsx \
  --pretrained_path /your/ckpt.pth \
  --output_dir ./experiments/finetune
```


### Outputs

When training completes, `./experiments/finetune/` contains:

- `experiment_results.json` — full record: training history per epoch,
  best/final accuracies, per-class precision/recall/F1, confusion matrix,
  timing, hardware, and an embedded `pretrained_load_stats` block.
- `experiment_summary.csv` — flat summary table (one row per metric).
- `best_model.pth` — checkpoint of the epoch with the highest test
  accuracy (overwritten only when a new best is reached, so a worse late
  epoch never pollutes it).
- `pretrained_load_stats.json` — written immediately after model
  construction; useful as an audit trail even if training is interrupted.
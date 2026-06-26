# Qwen3-VL Medication-Adherence Video Pipeline

This folder contains two scripts that use Qwen3-VL to analyze short medication-taking videos and assign each one a coarse label.

| Script | Purpose |
| --- | --- |
| `qwen3.py` | Run Qwen3-VL on each video and save raw answers to 4 medical-context questions as `*_results.json`. |
| `process_json.py` | Walk a decision tree over those answers and produce one label per video (`Positive` / `Negative` / `Uncertain` / `Poor Quality`). |

Pipeline: `videos + index.xlsx` → `qwen3.py` → `*_results.json` → `process_json.py` → `labels.csv`.

---

## 1. Environment

- **Python**: 3.10 or newer
- **GPU**: an NVIDIA GPU with enough VRAM for the model you pick.
- **CUDA**: matching driver/runtime for your installed PyTorch build.

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

If `transformers` does not yet expose `Qwen3VLForConditionalGeneration`, upgrade
it from the latest release or `pip install git+https://github.com/huggingface/transformers`
as the model card suggests.

### `requirements.txt`

```
torch>=2.1
transformers>=4.57
accelerate>=0.30
qwen-vl-utils>=0.0.10
pandas>=2.0
openpyxl>=3.1
pillow>=10.0
decord>=0.6
numpy>=1.24
psutil>=5.9
```

---

## 2. Input format

The first script reads a single Excel file. The only required column is
`video_name`, holding paths relative to `--base-path`:

```
video_name
sub01/clip_001.mp4
sub01/clip_002.mp4
sub02/clip_017.mp4
```

Videos can be any container Decord can decode (`.mp4`, `.mov`, ...).

---

## 3. Step 1 — run the model

```bash
python qwen3.py \
    --csv-path ./data/videos.xlsx \
    --base-path ./data/videos \
    --output-dir ./results \
    --model Qwen/Qwen3-VL-32B-Instruct
```

Optional flags: `--max-pixels` (default 288×352), `--fps` (default 10),
`--max-new-tokens` (default 512).

Output per video: `./results/<video_stem>_results.json` containing the 4
answers, timings, and the config used. Re-running skips videos whose JSON
already exists. A single aggregated `experimental_summary.json` /
`experimental_summary.csv` is also written at the end.

---

## 4. Step 2 — turn answers into labels

Batch mode:

```bash
python process_json.py \
    --input-dir ./results \
    --output-csv ./labels.csv
```

Single-file mode (for debugging one video):

```bash
python process_json.py --json-file ./results/clip_001_results.json
```

---

## 5. Output columns (`labels.csv`)

| Column | Meaning |
| --- | --- |
| `file_name` | The JSON file the row was derived from. |
| `video_name` | The original `video_name` from the input Excel. |
| `original_label` | Whatever was stored in the JSON as `video_label` (or `Unknown`). |
| `predicted_label` | One of `Positive`, `Negative`, `Uncertain`, `Poor Quality`. |
| `q1_lighting` / `q2_face` / `q3_action` / `q4_pill` | Lower-cased text extracted after `Answer: ` for each question. |

If any rows carry an `original_label`, the script also prints overall agreement
and a confusion matrix to stdout.

---


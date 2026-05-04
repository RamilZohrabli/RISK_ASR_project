# Azerbaijani ASR Pipeline (Whisper Tiny, CPU-Friendly)

This repo implements a working ASR pipeline for Azerbaijani (az) using Whisper Tiny: baseline inference + WER/CER (Part A) and a small fine-tuning attempt (Part B).

## Model and Dataset
- Base model: `openai/whisper-tiny` (default for CPU)
- Fast dataset (default): `google/fleurs` (config: `az_az`) — small + quick download
- Optional dataset: `mozilla-foundation/common_voice_17_0` (config: `az`) — larger (may require HF token / longer download)

## Quick Setup
```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If Common Voice download fails with an empty dataset, accept the dataset terms on Hugging Face and set a token:
```bash
$env:HF_TOKEN = "<your_hf_token>"
```

If the HF dataset is empty, download Common Voice from Mozilla Data Collective and pass the local path:
```bash
python part_a/run_part_a.py --local_cv_dir "C:\path\to\common_voice_17_0"
```

## Part A: Baseline Inference + WER/CER
```bash
python part_a/run_part_a.py --dataset fleurs --max_samples 50 --device cpu
```
Outputs:
- `results/part_a_predictions.csv`
- `results/part_a_summary.json`
- `results/part_a_summary.md`

## Part B: Fine-Tuning (Small Subset)
Recommended to run on Colab/Kaggle GPU.

### Train
```bash
python part_b/train_whisper_small.py \
  --max_train_samples 120 \
  --max_eval_samples 40 \
  --num_train_epochs 2
```
Outputs:
- `results/whisper_tiny_finetuned/` (best checkpoint)
- `results/part_b_log.json`

### Evaluate Base vs Fine-Tuned
```bash
python part_b/eval_part_b.py --dataset fleurs --max_samples 50 --device cpu
```
Outputs:
- `results/part_b_comparison.csv`
- `results/part_b_predictions.csv`

### Plot Training Curves
```bash
python part_b/plot_metrics.py
```
Outputs:
- `results/part_b_training_curves.png`

## Results

### Part A
| Metric | Value |
|---|---|
| Avg WER (%) | 46.26 |
| Avg CER (%) | 12.08 |

### Part B Comparison
| Metric | Base | Fine-Tuned |
|---|---|---|
| WER (%) | 161.38 | 93.97 |
| CER (%) | 143.00 | 46.20 |

Note: Part B eval was run on 20 samples (CPU speed).

## Notes
- For faster runs on CPU, reduce `--max_samples`.
- Whisper performs better with clean audio and consistent sampling rates.

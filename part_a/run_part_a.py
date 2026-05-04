import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd
import torch
from datasets import load_dataset, Audio
from jiwer import wer, cer
from transformers import pipeline


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_local_common_voice(local_dir: str, split: str) -> "datasets.Dataset":
    base_dir = Path(local_dir)
    tsv_path = base_dir / f"{split}.tsv"
    if not tsv_path.exists():
        raise ValueError(f"Missing split file: {tsv_path}")

    dataset = load_dataset(
        "csv",
        data_files=str(tsv_path),
        delimiter="\t",
        split="train",
    )
    clips_dir = base_dir / "clips"
    dataset = dataset.map(lambda x: {"audio": str(clips_dir / x["path"])}, remove_columns=[])
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset


def load_hf_common_voice(
    dataset_name: str,
    dataset_config: str,
    split: str,
    token: Optional[str],
) -> "datasets.Dataset":
    dataset = load_dataset(dataset_name, dataset_config, split=split, token=token or None)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset


def run_inference(args) -> List[Dict]:
    # Fast-by-default: FLEURS (az_az) is small and downloads quickly.
    if args.dataset == "fleurs":
        print(f"Loading dataset: google/fleurs (az_az), split={args.split}")
        dataset = load_dataset("google/fleurs", "az_az", split=args.split, trust_remote_code=True)
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        dataset = dataset.filter(lambda x: x.get("transcription") is not None and x.get("transcription") != "")
        text_column = "transcription"
    else:
        # Optionally support Common Voice (or any HF dataset with audio + text)
        if args.local_cv_dir:
            print(f"Loading local Common Voice from: {args.local_cv_dir}")
            dataset = load_local_common_voice(args.local_cv_dir, args.split)
        else:
            print(f"Loading dataset from Hugging Face: {args.dataset_name} ({args.dataset_config})")
            dataset = load_hf_common_voice(args.dataset_name, args.dataset_config, args.split, args.hf_token)

        dataset = dataset.filter(lambda x: x.get(args.text_column) is not None and x.get(args.text_column) != "")
        text_column = args.text_column

    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    print(f"Running inference on {len(dataset)} samples...")

    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model_name,
        device=device,
        chunk_length_s=30,
        stride_length_s=5,
        generate_kwargs={"language": "azerbaijani", "task": "transcribe"},
    )

    results = []

    for i, row in enumerate(dataset):
        if i % 5 == 0:
            print(f"[{i}/{len(dataset)}] processing...")

        audio = row["audio"]
        pred = asr({"array": audio["array"], "sampling_rate": audio["sampling_rate"]})

        prediction = pred["text"] if isinstance(pred, dict) else str(pred)
        reference = row[text_column]

        norm_pred = normalize_text(prediction)
        norm_ref = normalize_text(reference)

        results.append({
            "id": row.get("id", str(i)),
            "reference": reference,
            "prediction": prediction,
            "wer": wer(norm_ref, norm_pred),
            "cer": cer(norm_ref, norm_pred),
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="openai/whisper-small")
    parser.add_argument(
        "--dataset",
        default="fleurs",
        help="Use 'fleurs' for fast demo, or 'common_voice' to use Common Voice args.",
    )
    parser.add_argument("--dataset_name", default="mozilla-foundation/common_voice_17_0")
    parser.add_argument("--dataset_config", default="az")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text_column", default="sentence")
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument(
        "--local_cv_dir",
        default="",
        help="Path to local Common Voice folder (contains clips/ and split TSVs).",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    results = run_inference(args)
    df = pd.DataFrame(results)

    df.to_csv(f"{args.output_dir}/part_a_predictions.csv", index=False)

    avg_wer = df["wer"].mean() * 100
    avg_cer = df["cer"].mean() * 100

    best = df.nsmallest(5, "wer")
    worst = df.nlargest(5, "wer")

    summary = {
        "avg_wer": avg_wer,
        "avg_cer": avg_cer,
        "best_samples": best.to_dict(orient="records"),
        "worst_samples": worst.to_dict(orient="records"),
    }

    with open(f"{args.output_dir}/part_a_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(args.output_dir, "part_a_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Part A — Baseline (Azerbaijani ASR)\n\n")
        f.write(f"- Model: `{args.model_name}`\n")
        f.write(f"- Dataset: `{args.dataset_name}` / `{args.dataset_config}` (split: `{args.split}`)\n")
        f.write(f"- Samples: {len(df)}\n\n")
        f.write("| Metric | Value |\n|---|---:|\n")
        f.write(f"| Avg WER (%) | {avg_wer:.2f} |\n")
        f.write(f"| Avg CER (%) | {avg_cer:.2f} |\n\n")

        f.write("## Best 5 (lowest WER)\n\n")
        for _, r in best.iterrows():
            f.write(f"- id: `{r['id']}` | WER: {r['wer']*100:.2f}% | CER: {r['cer']*100:.2f}%\n")
            f.write(f"  - ref: {r['reference']}\n")
            f.write(f"  - hyp: {r['prediction']}\n")

        f.write("\n## Worst 5 (highest WER)\n\n")
        for _, r in worst.iterrows():
            f.write(f"- id: `{r['id']}` | WER: {r['wer']*100:.2f}% | CER: {r['cer']*100:.2f}%\n")
            f.write(f"  - ref: {r['reference']}\n")
            f.write(f"  - hyp: {r['prediction']}\n")

    print(f"\n✅ WER: {avg_wer:.2f}%")
    print(f"✅ CER: {avg_cer:.2f}%")
    print(f"Saved: {args.output_dir}/part_a_predictions.csv")
    print(f"Saved: {args.output_dir}/part_a_summary.json")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
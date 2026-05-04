import argparse
import os
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from datasets import Audio, load_dataset

try:
    from huggingface_hub import HfFolder

    def get_hf_token() -> str:
        return HfFolder.get_token() or ""

except ImportError:

    def get_hf_token() -> str:
        return ""
from jiwer import cer, wer
from transformers import pipeline, WhisperProcessor


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_device(device_arg: str) -> int:
    if device_arg == "cpu":
        return -1
    if device_arg == "cuda":
        return 0
    return 0 if torch.cuda.is_available() else -1


def run_eval(model_name: str, dataset, text_column: str, device_arg: str, processor) -> List[Dict]:
    device = resolve_device(device_arg)
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_name,
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        device=device,
        chunk_length_s=30,
        stride_length_s=5,
        generate_kwargs={"language": "azerbaijani", "task": "transcribe"},
    )

    results = []
    for row in dataset:
        audio = row["audio"]
        pred = asr({"array": audio["array"], "sampling_rate": audio["sampling_rate"]})
        prediction = pred["text"] if isinstance(pred, dict) else str(pred)
        reference = row[text_column]
        norm_pred = normalize_text(prediction)
        norm_ref = normalize_text(reference)
        results.append(
            {
                "id": row.get("id", ""),
                "reference": reference,
                "prediction": prediction,
                "wer": wer(norm_ref, norm_pred),
                "cer": cer(norm_ref, norm_pred),
            }
        )
    return results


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
    dataset = dataset.map(
        lambda x: {"audio": str(clips_dir / x["path"])},
        remove_columns=[],
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="openai/whisper-tiny")
    parser.add_argument("--finetuned_model", default="results/whisper_tiny_finetuned")
    parser.add_argument("--dataset", default="fleurs", help="fleurs (fast) or common_voice")
    parser.add_argument("--dataset_name", default="mozilla-foundation/common_voice_17_0")
    parser.add_argument("--dataset_config", default="az")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text_column", default="sentence")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device selection.",
    )
    parser.add_argument(
        "--local_cv_dir",
        default="",
        help="Path to local Common Voice folder (contains clips/ and split TSVs).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    resolved_token = args.hf_token or get_hf_token() or ""
    if args.dataset == "fleurs":
        dataset = load_dataset("google/fleurs", "az_az", split=args.split, trust_remote_code=True)
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        dataset = dataset.filter(lambda x: x.get("transcription") is not None and x.get("transcription") != "")
        text_column = "transcription"
    else:
        if args.local_cv_dir:
            dataset = load_local_common_voice(args.local_cv_dir, args.split)
        else:
            dataset = load_dataset(
                args.dataset_name,
                args.dataset_config,
                split=args.split,
                token=resolved_token or None,
            )
            dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        dataset = dataset.filter(lambda x: x.get(args.text_column) is not None and x.get(args.text_column) != "")
        text_column = args.text_column
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    base_processor = WhisperProcessor.from_pretrained(args.base_model)
    base_results = run_eval(args.base_model, dataset, text_column, args.device, base_processor)

    try:
        ft_processor = WhisperProcessor.from_pretrained(args.finetuned_model)
    except OSError:
        ft_processor = base_processor
    ft_results = run_eval(args.finetuned_model, dataset, text_column, args.device, ft_processor)

    base_df = pd.DataFrame(base_results)
    ft_df = pd.DataFrame(ft_results)

    comparison = pd.DataFrame(
        {
            "metric": ["WER", "CER"],
            "base_model": [base_df["wer"].mean() * 100.0, base_df["cer"].mean() * 100.0],
            "finetuned_model": [ft_df["wer"].mean() * 100.0, ft_df["cer"].mean() * 100.0],
        }
    )

    comparison_path = os.path.join(args.output_dir, "part_b_comparison.csv")
    comparison.to_csv(comparison_path, index=False)

    merged = base_df[["id", "reference", "prediction", "wer", "cer"]].rename(
        columns={"prediction": "base_prediction", "wer": "base_wer", "cer": "base_cer"}
    )
    merged["finetuned_prediction"] = ft_df["prediction"]
    merged["finetuned_wer"] = ft_df["wer"]
    merged["finetuned_cer"] = ft_df["cer"]

    predictions_path = os.path.join(args.output_dir, "part_b_predictions.csv")
    merged.to_csv(predictions_path, index=False)

    print(f"Saved comparison: {comparison_path}")
    print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()

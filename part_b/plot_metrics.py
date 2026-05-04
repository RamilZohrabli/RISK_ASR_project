import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_path", default="results/part_b_log.json")
    parser.add_argument("--output_path", default="results/part_b_training_curves.png")
    args = parser.parse_args()

    with open(args.log_path, "r", encoding="utf-8") as f:
        logs = json.load(f)

    df = pd.DataFrame(logs)

    train_df = df[df["loss"].notna()] if "loss" in df.columns else pd.DataFrame()
    eval_df = df[df["eval_loss"].notna()] if "eval_loss" in df.columns else pd.DataFrame()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if not train_df.empty:
        axes[0].plot(train_df["step"], train_df["loss"], label="train_loss")
    if not eval_df.empty:
        axes[0].plot(eval_df["step"], eval_df["eval_loss"], label="eval_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    if not eval_df.empty:
        if "eval_wer" in eval_df.columns:
            axes[1].plot(eval_df["epoch"], eval_df["eval_wer"] * 100.0, label="WER")
        if "eval_cer" in eval_df.columns:
            axes[1].plot(eval_df["epoch"], eval_df["eval_cer"] * 100.0, label="CER")
    axes[1].set_title("WER/CER per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("%")
    axes[1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    plt.savefig(args.output_path, dpi=200)
    print(f"Saved plot: {args.output_path}")


if __name__ == "__main__":
    main()

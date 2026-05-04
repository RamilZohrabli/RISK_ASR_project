import argparse
import re
import numpy as np
import json
import os
import torch
import inspect
from datasets import load_dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from jiwer import wer, cer

try:
    from transformers import DataCollatorSpeechSeq2SeqWithPadding
except ImportError:
    DataCollatorSpeechSeq2SeqWithPadding = None


def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def prepare(batch, processor):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
    return batch


def compute_metrics(pred, processor):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    pred_norm = [normalize_text(p) for p in pred_str]
    label_norm = [normalize_text(l) for l in label_str]

    return {
        "wer": np.mean([wer(r, p) for r, p in zip(label_norm, pred_norm)]),
        "cer": np.mean([cer(r, p) for r, p in zip(label_norm, pred_norm)]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="openai/whisper-tiny")
    parser.add_argument("--output_dir", default="results/whisper_tiny_finetuned")
    parser.add_argument("--max_train_samples", type=int, default=120)
    parser.add_argument("--max_eval_samples", type=int, default=40)
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--log_path", default="results/part_b_log.json")
    parser.add_argument("--language", default="azerbaijani")

    args = parser.parse_args()

    processor = WhisperProcessor.from_pretrained(args.model_name)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=args.language,
        task="transcribe",
    )
    model.config.suppress_tokens = []

    print("Loading FLEURS dataset...")

    dataset = load_dataset("google/fleurs", "az_az", trust_remote_code=True)

    train = dataset["train"].select(range(min(args.max_train_samples, len(dataset["train"]))))
    val = dataset["validation"].select(range(min(args.max_eval_samples, len(dataset["validation"]))))

    train = train.cast_column("audio", Audio(16000))
    val = val.cast_column("audio", Audio(16000))

    train = train.map(lambda x: prepare(x, processor), remove_columns=train.column_names)
    val = val.map(lambda x: prepare(x, processor), remove_columns=val.column_names)

    args_kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "num_train_epochs": args.num_train_epochs,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "logging_steps": 10,
        "learning_rate": args.learning_rate,
        "fp16": False,
        "report_to": [],
    }

    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_strategy = None
    if "evaluation_strategy" in sig:
        args_kwargs["evaluation_strategy"] = "epoch"
        eval_strategy = "epoch"
    if "save_strategy" in sig:
        args_kwargs["save_strategy"] = "epoch"
    if "predict_with_generate" in sig:
        args_kwargs["predict_with_generate"] = True
    if "load_best_model_at_end" in sig:
        args_kwargs["load_best_model_at_end"] = eval_strategy == "epoch"

    training_args = Seq2SeqTrainingArguments(**args_kwargs)

    if DataCollatorSpeechSeq2SeqWithPadding is not None:
        data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    else:
        def data_collator(features):
            input_features = [{"input_features": f["input_features"]} for f in features]
            label_features = [{"input_ids": f["labels"]} for f in features]

            batch = processor.feature_extractor.pad(input_features, return_tensors="pt")
            labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")

            labels = labels_batch["input_ids"].masked_fill(
                labels_batch["attention_mask"].ne(1),
                -100,
            )
            batch["labels"] = labels
            return batch

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train,
        "eval_dataset": val,
        "data_collator": data_collator,
        "compute_metrics": lambda p: compute_metrics(p, processor),
    }
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = processor.tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # Save log history for plotting (loss + eval_wer per epoch).
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    with open(args.log_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=2)
    print(f"Saved training logs: {args.log_path}")


if __name__ == "__main__":
    main()
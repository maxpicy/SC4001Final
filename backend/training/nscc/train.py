"""Fine-tune ModernBERT on the GoEmotions+MELD merge. Run from `code/` on NSCC in a PBS GPU job after `module load pytorch/2.6.0-py3-cu11.8`."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, Trainer, TrainingArguments,
)

from label_mapping import EKMAN_LABELS, ID_TO_LABEL, LABEL_TO_ID

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


def load_split(path: str) -> Dataset:
    return Dataset.from_json(path)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id (answerdotai/ModernBERT-base|large)")
    ap.add_argument("--data-dir", required=True, help="Directory with train/val/test.jsonl")
    ap.add_argument("--output-dir", required=True, help="Where to save the trained checkpoint")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    log.info("Device: %s, CUDA available: %s",
             "cuda" if torch.cuda.is_available() else "cpu",
             torch.cuda.is_available())
    if torch.cuda.is_available():
        log.info("  GPU: %s", torch.cuda.get_device_name(0))

    log.info("Loading datasets from %s", args.data_dir)
    train_ds = load_split(os.path.join(args.data_dir, "train.jsonl"))
    val_ds   = load_split(os.path.join(args.data_dir, "val.jsonl"))
    test_ds  = load_split(os.path.join(args.data_dir, "test.jsonl"))
    log.info("Sizes: train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))

    log.info("Loading tokenizer + model: %s", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(EKMAN_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding=False,
            truncation=True,
            max_length=args.max_length,
        )

    log.info("Tokenizing splits...")
    train_tok = train_ds.map(tokenize, batched=True, remove_columns=["text", "label_name"])
    val_tok   = val_ds.map(tokenize,   batched=True, remove_columns=["text", "label_name"])
    test_tok  = test_ds.map(tokenize,  batched=True, remove_columns=["text", "label_name"])

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    log.info("Training...")
    trainer.train()

    log.info("Final evaluation on test split...")
    test_metrics = trainer.evaluate(test_tok, metric_key_prefix="test")
    log.info("Test metrics: %s", test_metrics)

    preds_logits = trainer.predict(test_tok)
    preds = np.argmax(preds_logits.predictions, axis=-1)
    labels = preds_logits.label_ids
    report = classification_report(
        labels, preds, target_names=EKMAN_LABELS, zero_division=0, digits=3,
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(EKMAN_LABELS))))

    log.info("Saving best model to %s", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump({k: float(v) if isinstance(v, (int, float, np.floating)) else v
                   for k, v in test_metrics.items()}, f, indent=2)

    md = ["# Test-set evaluation\n\n",
          f"**Model**: `{args.model}`  \n",
          f"**Epochs**: {args.epochs}  **Batch**: {args.batch_size}  **LR**: {args.lr}\n\n",
          "## Headline metrics\n\n",
          f"- accuracy:   {test_metrics.get('test_accuracy', 0):.4f}\n",
          f"- macro_f1:   {test_metrics.get('test_macro_f1', 0):.4f}\n",
          f"- weighted_f1: {test_metrics.get('test_weighted_f1', 0):.4f}\n\n",
          "## Classification report\n\n```\n", report, "\n```\n\n",
          "## Confusion matrix (rows=true, cols=pred)\n\n",
          "| | " + " | ".join(EKMAN_LABELS) + " |\n",
          "|---|" + "---|" * len(EKMAN_LABELS) + "\n"]
    for i, name in enumerate(EKMAN_LABELS):
        md.append(f"| **{name}** | " + " | ".join(str(int(x)) for x in cm[i]) + " |\n")
    with open(os.path.join(args.output_dir, "results.md"), "w") as f:
        f.write("".join(md))

    log.info("Done. Saved to %s", args.output_dir)


if __name__ == "__main__":
    main()

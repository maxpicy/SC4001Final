"""Build a balanced 6-dataset training corpus following j-hartmann's recipe. Outputs train/val/test jsonl with fields text, label, label_name, source."""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
from collections import Counter
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from label_mapping import (
    CROWDFLOWER_TO_EKMAN, EKMAN_LABELS, GO_EMOTIONS_TO_EKMAN, ISEAR_TO_EKMAN,
    LABEL_TO_ID, MELD_RENAME, SARAVIA_TO_EKMAN, TWEET_EVAL_TO_EKMAN,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


def load_crowdflower() -> pd.DataFrame:
    log.info("Loading Crowdflower (CSV from tlkh/text-emotion-classification)...")
    url = (
        "https://raw.githubusercontent.com/tlkh/text-emotion-classification/"
        "master/dataset/data/text_emotion.csv"
    )
    df = pd.read_csv(url)
    df = df.rename(columns={"sentiment": "label_raw", "content": "text"})[["text", "label_raw"]]
    df["label_name"] = df["label_raw"].str.lower().map(CROWDFLOWER_TO_EKMAN)
    df = df.dropna(subset=["label_name"]).drop(columns=["label_raw"])
    df["source"] = "crowdflower"
    log.info("Crowdflower: %d rows after mapping", len(df))
    return df


def load_saravia() -> pd.DataFrame:
    log.info("Loading Saravia (dair-ai/emotion)...")
    from datasets import load_dataset
    ds = load_dataset("dair-ai/emotion")
    label_names = ds["train"].features["label"].names
    rows = []
    for split in ds:
        for ex in ds[split]:
            label_str = label_names[ex["label"]].lower()
            ekman = SARAVIA_TO_EKMAN.get(label_str)
            if ekman is None:
                continue
            rows.append({"text": ex["text"], "label_name": ekman, "source": "saravia"})
    df = pd.DataFrame(rows)
    log.info("Saravia: %d rows after mapping", len(df))
    return df


def load_goemotions() -> pd.DataFrame:
    log.info("Loading GoEmotions (simplified)...")
    from datasets import load_dataset
    ds = load_dataset("go_emotions", "simplified")
    label_names = ds["train"].features["labels"].feature.names
    rows = []
    for split in ds:
        for ex in ds[split]:
            labels = ex["labels"]
            if len(labels) != 1:
                continue
            label_str = label_names[labels[0]]
            ekman = GO_EMOTIONS_TO_EKMAN.get(label_str)
            if ekman is None:
                continue
            rows.append({"text": ex["text"], "label_name": ekman, "source": "goemotions"})
    df = pd.DataFrame(rows)
    log.info("GoEmotions: %d single-label rows after mapping", len(df))
    return df


def load_isear() -> pd.DataFrame:
    log.info("Loading ISEAR (gsri-18)...")
    from datasets import load_dataset
    ds = load_dataset("gsri-18/ISEAR-dataset-complete")
    rows = []
    for split in ds:
        for ex in ds[split]:
            label_str = (ex.get("emotion") or "").lower()
            text = ex.get("content")
            if not text or not label_str:
                continue
            ekman = ISEAR_TO_EKMAN.get(label_str)
            if ekman is None:
                continue
            rows.append({"text": text, "label_name": ekman, "source": "isear"})
    df = pd.DataFrame(rows)
    log.info("ISEAR: %d rows after mapping", len(df))
    return df


def load_meld() -> pd.DataFrame:
    log.info("Loading MELD (declare-lab CSVs)...")
    base = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD"
    splits = ["train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv"]
    frames = []
    for fname in splits:
        url = f"{base}/{fname}"
        log.info("  fetching %s", url)
        df = pd.read_csv(url)
        df = df[["Utterance", "Emotion"]].rename(
            columns={"Utterance": "text", "Emotion": "label_raw"}
        )
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["label_name"] = df["label_raw"].str.lower().map(MELD_RENAME)
    df = df.dropna(subset=["label_name"]).drop(columns=["label_raw"])
    df["source"] = "meld"
    log.info("MELD: %d rows after mapping", len(df))
    return df


def load_tweet_eval() -> pd.DataFrame:
    """Cardiff NLP's parquet-accessible substitute for SemEval-2018 Task 1."""
    log.info("Loading TweetEval (cardiffnlp/tweet_eval config emotion)...")
    from datasets import load_dataset
    ds = load_dataset("cardiffnlp/tweet_eval", "emotion")
    label_names = ds["train"].features["label"].names
    rows = []
    for split in ds:
        for ex in ds[split]:
            label_str = label_names[ex["label"]].lower()
            ekman = TWEET_EVAL_TO_EKMAN.get(label_str)
            if ekman is None:
                continue
            rows.append({"text": ex["text"], "label_name": ekman, "source": "tweet_eval"})
    df = pd.DataFrame(rows)
    log.info("TweetEval: %d rows after mapping", len(df))
    return df


def balance_and_split(
    df: pd.DataFrame, seed: int = 42, target_per_class: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Downsample per-class then 80/10/10 split. Val is added (vs j-hartmann's 80/20) so HF Trainer's eval_strategy='epoch' works."""
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"])
    df["label"] = df["label_name"].map(LABEL_TO_ID).astype(int)

    log.info("Pre-balance distribution (deduped):")
    for lbl in EKMAN_LABELS:
        sub = df[df["label_name"] == lbl]
        sources = dict(Counter(sub["source"]).most_common())
        log.info("  %-10s %5d  sources: %s", lbl, len(sub), sources)

    counts = df["label_name"].value_counts()
    cap = target_per_class or counts.min()
    log.info("Balancing all classes to %d examples each.", cap)

    rng = np.random.default_rng(seed)
    parts = []
    for lbl in EKMAN_LABELS:
        sub = df[df["label_name"] == lbl]
        if len(sub) > cap:
            idx = rng.choice(len(sub), size=cap, replace=False)
            sub = sub.iloc[idx]
        parts.append(sub)
    balanced = pd.concat(parts, ignore_index=True).sample(
        frac=1.0, random_state=seed
    ).reset_index(drop=True)

    log.info("Post-balance: %d total examples", len(balanced))
    for lbl in EKMAN_LABELS:
        sub = balanced[balanced["label_name"] == lbl]
        log.info("  %-10s %d", lbl, len(sub))

    train_full, test = train_test_split(
        balanced, test_size=0.20, random_state=seed, stratify=balanced["label"]
    )
    # 0.125 of 0.80 = 0.10 of total
    train, val = train_test_split(
        train_full, test_size=0.125, random_state=seed,
        stratify=train_full["label"],
    )
    log.info("Splits: train=%d val=%d test=%d", len(train), len(val), len(test))
    return train, val, test


def write_jsonl(df: pd.DataFrame, path: str) -> None:
    with io.open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps({
                "text": row["text"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "source": row["source"],
            }) + "\n")
    log.info("Wrote %s (%d rows)", path, len(df))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="Output directory for jsonl files")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--target-per-class", type=int, default=None,
        help="Balance to this many examples per class. Default = smallest-class size.",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    frames = [
        load_crowdflower(),
        load_saravia(),
        load_goemotions(),
        load_isear(),
        load_meld(),
        load_tweet_eval(),
    ]
    combined = pd.concat(frames, ignore_index=True)
    log.info("Combined: %d rows across %d sources", len(combined),
             combined["source"].nunique())

    train_df, val_df, test_df = balance_and_split(
        combined, seed=args.seed, target_per_class=args.target_per_class,
    )

    write_jsonl(train_df, os.path.join(args.out_dir, "train.jsonl"))
    write_jsonl(val_df,   os.path.join(args.out_dir, "val.jsonl"))
    write_jsonl(test_df,  os.path.join(args.out_dir, "test.jsonl"))

    log.info("Done.")


if __name__ == "__main__":
    main()

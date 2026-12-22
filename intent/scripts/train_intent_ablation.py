from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


DOMAINS = {
    "auto-insurance",
    "life-insurance",
    "health-insurance",
    "other-insurance",
    "home-insurance",
    "retirement-plans",
}


def normalize(text):
    return " ".join(str(text).casefold().split())


def fingerprint(records):
    text = json.dumps(records, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


class FocalCBTrainer(Trainer):
    def __init__(self, *args, weights, gamma=1.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = weights
        self.gamma = gamma
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs, return_outputs=False, **kwargs
    ):
        labels = inputs["labels"]
        outputs = model(**{
            key: value
            for key, value in inputs.items()
            if key != "labels"
        })

        log_p = F.log_softmax(outputs.logits, dim=-1)
        log_pt = log_p.gather(1, labels[:, None]).squeeze(1)
        weights = self.weights.to(
            device=outputs.logits.device,
            dtype=outputs.logits.dtype,
        )

        loss = (
            weights[labels]
            * (1 - log_pt.exp()).pow(self.gamma)
            * (-log_pt)
        ).mean()

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--exclude-queries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss", choices=["ce", "focal_cb"], required=True)
    parser.add_argument(
        "--model-name", default="microsoft/deberta-v3-base"
    )
    parser.add_argument("--seed", type=int, default=549)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Choose a new, empty output directory.")

    set_seed(args.seed)
    df = pd.read_csv(args.dataset)

    if not {"utterance", "label"}.issubset(df.columns):
        raise ValueError("CSV needs utterance and label columns.")

    original_count = len(df)
    df = df.dropna(subset=["utterance", "label"]).copy()
    df["utterance"] = df["utterance"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df["_normalized"] = df["utterance"].map(normalize)

    df = df[
        ~df["_normalized"].isin(["", "nan", "none"])
    ].copy()

    # Remove repeated text-label pairs, then conflicting labels.
    df = df.drop_duplicates(["_normalized", "label"])
    conflicting = df["_normalized"].duplicated(keep=False)
    conflicting_count = int(conflicting.sum())
    df = df[~conflicting].copy()

    with args.exclude_queries.open(encoding="utf-8") as file:
        final_queries = [
            json.loads(line) for line in file if line.strip()
        ]

    final_texts = set()
    for query in final_queries:
        text = query.get("question", query.get("text"))
        if not isinstance(text, str):
            raise ValueError("Invalid final evaluation question.")
        final_texts.add(normalize(text))

    overlap = df["_normalized"].isin(final_texts)
    excluded_count = int(overlap.sum())
    df = df[~overlap].copy()

    if set(df["label"]) != DOMAINS:
        raise ValueError(
            f"Expected six domains, found {sorted(set(df['label']))}"
        )

    df = df[["utterance", "label"]].reset_index(drop=True)
    df["example_id"] = [
        f"combined_{i:06d}" for i in range(len(df))
    ]

    dataset_hash = fingerprint(df.to_dict("records"))

    train_val, test = train_test_split(
        df,
        test_size=0.20,
        random_state=args.seed,
        stratify=df["label"],
    )
    train, val = train_test_split(
        train_val,
        test_size=0.10 / 0.80,
        random_state=args.seed,
        stratify=train_val["label"],
    )

    train, val, test = [
        frame.reset_index(drop=True).copy()
        for frame in [train, val, test]
    ]

    encoder = LabelEncoder()
    train["labels"] = encoder.fit_transform(train["label"])
    val["labels"] = encoder.transform(val["label"])
    n_labels = len(encoder.classes_)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test.to_csv(args.output_dir / "test_ground_truth.csv", index=False)

    save_json(args.output_dir / "split.json", {
        "dataset_fingerprint": dataset_hash,
        "seed": args.seed,
        "train_ids": train["example_id"].tolist(),
        "validation_ids": val["example_id"].tolist(),
        "test_ids": test["example_id"].tolist(),
    })

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, use_fast=False
    )

    def build_dataset(frame, labeled):
        columns = ["utterance"] + (["labels"] if labeled else [])
        ds = Dataset.from_pandas(
            frame[columns], preserve_index=False
        )
        ds = ds.map(
            lambda batch: tokenizer(
                batch["utterance"],
                truncation=True,
                padding=False,
                max_length=args.max_length,
            ),
            batched=True,
        )
        return ds.remove_columns(["utterance"])

    train_ds = build_dataset(train, True)
    val_ds = build_dataset(val, True)
    test_ds = build_dataset(test, False)

    def compute_metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]

        predicted = logits.argmax(axis=1)
        gold = prediction.label_ids
        p, r, f, _ = precision_recall_fscore_support(
            gold, predicted, average="weighted", zero_division=0
        )
        return {
            "accuracy": accuracy_score(gold, predicted),
            "precision_w": p,
            "recall_w": r,
            "f1_w": f,
            "f1_macro": f1_score(
                gold, predicted,
                labels=range(n_labels),
                average="macro",
                zero_division=0,
            ),
        }

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=n_labels,
        problem_type="single_label_classification",
        id2label={
            i: str(label)
            for i, label in enumerate(encoder.classes_)
        },
        label2id={
            str(label): i
            for i, label in enumerate(encoder.classes_)
        },
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_w",
        greater_is_better=True,
        learning_rate=1e-5,
        num_train_epochs=6,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        warmup_ratio=0.1,
        weight_decay=0.01,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        save_total_limit=2,
    )

    kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    weights = None
    if args.loss == "focal_cb":
        counts = np.bincount(train["labels"], minlength=n_labels)
        weights = 0.001 / np.maximum(
            1 - np.power(0.999, counts), 1e-8
        )
        weights = np.clip(weights / weights.mean(), 0.5, 3.0)
        trainer = FocalCBTrainer(
            **kwargs,
            weights=torch.tensor(weights, dtype=torch.float32),
        )
    else:
        trainer = Trainer(**kwargs)

    save_json(args.output_dir / "config.json", {
        "task": "six-domain insurance classification",
        "dataset": str(args.dataset),
        "dataset_fingerprint": dataset_hash,
        "original_rows": original_count,
        "cleaned_rows": len(df),
        "conflicting_rows_removed": conflicting_count,
        "final_rag_overlap_rows_removed": excluded_count,
        "model_name": args.model_name,
        "loss": args.loss,
        "seed": args.seed,
        "max_length": args.max_length,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "train_examples": len(train),
        "validation_examples": len(val),
        "test_examples": len(test),
        "train_label_counts": train["label"].value_counts().to_dict(),
        "checkpoint_selection": "validation argmax weighted F1",
        "cb_weights": weights.tolist() if weights is not None else None,
        "focal_gamma": 1.8 if weights is not None else None,
        "cb_beta": 0.999 if weights is not None else None,
    })

    def save_predictions(predicted, name):
        output = test.copy()
        output["predicted_intent"] = predicted
        output.to_csv(args.output_dir / name, index=False)

    # Same seed and training split give identical simple baselines
    # across CE/focal runs.
    rng = np.random.default_rng(args.seed)
    save_predictions(
        rng.choice(encoder.classes_, size=len(test)),
        "random_predictions.csv",
    )
    majority = train["label"].value_counts().index[0]
    save_predictions(
        np.full(len(test), majority),
        "majority_predictions.csv",
    )

    trainer.train()
    save_json(
        args.output_dir / "validation_metrics.json",
        trainer.evaluate(),
    )

    final_dir = args.output_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    save_json(
        final_dir / "intent_labels.json",
        encoder.classes_.tolist(),
    )

    test_logits = trainer.predict(test_ds).predictions
    test_probs = torch.tensor(test_logits).softmax(dim=1).numpy()

    save_predictions(
        encoder.inverse_transform(test_probs.argmax(axis=1)),
        "argmax_predictions.csv",
    )

    if args.loss == "focal_cb":
        prediction = trainer.predict(val_ds)
        probs = torch.tensor(
            prediction.predictions
        ).softmax(dim=1).numpy()
        gold = prediction.label_ids
        grid = np.linspace(0.2, 0.8, 25)
        offsets = np.zeros(n_labels)

        for k in range(n_labels):
            binary_gold = (gold == k).astype(int)
            scores = [
                f1_score(
                    binary_gold,
                    (probs[:, k] >= threshold).astype(int),
                    zero_division=0,
                )
                for threshold in grid
            ]
            offsets[k] = grid[int(np.argmax(scores))]

        # Preserve the earlier offset convention.
        offsets = np.clip(offsets - 0.03, 0.1, 0.9)
        np.save(final_dir / "class_offsets.npy", offsets)

        save_predictions(
            encoder.inverse_transform(
                (test_probs - offsets[None, :]).argmax(axis=1)
            ),
            "offset_predictions.csv",
        )

    print(f"Saved experiment: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
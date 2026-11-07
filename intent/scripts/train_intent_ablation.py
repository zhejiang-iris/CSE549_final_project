from __future__ import annotations

import argparse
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="microsoft/deberta-v3-base",
    )
    parser.add_argument(
        "--loss",
        choices=["ce", "focal_cb"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    return parser.parse_args()


class FocalCBTrainer(Trainer):
    def __init__(self, *args, cb_weights, gamma, **kwargs):
        super().__init__(*args, **kwargs)
        self.cb_weights = cb_weights
        self.gamma = gamma

        # Custom loss uses its own per-batch mean.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        **kwargs,
    ):
        labels = inputs["labels"]

        # Avoid calculating the model's unused default CE loss.
        model_inputs = {
            key: value
            for key, value in inputs.items()
            if key != "labels"
        }
        outputs = model(**model_inputs)

        log_p = F.log_softmax(outputs.logits, dim=-1)
        log_pt = log_p.gather(
            1, labels.unsqueeze(1)
        ).squeeze(1)

        weights = self.cb_weights.to(
            device=outputs.logits.device,
            dtype=outputs.logits.dtype,
        )

        loss = (
            weights[labels]
            * (1.0 - log_pt.exp()).pow(self.gamma)
            * (-log_pt)
        ).mean()

        return (loss, outputs) if return_outputs else loss


def main():
    args = parse_args()

    # Avoid accidentally mixing experiments or overwriting results.
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"{args.output_dir} is not empty. "
            "Choose a new experiment directory."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    for name, frame in [("train", train), ("test", test)]:
        if frame["UTTERANCES"].isna().any():
            raise ValueError(f"{name} has missing utterances.")

    if train["INTENT_NAME"].isna().any():
        raise ValueError("Training labels are missing.")

    train = train.reset_index(drop=True)
    train["source_row_id"] = np.arange(len(train))

    encoder = LabelEncoder()
    train["labels"] = encoder.fit_transform(
        train["INTENT_NAME"]
    )
    n_labels = len(encoder.classes_)

    training_df, validation_df = train_test_split(
        train,
        test_size=0.1,
        random_state=args.seed,
        stratify=train["labels"],
    )

    # Save the exact split for reproducibility.
    (args.output_dir / "split.json").write_text(
        json.dumps({
            "train_source_row_ids": (
                training_df["source_row_id"].tolist()
            ),
            "validation_source_row_ids": (
                validation_df["source_row_id"].tolist()
            ),
        }, indent=2),
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=False,
    )

    def build_dataset(frame, labeled):
        columns = ["UTTERANCES"]
        if labeled:
            columns.append("labels")

        ds = Dataset.from_pandas(
            frame[columns],
            preserve_index=False,
        )

        def tokenize(batch):
            return tokenizer(
                batch["UTTERANCES"],
                truncation=True,
                padding=False,
                max_length=256,
            )

        ds = ds.map(tokenize, batched=True)

        keep = {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "labels",
        }
        ds = ds.remove_columns([
            column
            for column in ds.column_names
            if column not in keep
        ])

        return ds

    train_ds = build_dataset(training_df, True)
    validation_ds = build_dataset(validation_df, True)
    test_ds = build_dataset(test, False)

    def compute_metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]

        y_pred = logits.argmax(axis=1)
        y_true = prediction.label_ids

        precision, recall, weighted_f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        )

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=np.arange(n_labels),
            average="macro",
            zero_division=0,
        )

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_w": precision,
            "recall_w": recall,
            "f1_w": weighted_f1,
            "f1_macro": macro_f1,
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
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=6,
        warmup_ratio=0.1,
        label_smoothing_factor=0.0,
        weight_decay=0.01,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        save_total_limit=2,
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": validation_ds,
        "processing_class": tokenizer,
        "data_collator": DataCollatorWithPadding(tokenizer),
        "compute_metrics": compute_metrics,
        "callbacks": [
            EarlyStoppingCallback(
                early_stopping_patience=2
            )
        ],
    }

    gamma = 1.8
    beta = 0.999
    cb_weights = None

    if args.loss == "focal_cb":
        counts = np.bincount(
            training_df["labels"].to_numpy(),
            minlength=n_labels,
        )
        effective_numbers = 1.0 - np.power(beta, counts)

        weights = (
            (1.0 - beta)
            / np.maximum(effective_numbers, 1e-8)
        )
        weights = weights / weights.mean()
        weights = np.clip(weights, 0.5, 3.0)
        cb_weights = weights.tolist()

        trainer = FocalCBTrainer(
            **trainer_kwargs,
            cb_weights=torch.tensor(
                weights, dtype=torch.float32
            ),
            gamma=gamma,
        )
    else:
        trainer = Trainer(**trainer_kwargs)

    config = {
        "model_name": args.model_name,
        "loss": args.loss,
        "seed": args.seed,
        "max_length": 256,
        "train_examples": len(training_df),
        "validation_examples": len(validation_df),
        "test_examples": len(test),
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "checkpoint_selection": "validation argmax weighted F1",
        "gamma": gamma if args.loss == "focal_cb" else None,
        "beta": beta if args.loss == "focal_cb" else None,
        "cb_weights": cb_weights,
    }

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    trainer.train()

    validation_metrics = trainer.evaluate()
    (args.output_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2),
        encoding="utf-8",
    )

    final_dir = args.output_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    (final_dir / "intent_labels.json").write_text(
        json.dumps(encoder.classes_.tolist(), indent=2),
        encoding="utf-8",
    )

    test_logits = trainer.predict(test_ds).predictions
    test_probs = torch.softmax(
        torch.tensor(test_logits), dim=1
    ).numpy()

    def save_predictions(ids, filename):
        output = test.reset_index(drop=True).copy()
        output["predicted_intent"] = (
            encoder.inverse_transform(ids)
        )
        output.to_csv(
            args.output_dir / filename,
            index=False,
        )

    save_predictions(
        test_probs.argmax(axis=1),
        "argmax_predictions.csv",
    )

    if args.loss == "focal_cb":
        validation_prediction = trainer.predict(validation_ds)
        validation_probs = torch.softmax(
            torch.tensor(validation_prediction.predictions),
            dim=1,
        ).numpy()
        y_validation = validation_prediction.label_ids

        grid = np.linspace(0.2, 0.8, 25)
        offsets = np.zeros(n_labels)

        for label_id in range(n_labels):
            binary_gold = (
                y_validation == label_id
            ).astype(int)

            scores = [
                f1_score(
                    binary_gold,
                    (
                        validation_probs[:, label_id] >= threshold
                    ).astype(int),
                    zero_division=0,
                )
                for threshold in grid
            ]

            offsets[label_id] = grid[int(np.argmax(scores))]

        # Match your original calibration rule.
        offsets = np.clip(offsets - 0.03, 0.1, 0.9)

        np.save(final_dir / "class_offsets.npy", offsets)

        save_predictions(
            (test_probs - offsets[None, :]).argmax(axis=1),
            "offset_predictions.csv",
        )

    print(f"\nExperiment saved in {args.output_dir}")


if __name__ == "__main__":
    main()
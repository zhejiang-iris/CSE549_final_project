import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


def evaluate_predictions(y_true, y_pred, classes):
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    classes = np.asarray(classes, dtype=str)

    unknown_gold = set(y_true) - set(classes)
    if unknown_gold:
        raise ValueError(
            f"Test labels absent from training label space: {unknown_gold}"
        )

    # Treat invalid generated predictions as errors, not as rows to exclude.
    # Include them in metric accounting with zero ground-truth support.
    invalid = sorted(set(y_pred) - set(classes))
    metric_labels = list(classes) + invalid

    pw, rw, fw, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=metric_labels,
        average="weighted",
        zero_division=0,
    )

    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        average=None,
        zero_division=0,
    )

    metrics = {
        "n_examples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_w": float(pw),
        "recall_w": float(rw),
        "f1_w": float(fw),
        # Fixed training-label universe for macro reporting.
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f1.mean()),
        "invalid_prediction_rate": float(
            np.mean(~np.isin(y_pred, classes))
        ),
    }
    metrics.update({
        f"f1/{label}": float(score)
        for label, score in zip(classes, f1)
    })

    per_class = pd.DataFrame({
        "intent": classes,
        "precision": p,
        "recall": r,
        "f1": f1,
        "support": support,
    })
    return metrics, per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    predictions = pd.read_csv(args.predictions)

    for name, frame in [("train", train), ("test", test)]:
        if frame["INTENT_NAME"].isna().any():
            raise ValueError(f"{name} has missing intent labels.")

    if len(test) != len(predictions):
        raise ValueError("Prediction and test row counts differ.")

    if "UTTERANCES" not in predictions:
        raise ValueError("Prediction CSV must include UTTERANCES.")

    if not test["UTTERANCES"].fillna("").equals(
        predictions["UTTERANCES"].fillna("")
    ):
        raise ValueError("Prediction rows do not match test utterance order.")

    classes = np.sort(train["INTENT_NAME"].astype(str).unique())
    y_pred = predictions["predicted_intent"].fillna("__INVALID__")

    metrics, per_class = evaluate_predictions(
        test["INTENT_NAME"], y_pred, classes
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    per_class.to_csv(args.output_dir / "per_class.csv", index=False)

    print(json.dumps(
        {k: v for k, v in metrics.items() if not k.startswith("f1/")},
        indent=2,
    ))


if __name__ == "__main__":
    main()
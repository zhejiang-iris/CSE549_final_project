from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    run = args.run_dir
    gold = pd.read_csv(run / "test_ground_truth.csv")
    labels = json.loads(
        (run / "final_model/intent_labels.json").read_text()
    )

    if gold[["example_id", "utterance", "label"]].isna().any().any():
        raise ValueError("Missing test ground truth.")

    if gold["example_id"].duplicated().any():
        raise ValueError("Duplicate test IDs.")

    if set(gold["label"]) - set(labels):
        raise ValueError("Unknown ground-truth labels.")

    test_fingerprint = hashlib.sha256(
        gold[["example_id", "utterance", "label"]]
        .to_json(orient="records", force_ascii=False)
        .encode("utf-8")
    ).hexdigest()

    for method in ["random", "majority", "argmax", "offset"]:
        path = run / f"{method}_predictions.csv"
        if not path.exists():
            continue

        predictions = pd.read_csv(path)

        if len(predictions) != len(gold):
            raise ValueError(f"{method}: test size differs.")

        for column in ["example_id", "utterance", "label"]:
            if not predictions[column].equals(gold[column]):
                raise ValueError(
                    f"{method}: {column} does not match test ground truth."
                )

        y_true = gold["label"].astype(str).to_numpy()
        y_pred = (
            predictions["predicted_intent"]
            .fillna("__INVALID__")
            .astype(str)
            .to_numpy()
        )

        # Unknown predictions are errors, not excluded rows.
        invalid_labels = sorted(set(y_pred) - set(labels))
        metric_labels = labels + invalid_labels

        pw, rw, fw, _ = precision_recall_fscore_support(
            y_true, y_pred,
            labels=metric_labels,
            average="weighted",
            zero_division=0,
        )
        p, r, f, support = precision_recall_fscore_support(
            y_true, y_pred,
            labels=labels,
            average=None,
            zero_division=0,
        )

        metrics = {
            "task": "six-domain insurance classification",
            "method": method,
            "n_examples": len(gold),
            "n_classes": len(labels),
            "test_fingerprint": test_fingerprint,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_w": float(pw),
            "recall_w": float(rw),
            "f1_w": float(fw),
            "precision_macro": float(p.mean()),
            "recall_macro": float(r.mean()),
            "f1_macro": float(f.mean()),
            "invalid_prediction_rate": float(
                np.mean(~np.isin(y_pred, labels))
            ),
        }

        output = run / f"{method}_evaluation"
        output.mkdir(parents=True, exist_ok=True)

        (output / "metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )
        pd.DataFrame({
            "domain": labels,
            "precision": p,
            "recall": r,
            "f1": f,
            "support": support,
        }).to_csv(output / "per_class.csv", index=False)

        print(f"\n{method}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
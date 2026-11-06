from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


ROOT = Path(__file__).resolve().parent


def main():
    files = sorted(ROOT.glob("*/test_set_*.csv"))

    rows = []
    for path in files:
        df = pd.read_csv(path)

        truth = df["INTENT_NAME"]
        prediction = df["predicted_intent"]
        labels = sorted(truth.unique())

        correct = truth.eq(prediction)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            truth, prediction, labels=labels, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            truth, prediction, labels=labels, average="weighted", zero_division=0
        )
        rows.append({
            "source_file": path.name,
            "accuracy": correct.mean(),
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_p,
            "weighted_recall": weighted_r,
            "weighted_f1": weighted_f1,
        })

    summary = pd.DataFrame(rows)
    output = ROOT / "model_summary.csv"
    summary.to_csv(output, index=False, encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

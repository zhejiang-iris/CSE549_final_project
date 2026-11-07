from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    if train["INTENT_NAME"].isna().any():
        raise ValueError("Missing training labels.")

    counts = train["INTENT_NAME"].astype(str).value_counts()
    classes = np.sort(counts.index.to_numpy())
    majority_label = counts.index[0]

    rng = np.random.default_rng(args.seed)

    predictions = {
        "random": rng.choice(classes, size=len(test)),
        "majority": np.full(len(test), majority_label),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for method, labels in predictions.items():
        output = test.reset_index(drop=True).copy()
        output["predicted_intent"] = labels
        output.to_csv(
            args.output_dir / f"{method}_predictions.csv",
            index=False,
        )

    config = {
        "seed": args.seed,
        "n_classes": len(classes),
        "n_test_examples": len(test),
        "random_policy": "uniform over training label inventory",
        "majority_label": majority_label,
        "majority_training_count": int(counts.iloc[0]),
        "majority_training_fraction": float(
            counts.iloc[0] / counts.sum()
        ),
    }

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
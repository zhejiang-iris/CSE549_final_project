from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ce-run", type=Path, required=True)
    parser.add_argument("--focal-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    experiments = [
        ("Uniform random", args.ce_run / "random_evaluation/metrics.json"),
        ("Majority class", args.ce_run / "majority_evaluation/metrics.json"),
        ("DeBERTa CE + argmax", args.ce_run / "argmax_evaluation/metrics.json"),
        (
            "DeBERTa focal-CB + argmax",
            args.focal_run / "argmax_evaluation/metrics.json",
        ),
        (
            "DeBERTa focal-CB + offsets",
            args.focal_run / "offset_evaluation/metrics.json",
        ),
    ]

    rows = []
    fingerprints = set()

    for name, path in experiments:
        metrics = json.loads(path.read_text())
        fingerprints.add(metrics["test_fingerprint"])
        rows.append({
            "Method": name,
            "Examples": metrics["n_examples"],
            "Accuracy": metrics["accuracy"],
            "Weighted precision": metrics["precision_w"],
            "Weighted recall": metrics["recall_w"],
            "Weighted F1": metrics["f1_w"],
            "Macro F1": metrics["f1_macro"],
        })

    if len(fingerprints) != 1:
        raise ValueError("Experiments used different test examples.")

    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "intent_comparison.csv", index=False)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharey=True
    )
    y = np.arange(len(df))

    for ax, metric in zip(axes, ["Weighted F1", "Macro F1"]):
        values = 100 * df[metric].to_numpy()
        bars = ax.barh(
            y, values, edgecolor="black", color="#6B7280"
        )
        bars[-1].set_hatch("xx")

        for i, value in enumerate(values):
            ax.text(
                value + 0.8, i, f"{value:.2f}",
                va="center", fontsize=11,
            )

        ax.set_xlim(0, 105)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("F1 score (%)", fontsize=12)
        ax.set_title(metric, fontsize=14)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)

    axes[0].set_yticks(y, df["Method"], fontsize=11)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Six-domain insurance classification — "
        f"{int(df['Examples'].iloc[0]):,} test utterances",
        fontsize=15,
    )
    fig.tight_layout()

    for extension in ["png", "pdf"]:
        fig.savefig(
            args.output_dir / f"intent_comparison.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)

    display = df.copy()
    for column in display.columns:
        if column not in ["Method", "Examples"]:
            display[column] = display[column].map(
                lambda x: f"{100 * x:.2f}%"
            )
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
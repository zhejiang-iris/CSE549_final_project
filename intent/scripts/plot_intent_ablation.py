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
        (
            "Uniform random",
            args.ce_run / "random_evaluation/metrics.json",
            "baseline",
        ),
        (
            "Majority class",
            args.ce_run / "majority_evaluation/metrics.json",
            "baseline",
        ),
        (
            "DeBERTa: CE + argmax",
            args.ce_run / "argmax_evaluation/metrics.json",
            "baseline",
        ),
        (
            "DeBERTa: focal-CB + argmax",
            args.focal_run / "argmax_evaluation/metrics.json",
            "focal",
        ),
        (
            "DeBERTa: focal-CB + offsets",
            args.focal_run / "offset_evaluation/metrics.json",
            "offset",
        ),
    ]

    rows = []
    fingerprints = set()

    for name, path, category in experiments:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing metrics for {name}: {path}\n"
                "Run evaluate_intents.py for the corresponding experiment."
            )

        metrics = json.loads(path.read_text(encoding="utf-8"))

        if metrics["n_classes"] != 6:
            raise ValueError(f"{name} is not a six-class experiment.")

        fingerprints.add(metrics["test_fingerprint"])

        rows.append({
            "Method": name,
            "Category": category,
            "Examples": metrics["n_examples"],
            "Accuracy": metrics["accuracy"],
            "Weighted precision": metrics["precision_w"],
            "Weighted recall": metrics["recall_w"],
            "Weighted F1": metrics["f1_w"],
            "Macro F1": metrics["f1_macro"],
            "Invalid prediction rate": metrics["invalid_prediction_rate"],
        })

    if len(fingerprints) != 1:
        raise ValueError("Methods used different test examples.")

    df = pd.DataFrame(rows)

    if df["Examples"].nunique() != 1:
        raise ValueError("Methods have different test-set sizes.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df.drop(columns="Category").to_csv(
        args.output_dir / "domain_ablation_results.csv",
        index=False,
    )

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 12,
        "pdf.fonttype": 42,
    })

    styles = {
        "baseline": {"color": "#6B7280", "hatch": ""},
        "focal": {"color": "#4B5563", "hatch": "//"},
        "offset": {"color": "#2563EB", "hatch": "xx"},
    }

    y = np.arange(len(df))

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
        sharey=True,
    )

    for ax, metric in zip(axes, ["Weighted F1", "Macro F1"]):
        values = 100 * df[metric].to_numpy()

        for position, (_, row) in enumerate(df.iterrows()):
            style = styles[row["Category"]]

            ax.barh(
                position,
                values[position],
                height=0.65,
                color=style["color"],
                hatch=style["hatch"],
                edgecolor="black",
                linewidth=0.7,
            )

            # Near 100%, place labels inside bars so they remain visible.
            if values[position] >= 90:
                label_x = values[position] - 1
                alignment = "right"
                color = "white"
                box = {
                    "facecolor": "#222222",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 2,
                }
            else:
                label_x = values[position] + 1
                alignment = "left"
                color = "black"
                box = None

            ax.text(
                label_x,
                position,
                f"{values[position]:.2f}",
                va="center",
                ha=alignment,
                color=color,
                fontsize=11,
                bbox=box,
            )

        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("F1 score (%)")
        ax.set_title(metric)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y, df["Method"])
    axes[0].invert_yaxis()

    count = int(df["Examples"].iloc[0])
    fig.suptitle(
        f"Six-domain insurance classification — {count:,} test utterances",
        fontsize=16,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    for extension in ["png", "pdf"]:
        path = args.output_dir / f"domain_ablation.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close(fig)

    display = df.drop(columns="Category").copy()

    for column in display.columns:
        if column not in ["Method", "Examples"]:
            display[column] = display[column].map(
                lambda value: f"{100 * value:.2f}%"
            )

    print("\nResults:")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Resolve paths independently of the directory used to run this script.
INTENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = INTENT_ROOT.parent
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Label, metrics path, experiment category
EXPERIMENTS = [
    (
        "Uniform random",
        "results/acid_simple_baselines/random_evaluation/metrics.json",
        "baseline",
    ),
    (
        "Majority class",
        "results/acid_simple_baselines/majority_evaluation/metrics.json",
        "baseline",
    ),
    (
        "Qwen3-4B zero-shot DA",
        "results/acid_da_seed42_concise_v1/evaluation/metrics.json",
        "baseline",
    ),
    (
        "DeBERTa: CE + argmax",
        "results/acid_ce_seed42/evaluation/metrics.json",
        "baseline",
    ),
    (
        "DeBERTa: focal-CB + argmax",
        "results/acid_focal_cb_seed42/argmax_evaluation/metrics.json",
        "ablation",
    ),
    (
        "DeBERTa: focal-CB + offsets",
        "results/acid_focal_cb_seed42/offset_evaluation/metrics.json",
        "proposed",
    ),
    (
        "DeBERTa: original proposed run",
        "results/acid_novel/evaluation/metrics.json",
        "original",
    ),
]

rows = []

for label, relative_path, category in EXPERIMENTS:
    path = INTENT_ROOT / relative_path

    if not path.exists():
        print(f"Skipping unavailable result: {label}")
        continue

    with path.open(encoding="utf-8") as f:
        metrics = json.load(f)

    rows.append({
        "Method": label,
        "Category": category,
        "Examples": metrics["n_examples"],
        "Accuracy": metrics["accuracy"],
        "Weighted precision": metrics["precision_w"],
        "Weighted recall": metrics["recall_w"],
        "Weighted F1": metrics["f1_w"],
        "Macro F1": metrics["f1_macro"],
        "Invalid prediction rate": metrics["invalid_prediction_rate"],
    })

if not rows:
    raise RuntimeError("No metrics files found.")

df = pd.DataFrame(rows)

if df["Examples"].nunique() != 1:
    raise ValueError("Methods were evaluated on different example counts.")

# Prefer the matched proposed run when available. Otherwise show the
# original run, explicitly labeled as a separate preliminary experiment.
if "proposed" in df["Category"].values:
    df = df[df["Category"] != "original"].reset_index(drop=True)

df.to_csv(OUTPUT_DIR / "intent_results.csv", index=False)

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
    "ablation": {"color": "#4B5563", "hatch": "//"},
    "proposed": {"color": "#2563EB", "hatch": "xx"},
    "original": {"color": "#2563EB", "hatch": "xx"},
}

y = np.arange(len(df))
height = max(4.5, 0.65 * len(df) + 1.5)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, height),
    sharey=True,
)

for ax, column in zip(axes, ["Weighted F1", "Macro F1"]):
    values = 100 * df[column].to_numpy()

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

        ax.text(
            values[position] + 1,
            position,
            f"{values[position]:.2f}",
            va="center",
            fontsize=11,
        )

    ax.set_xlim(0, 100)
    ax.set_xlabel("F1 score (%)")
    ax.set_title(column)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_yticks(y, df["Method"])
axes[0].invert_yaxis()

n_examples = int(df["Examples"].iloc[0])
fig.suptitle(
    f"ACID intent classification — {n_examples:,} test utterances",
    fontsize=16,
)

fig.tight_layout(rect=(0, 0, 1, 0.94))

for extension in ["png", "pdf"]:
    path = OUTPUT_DIR / f"intent_baselines.{extension}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}")

plt.close(fig)

display = df.drop(columns=["Category"]).copy()

for column in display.columns:
    if column not in ["Method", "Examples"]:
        display[column] = display[column].map(
            lambda value: f"{100 * value:.2f}%"
        )

print("\nResults table:")
print(display.to_string(index=False))
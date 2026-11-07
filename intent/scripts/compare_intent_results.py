import json
from pathlib import Path

import pandas as pd


experiments = {
    "Random": (
        "results/acid_simple_baselines/random_evaluation/metrics.json"
    ),
    "Majority class": (
        "results/acid_simple_baselines/majority_evaluation/metrics.json"
    ),
    "Qwen zero-shot DA": (
        "results/acid_da_seed42_concise_v1/evaluation/metrics.json"
    ),
    "DeBERTa CE + argmax": (
        "results/acid_ce_seed42/evaluation/metrics.json"
    ),
    "DeBERTa focal-CB + argmax": (
        "results/acid_focal_cb_seed42/argmax_evaluation/metrics.json"
    ),
    "DeBERTa focal-CB + offsets": (
        "results/acid_focal_cb_seed42/offset_evaluation/metrics.json"
    ),
}

rows = []

for name, filename in experiments.items():
    path = Path(filename)

    if not path.exists():
        print(f"Not available yet: {name}")
        continue

    metrics = json.loads(path.read_text())

    rows.append({
        "Method": name,
        "Examples": metrics["n_examples"],
        "Accuracy": metrics["accuracy"],
        "Weighted precision": metrics["precision_w"],
        "Weighted recall": metrics["recall_w"],
        "Weighted F1": metrics["f1_w"],
        "Macro F1": metrics["f1_macro"],
    })

if not rows:
    raise RuntimeError("No evaluation files found.")

df = pd.DataFrame(rows)

if df["Examples"].nunique() != 1:
    raise ValueError("Experiments have different test-set sizes.")

output = Path("results/intent_comparison.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

display = df.copy()
for column in display.columns:
    if column not in ["Method", "Examples"]:
        display[column] = display[column].map(
            lambda value: f"{100 * value:.2f}%"
        )

print(display.to_string(index=False))
print(f"\nSaved: {output}")
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=549)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Choose a new, empty output directory.")

    model_dir = args.run_dir / "final_model"
    labels = json.loads((model_dir / "intent_labels.json").read_text())
    config = json.loads((args.run_dir / "config.json").read_text())

    with args.queries.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    gold = pd.DataFrame({
        "example_id": [row["query_id"] for row in rows],
        "utterance": [row.get("question", row.get("text")) for row in rows],
        "label": [row["domain"] for row in rows],
    })
    gold = gold[gold["label"].isin(labels)].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    texts = gold["utterance"].tolist()
    probs = []
    for start in range(0, len(texts), args.batch_size):
        batch = tokenizer(
            texts[start:start + args.batch_size],
            truncation=True,
            max_length=args.max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            probs.append(model(**batch).logits.softmax(-1).cpu().numpy())
    probs = np.concatenate(probs)

    (args.output_dir / "final_model").mkdir(parents=True)
    (args.output_dir / "final_model/intent_labels.json").write_text(
        json.dumps(labels, indent=2)
    )
    gold.to_csv(args.output_dir / "test_ground_truth.csv", index=False)

    def save_predictions(predicted, name):
        output = gold.copy()
        output["predicted_intent"] = predicted
        output.to_csv(args.output_dir / name, index=False)

    rng = np.random.default_rng(args.seed)
    save_predictions(rng.choice(labels, size=len(gold)), "random_predictions.csv")
    counts = config["train_label_counts"]
    save_predictions(
        np.full(len(gold), max(counts, key=counts.get)),
        "majority_predictions.csv",
    )
    save_predictions(
        np.array(labels)[probs.argmax(axis=1)], "argmax_predictions.csv"
    )

    offsets_path = model_dir / "class_offsets.npy"
    if offsets_path.exists():
        offsets = np.load(offsets_path)
        save_predictions(
            np.array(labels)[(probs - offsets[None, :]).argmax(axis=1)],
            "offset_predictions.csv",
        )

    print(f"Saved predictions: {args.output_dir} ({len(gold)} questions)")


if __name__ == "__main__":
    main()

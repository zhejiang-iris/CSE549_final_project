from pathlib import Path

import pandas as pd
from datasets import load_dataset


REPOSITORY = (
    "bitext/Bitext-insurance-llm-chatbot-training-dataset"
)

# Resolve paths relative to this script, not the terminal's directory.
INTENT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    INTENT_ROOT
    / "data"
    / "bitext_insurance"
    / "bitext-insurance-llm-chatbot-training-dataset.csv"
)


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Inspect it before replacing it."
        )

    dataset = load_dataset(REPOSITORY)
    print("Available splits:", list(dataset.keys()))

    frames = []

    for split_name, split in dataset.items():
        frame = split.to_pandas()

        required = {"instruction", "intent"}
        if not required.issubset(frame.columns):
            raise ValueError(
                f"Split {split_name!r} is missing required columns. "
                f"Found: {frame.columns.tolist()}"
            )

        print(f"{split_name}: {len(frame):,} rows")
        frames.append(frame)

    if not frames:
        raise ValueError("No dataset splits were loaded.")

    # The existing combination script expects one source CSV.
    df = pd.concat(frames, ignore_index=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved: {OUTPUT_PATH}")
    print(f"Total rows: {len(df):,}")
    print("\nIntent counts:")
    print(df["intent"].value_counts().to_string())


if __name__ == "__main__":
    main()
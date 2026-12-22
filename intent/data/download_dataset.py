from pathlib import Path

from huggingface_hub import snapshot_download


DATA_DIR = Path(__file__).resolve().parent

DATASETS = [
    ("yuweiyin/IntentGrasp", "intent_grasp"),
    ("bitext/Bitext-insurance-llm-chatbot-training-dataset", "bitext_insurance"),
]


def main() -> None:
    for repo_id, subdir in DATASETS:
        output_dir = DATA_DIR / subdir
        output_dir.mkdir(parents=True, exist_ok=True)

        downloaded_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=output_dir,
        )

        print(f"Downloaded {repo_id} to: {downloaded_path}")


if __name__ == "__main__":
    main()
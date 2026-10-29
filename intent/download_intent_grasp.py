from pathlib import Path

from huggingface_hub import snapshot_download


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "intent_grasp"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id="yuweiyin/IntentGrasp",
        repo_type="dataset",
        local_dir=OUTPUT_DIR,
    )

    print(f"Downloaded IntentGrasp to: {downloaded_path}")


if __name__ == "__main__":
    main()
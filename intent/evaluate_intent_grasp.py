from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm import tqdm
from transformers import set_seed

from src.intentgrasp_llm import LocalIntentGraspLLM
from src.intentgrasp_utils import (
    DATA_ROOT,
    PROJECT_ROOT,
    LETTERS,
    PROMPT_PREFIXES,
    aggregate_predictions,
    build_user_prompt,
    dataset_fingerprint,
    expected_random_f1,
    gold_letters,
    load_records,
    ordered_options,
    parse_boxed_answer,
    set_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen3-4B",
    )
    parser.add_argument(
        "--method",
        choices=["da", "cot", "ia"],
        default="da",
    )
    parser.add_argument(
        "--split",
        choices=["all", "gem"],
        default="all",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["acid", "clinc", "blendx"],
        help="Source tasks, or use --tasks all for the full benchmark.",
    )
    parser.add_argument(
        "--orders",
        nargs="+",
        choices=["original", "7", "42", "365"],
        default=["original", "7", "42", "365"],
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Randomly sample this many examples after task filtering.",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--thinking",
        choices=["default", "enabled", "disabled"],
        default="default",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    if "all" in args.tasks and len(args.tasks) > 1:
        parser.error("Use --tasks all alone.")

    args.orders = list(dict.fromkeys(args.orders))
    return args


def write_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []

    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Incomplete prediction log at {path}:{line_number}. "
                    "Inspect the final line before resuming."
                ) from error

    return rows


def summarize(
    rows: list[dict],
    records: list[dict],
    orders: list[str],
) -> dict:
    by_order = defaultdict(list)
    by_task = defaultdict(list)

    for row in rows:
        by_order[row["order"]].append(row)
        by_task[row["original_task"]].append(row)

    per_order = {
        order: aggregate_predictions(by_order[order])
        for order in orders
    }

    completed_scores = [
        per_order[order]["mean_instance_f1"]
        for order in orders
        if per_order[order]["examples"] == len(records)
    ]

    summary = {
        "selected_examples": len(records),
        "expected_predictions": len(records) * len(orders),
        "saved_predictions": len(rows),
        "complete": len(rows) == len(records) * len(orders),
        "per_order": per_order,
        "per_task_pooled_across_orders": {
            task: aggregate_predictions(task_rows)
            for task, task_rows in sorted(by_task.items())
        },
        "expected_random_single_option_f1": float(
            np.mean([expected_random_f1(record) for record in records])
        ),
        "completed_order_count": len(completed_scores),
    }

    if completed_scores:
        std = float(np.std(completed_scores, ddof=0))

        summary.update({
            "mean_f1_across_completed_orders": float(
                np.mean(completed_scores)
            ),
            "population_std_across_completed_orders": std,
            "two_sigma_across_completed_orders": 2 * std,
        })

    return summary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_path = DATA_ROOT / args.split / "test.jsonl"
    tasks = None if args.tasks == ["all"] else args.tasks

    records = load_records(
        data_path,
        tasks=tasks,
        limit=args.limit,
        sample_seed=args.sample_seed,
    )

    if not records:
        raise ValueError(
            "No examples matched. ACID and BlendX have no Gem examples "
            "in the supplied paper's Table 6."
        )

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config.json"
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"

    experiment = {
        "model_name": args.model_name,
        "method": args.method,
        "split": args.split,
        "tasks": args.tasks,
        "orders": args.orders,
        "limit": args.limit,
        "sample_seed": args.sample_seed,
        "seed": args.seed,
        "device_requested": args.device,
        "precision_requested": args.precision,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "thinking": args.thinking,
        "selected_examples": len(records),
        "dataset_fingerprint": dataset_fingerprint(records),
        "shuffle_policy": "sha256(order:id), independent per record",
        "parser_policy": "last_box_strict_comma_separated_uppercase",
    }

    if config_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Experiment already exists at {output_dir}. "
                "Use a new directory or --resume."
            )

        existing_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if existing_config["experiment"] != experiment:
            raise ValueError(
                "Resume configuration differs from the saved experiment."
            )
    elif args.resume:
        raise FileNotFoundError(
            "--resume requested, but config.json does not exist."
        )
    else:
        if predictions_path.exists():
            raise FileExistsError(
                "A prediction log exists without experiment configuration."
            )

        write_json(config_path, {
            "experiment": experiment,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
        })

    rows = read_predictions(predictions_path)

    completed = {
        (row["order"], row["id"])
        for row in rows
    }

    if len(completed) != len(rows):
        raise ValueError("Duplicate prediction keys found in saved log.")

    expected_keys = {
        (order, record["id"])
        for order in args.orders
        for record in records
    }

    if not completed.issubset(expected_keys):
        raise ValueError("Saved predictions do not match this experiment.")

    print(f"Dataset: {data_path}")
    print(f"Selected examples: {len(records):,}")
    print(f"Method: {args.method.upper()}")
    print(f"Option orders: {args.orders}")
    print(f"Already completed: {len(completed):,}")
    print(f"Output directory: {output_dir}")

    if completed == expected_keys:
        summary = summarize(rows, records, args.orders)
        write_json(summary_path, summary)
        print(json.dumps(summary, indent=2))
        return

    llm = LocalIntentGraspLLM(
        model_name=args.model_name,
        device=args.device,
        precision=args.precision,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        thinking=args.thinking,
    )

    write_json(output_dir / "runtime.json", llm.settings)
    print(f"Runtime: {llm.settings}")

    with predictions_path.open("a", encoding="utf-8") as log:
        for order in args.orders:
            remaining = [
                record
                for record in records
                if (order, record["id"]) not in completed
            ]

            for record in tqdm(remaining, desc=f"Order {order}"):
                options = ordered_options(record, order)
                gold = gold_letters(record, options)

                generated = llm.generate(
                    build_user_prompt(record, options),
                    assistant_prefix=PROMPT_PREFIXES[args.method],
                )

                predicted, valid, reason = parse_boxed_answer(
                    generated["generated_text"],
                    len(options),
                )

                metrics = set_metrics(predicted, gold)

                row = {
                    "id": record["id"],
                    "order": order,
                    "original_task": record["metadata"]["original_task"],
                    "options": options,
                    "gold_letters": sorted(gold),
                    "predicted_letters": sorted(predicted),
                    "gold_intents": record["answer_intent"],
                    "predicted_intents": [
                        options[LETTERS.index(letter)]
                        for letter in sorted(predicted)
                    ],
                    "valid_output": valid,
                    "parser_status": reason,
                    **metrics,
                    **generated,
                }

                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()

                rows.append(row)
                completed.add((order, record["id"]))

            write_json(
                summary_path,
                summarize(rows, records, args.orders),
            )

    summary = summarize(rows, records, args.orders)
    write_json(summary_path, summary)

    print("\nFinal summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
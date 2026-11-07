from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
)


INVALID = "__INVALID__"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--descriptions", type=Path)
    parser.add_argument("--order-seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    if args.max_input_tokens <= 0 or args.max_new_tokens <= 0:
        parser.error("Token limits must be positive.")

    return args


def fingerprint(value):
    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_descriptions(path, labels):
    if path is None:
        return {label: label for label in labels}

    descriptions = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(descriptions, dict):
        raise ValueError("Description file must contain a JSON object.")

    missing = set(labels) - set(descriptions)
    if missing:
        raise ValueError(
            f"Missing descriptions for: {sorted(missing)}"
        )

    for label in labels:
        description = descriptions[label]
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"Description for {label!r} must be a nonempty string."
            )

    return {label: descriptions[label] for label in labels}


def build_prompt(utterance, ordered_labels, descriptions):
    options = "\n".join(
        f"({number}) {descriptions[label]}"
        for number, label in enumerate(ordered_labels, start=1)
    )

    return (
        "## Task: Your task is to answer the multiple-choice question. "
        "There is exactly one correct option.\n"
        "## Requirements: Return only the number of the single best "
        r"option inside $\boxed{}$, such as $\boxed{1}$. "
        "Do not include an explanation or any other text.\n"
        "## Context:\n"
        f"{utterance}\n"
        "## Question:\n"
        "What is the intent of the user?\n"
        f"{options}"
    )


def parse_answer(text, ordered_labels):
    boxes = re.findall(
        r"\\boxed\s*\{\s*([^{}]*)\s*\}",
        text,
    )

    if not boxes:
        return INVALID

    answer = boxes[-1].strip()

    if not re.fullmatch(r"\d+", answer):
        return INVALID

    number = int(answer)

    if not 1 <= number <= len(ordered_labels):
        return INVALID

    return ordered_labels[number - 1]


def read_existing_records(path, example_count, labels):
    records = {}

    if not path.exists():
        return records

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid or incomplete JSON at "
                    f"{path}:{line_number}. "
                    "Inspect the log before resuming; do not "
                    "automatically discard saved predictions."
                ) from error

            row_id = record.get("row_id")

            if type(row_id) is not int:
                raise ValueError(
                    f"Invalid row_id at line {line_number}."
                )

            if not 0 <= row_id < example_count:
                raise ValueError(
                    f"Saved row_id {row_id} is outside this experiment."
                )

            if row_id in records:
                raise ValueError(
                    f"Duplicate saved prediction for row {row_id}."
                )

            predicted = record.get("predicted_intent")

            if predicted not in labels and predicted != INVALID:
                raise ValueError(
                    f"Invalid saved intent for row {row_id}."
                )

            records[row_id] = record

    return records


def save_final_outputs(test, records, output_dir):
    expected_ids = set(range(len(test)))

    if set(records) != expected_ids:
        raise ValueError(
            "Cannot create final CSV: some predictions are missing."
        )

    ordered_records = [
        records[row_id] for row_id in range(len(test))
    ]

    output = test.reset_index(drop=True).copy()
    output["predicted_intent"] = [
        record["predicted_intent"]
        for record in ordered_records
    ]
    output.to_csv(output_dir / "predictions.csv", index=False)

    invalid_count = sum(
        record["predicted_intent"] == INVALID
        for record in ordered_records
    )

    generation_seconds = sum(
        record["generation_seconds"]
        for record in ordered_records
    )

    summary = {
        "complete": True,
        "n_examples": len(test),
        "invalid_predictions": invalid_count,
        "invalid_prediction_rate": invalid_count / len(test),
        "total_generation_seconds": generation_seconds,
        "mean_generation_seconds": generation_seconds / len(test),
        "reached_generation_limit_count": sum(
            record["reached_generation_limit"]
            for record in ordered_records
        ),
    }

    write_json(output_dir / "run_summary.json", summary)

    print("\nFinished.", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(
        f"Predictions: {output_dir / 'predictions.csv'}",
        flush=True,
    )


def main():
    args = parse_args()
    set_seed(42)

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")

    if "INTENT_NAME" not in train:
        raise ValueError("Training CSV is missing INTENT_NAME.")

    if "UTTERANCES" not in test:
        raise ValueError("Test CSV is missing UTTERANCES.")

    if train["INTENT_NAME"].isna().any():
        raise ValueError("Training labels contain missing values.")

    if test["UTTERANCES"].isna().any():
        raise ValueError("Test utterances contain missing values.")

    labels = sorted(
        train["INTENT_NAME"].astype(str).unique().tolist()
    )
    descriptions = load_descriptions(args.descriptions, labels)

    if args.limit is not None:
        test = test.iloc[:args.limit].copy()

    test = test.reset_index(drop=True)

    if test.empty:
        raise ValueError("No test examples selected.")

    utterances = test["UTTERANCES"].astype(str).tolist()

    config = {
        "script_version": "acid-da-nothink-resume-v1",
        "baseline": "IntentGrasp DA adapted to full-label ACID",
        "model_name": args.model_name,
        "order_seed": args.order_seed,
        "generation_seed": 42,
        "do_sample": False,
        "enable_thinking": False,
        "answer_format": "boxed_number_only",
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "limit": args.limit,
        "n_labels": len(labels),
        "n_examples": len(test),
        "uses_contextualized_descriptions": (
            args.descriptions is not None
        ),
        "input_fingerprint": fingerprint({
            "utterances": utterances,
            "labels": labels,
            "descriptions": descriptions,
        }),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config_path = args.output_dir / "config.json"
    log_path = args.output_dir / "generations.jsonl"

    if args.resume:
        if not config_path.exists():
            raise FileNotFoundError(
                "--resume requires an existing config.json. "
                "Run once without --resume to start the experiment."
            )

        saved_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if saved_config != config:
            raise ValueError(
                "Resume settings, inputs, or package versions differ "
                "from the saved experiment. Use matching settings "
                "or a new output directory."
            )
    else:
        if (
            config_path.exists()
            or log_path.exists()
            or (args.output_dir / "predictions.csv").exists()
        ):
            raise FileExistsError(
                "Experiment output already exists. Use --resume "
                "or choose a new output directory."
            )

        write_json(config_path, config)

    records = read_existing_records(
        log_path,
        example_count=len(test),
        labels=set(labels),
    )

    print(f"Examples: {len(test)}", flush=True)
    print(f"Already saved: {len(records)}", flush=True)
    print("Thinking enabled: False", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)

    if len(records) == len(test):
        save_final_outputs(test, records, args.output_dir)
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this baseline inside "
            "your Great Lakes GPU allocation."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Model precision: {dtype}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=dtype,
        device_map="auto",
    )
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Shuffle every row, including skipped rows, so resumed runs
    # reproduce the original option orders.
    rng = random.Random(args.order_seed)

    with log_path.open("a", encoding="utf-8") as log:
        for row_id, utterance in enumerate(utterances):
            ordered_labels = labels.copy()
            rng.shuffle(ordered_labels)

            if row_id in records:
                continue

            prompt = build_prompt(
                utterance,
                ordered_labels,
                descriptions,
            )

            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            inputs = tokenizer(
                rendered,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=False,
            )

            input_length = inputs["input_ids"].shape[1]

            if input_length > args.max_input_tokens:
                raise ValueError(
                    f"Row {row_id}: {input_length} input tokens "
                    f"exceed {args.max_input_tokens}. "
                    "Do not silently truncate candidate intents."
                )

            model_limit = getattr(
                model.config,
                "max_position_embeddings",
                None,
            )

            if (
                model_limit is not None
                and input_length + args.max_new_tokens > model_limit
            ):
                raise ValueError(
                    f"Row {row_id}: input plus generation budget "
                    f"exceeds model context capacity {model_limit}."
                )

            device = model.get_input_embeddings().weight.device
            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            new_ids = generated[0, input_length:]
            completion = tokenizer.decode(
                new_ids,
                skip_special_tokens=True,
            )

            predicted = parse_answer(
                completion,
                ordered_labels,
            )

            record = {
                "row_id": row_id,
                "ordered_labels": ordered_labels,
                "completion": completion,
                "predicted_intent": predicted,
                "input_tokens": int(input_length),
                "output_tokens": int(len(new_ids)),
                "generation_seconds": elapsed,
                "reached_generation_limit": (
                    len(new_ids) >= args.max_new_tokens
                ),
            }

            # Save each completed prediction before moving on.
            log.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            log.flush()

            records[row_id] = record

            print(
                f"Completed {len(records)}/{len(test)} "
                f"| row={row_id} "
                f"| seconds={elapsed:.2f} "
                f"| output_tokens={len(new_ids)} "
                f"| prediction={predicted}",
                flush=True,
            )

    save_final_outputs(test, records, args.output_dir)


if __name__ == "__main__":
    main()
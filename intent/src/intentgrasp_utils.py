# src/intentgrasp_utils.py

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "intent_grasp"

LETTERS = "ABCDEFGHIJ"

PROMPT_PREFIXES = {
    "da": "",
    "cot": "Let’s think step by step.",
    "ia": "Let’s analyze the intent of the question and then answer.",
}

TASK_HEADER = (
    "## Task: Your task is to answer the multiple-choice question. "
    "There could be one or more correct options.\n"
    '## Requirements: You should put your final answer into "$\\boxed{}$", '
    "such as $\\boxed{A}$. If there are multiple answers, use commas "
    "to separate them, such as $\\boxed{B, C}$.\n"
)


def resolve_gold_indexes(record: dict[str, Any]) -> set[int]:
    """
    Resolve zero-based correct option positions.

    Policy:
      1. Preserve stored indices when they are in range and their option
         statements agree with answer_intent.
      2. Otherwise recover positions using answer_intent, but only when
         each gold statement appears exactly once among the options.
      3. Raise an error if recovery is missing or ambiguous.

    The original record is never modified.
    """
    options = record["options"]
    answers = record["answer_intent"]
    stored = record["answer_index"]

    gold_statements = set(answers)

    stored_is_valid = (
        isinstance(stored, list)
        and bool(stored)
        and all(
            type(index) is int
            and 0 <= index < len(options)
            for index in stored
        )
    )

    if stored_is_valid:
        stored_indexes = set(stored)
        indexed_statements = {
            options[index]
            for index in stored_indexes
        }

        if indexed_statements == gold_statements:
            return stored_indexes

    recovered_indexes: set[int] = set()

    for statement in sorted(gold_statements):
        matching_indexes = [
            index
            for index, option in enumerate(options)
            if option == statement
        ]

        if len(matching_indexes) != 1:
            raise ValueError(
                f"Cannot safely recover gold indices for "
                f"{record['id']}: gold statement {statement!r} "
                f"has {len(matching_indexes)} matches among options; "
                f"stored answer_index={stored!r}"
            )

        recovered_indexes.add(matching_indexes[0])

    return recovered_indexes


def validate_record(record: dict[str, Any]) -> None:
    """Validate a normalized IntentGrasp benchmark record."""
    required_fields = {
        "id",
        "metadata",
        "context",
        "question",
        "options",
        "answer_intent",
        "answer_index",
    }

    missing = required_fields - record.keys()

    if missing:
        raise ValueError(
            f"Missing fields: {sorted(missing)}"
        )

    if not isinstance(record["id"], str) or not record["id"]:
        raise ValueError("Record ID must be a nonempty string.")

    if not isinstance(record["metadata"], dict):
        raise ValueError(
            f"Invalid metadata for {record['id']}"
        )

    task = record["metadata"].get("original_task")

    if not isinstance(task, str) or not task:
        raise ValueError(
            f"Invalid original_task for {record['id']}"
        )

    for field in ["context", "question"]:
        if (
            not isinstance(record[field], str)
            or not record[field].strip()
        ):
            raise ValueError(
                f"Invalid {field} for {record['id']}"
            )

    options = record["options"]
    answers = record["answer_intent"]

    if (
        not isinstance(options, list)
        or not 1 <= len(options) <= len(LETTERS)
        or not all(
            isinstance(option, str)
            and bool(option.strip())
            for option in options
        )
    ):
        raise ValueError(
            f"Invalid options for {record['id']}"
        )

    # Duplicate option descriptions are allowed in the distributed data.
    if (
        not isinstance(answers, list)
        or not answers
        or not all(
            isinstance(answer, str)
            and bool(answer.strip())
            for answer in answers
        )
    ):
        raise ValueError(
            f"Invalid gold statements for {record['id']}"
        )

    resolve_gold_indexes(record)


def load_records(
    path: Path,
    tasks: list[str] | None = None,
    limit: int | None = None,
    sample_seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Load and validate records, optionally filtering by source task.

    Sampling occurs after filtering and is identical across option orders.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark file not found: {path}"
        )

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive.")

    selected_tasks = set(tasks) if tasks else None
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"{path}:{line_number}"
                )

            metadata = record.get("metadata", {})
            task = (
                metadata.get("original_task")
                if isinstance(metadata, dict)
                else None
            )

            if (
                selected_tasks is not None
                and task not in selected_tasks
            ):
                continue

            validate_record(record)

            if record["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate ID {record['id']} "
                    f"in {path}:{line_number}"
                )

            seen_ids.add(record["id"])
            records.append(record)

    if limit is not None and limit < len(records):
        records = random.Random(sample_seed).sample(
            records,
            limit,
        )

    return records


def option_permutation(
    record: dict[str, Any],
    order: str,
) -> list[int]:
    """
    Return original option positions in their displayed order.

    Example:
        [2, 0, 1] means:
        displayed A = original option 2
        displayed B = original option 0
        displayed C = original option 1

    This preserves distinct positions even when descriptions repeat.
    """
    if order not in {"original", "7", "42", "365"}:
        raise ValueError(
            f"Unsupported option order: {order!r}"
        )

    positions = list(range(len(record["options"])))

    if order != "original":
        key = f"{order}:{record['id']}".encode("utf-8")
        seed = int.from_bytes(
            hashlib.sha256(key).digest()[:8],
            "big",
        )

        random.Random(seed).shuffle(positions)

    return positions


def ordered_options(
    record: dict[str, Any],
    order: str,
) -> list[str]:
    return [
        record["options"][original_index]
        for original_index in option_permutation(record, order)
    ]


def gold_letters(
    record: dict[str, Any],
    order: str,
) -> set[str]:
    """Map resolved gold positions to letters after option shuffling."""
    original_gold_indexes = resolve_gold_indexes(record)

    return {
        LETTERS[new_index]
        for new_index, original_index in enumerate(
            option_permutation(record, order)
        )
        if original_index in original_gold_indexes
    }


def build_user_prompt(
    record: dict[str, Any],
    options: list[str],
) -> str:
    option_text = "\n".join(
        f"({LETTERS[index]}) {option}"
        for index, option in enumerate(options)
    )

    return (
        TASK_HEADER
        + "## Context:\n"
        + record["context"]
        + "\n## Question:\n"
        + record["question"]
        + "\n"
        + option_text
    )


def parse_boxed_answer(
    generated_text: str,
    option_count: int,
) -> tuple[set[str], bool, str]:
    """
    Parser policy:
      - Use the final \\boxed{...} expression.
      - Accept comma-separated uppercase letters only.
      - Collapse duplicate letters.
      - Reject letters outside the available options.
      - Empty, missing, or malformed output receives no predictions.
    """
    boxes = re.findall(
        r"\\boxed\s*\{([^{}]*)\}",
        generated_text,
    )

    if not boxes:
        return set(), False, "missing_box"

    content = boxes[-1].strip()

    if not re.fullmatch(
        r"[A-J](?:\s*,\s*[A-J])*",
        content,
    ):
        return set(), False, "malformed_box"

    predicted = {
        token.strip()
        for token in content.split(",")
    }

    valid_letters = set(LETTERS[:option_count])

    if not predicted.issubset(valid_letters):
        return set(), False, "out_of_range_letter"

    return predicted, True, "valid"


def set_metrics(
    predicted: set[str],
    gold: set[str],
) -> dict[str, float]:
    overlap = len(predicted & gold)

    precision = (
        overlap / len(predicted)
        if predicted
        else 0.0
    )

    recall = (
        overlap / len(gold)
        if gold
        else 0.0
    )

    denominator = len(predicted) + len(gold)

    f1 = (
        2 * overlap / denominator
        if denominator
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": float(predicted == gold),
    }


def expected_random_f1(record: dict[str, Any]) -> float:
    """
    Expected instance F1 when uniformly selecting exactly one option.
    """
    option_count = len(record["options"])
    correct_count = len(resolve_gold_indexes(record))

    return (
        correct_count / option_count
    ) * (
        2 / (1 + correct_count)
    )


def aggregate_predictions(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not rows:
        return {"examples": 0}

    count = len(rows)

    return {
        "examples": count,
        "mean_instance_precision": sum(
            row["precision"] for row in rows
        ) / count,
        "mean_instance_recall": sum(
            row["recall"] for row in rows
        ) / count,
        "mean_instance_f1": sum(
            row["f1"] for row in rows
        ) / count,
        "exact_set_accuracy": sum(
            row["exact_match"] for row in rows
        ) / count,
        "invalid_output_rate": sum(
            not row["valid_output"] for row in rows
        ) / count,
        "mean_generation_seconds": sum(
            row["generation_seconds"] for row in rows
        ) / count,
    }


def dataset_fingerprint(
    records: list[dict[str, Any]],
) -> str:
    serialized = json.dumps(
        records,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()
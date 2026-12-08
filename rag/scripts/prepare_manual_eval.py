from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize(text):
    return " ".join(text.casefold().split())


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("rag/data/processed"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-queries", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_queries <= 0:
        parser.error("--n-queries must be positive.")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Evaluation directory is not empty. "
            "Do not overwrite a fixed evaluation set."
        )

    corpus = load_jsonl(args.data_dir / "corpus.jsonl")
    test = load_jsonl(args.data_dir / "test_queries.jsonl")

    documents = {
        str(record["doc_id"]): record["text"]
        for record in corpus
    }

    if len(documents) != len(corpus):
        raise ValueError("Duplicate corpus document IDs.")

    # Keep final evaluation questions separate from development
    # and training question texts.
    excluded_texts = set()

    for split in ["train", "dev"]:
        for query in load_jsonl(
            args.data_dir / f"{split}_queries.jsonl"
        ):
            excluded_texts.add(normalize(query["text"]))

    eligible = []
    seen_texts = set()
    seen_ids = set()
    excluded_overlap = 0
    excluded_duplicate = 0

    for query in test:
        query_id = query["query_id"]

        if query_id in seen_ids:
            raise ValueError(f"Duplicate test query ID: {query_id}")
        seen_ids.add(query_id)

        text_key = normalize(query["text"])

        if text_key in excluded_texts:
            excluded_overlap += 1
            continue

        if text_key in seen_texts:
            excluded_duplicate += 1
            continue

        gold_ids = list(dict.fromkeys(
            map(str, query["relevant_doc_ids"])
        ))

        if not gold_ids or set(gold_ids) - set(documents):
            raise ValueError(
                f"Missing reference answers for {query_id}"
            )

        seen_texts.add(text_key)
        eligible.append(query)

    if args.n_queries > len(eligible):
        raise ValueError(
            f"Requested {args.n_queries} questions, but only "
            f"{len(eligible)} are eligible."
        )

    groups = defaultdict(list)
    for query in eligible:
        groups[query.get("domain", "unknown")].append(query)

    domains = sorted(groups)
    counts = np.array([len(groups[d]) for d in domains])
    targets = args.n_queries * counts / counts.sum()
    quotas = np.floor(targets).astype(int)

    # Largest-remainder allocation gives exactly n_queries.
    remaining = args.n_queries - int(quotas.sum())
    remainder_order = sorted(
        range(len(domains)),
        key=lambda i: (-(targets[i] - quotas[i]), domains[i]),
    )

    for i in remainder_order[:remaining]:
        quotas[i] += 1

    rng = np.random.default_rng(args.seed)
    selected = []

    for domain, quota in zip(domains, quotas):
        if quota == 0:
            continue

        indices = rng.choice(
            len(groups[domain]),
            size=int(quota),
            replace=False,
        )
        selected.extend(
            groups[domain][i] for i in indices
        )

    # Randomize presentation order deterministically.
    order = rng.permutation(len(selected))
    selected = [selected[i] for i in order]

    references = []
    model_inputs = []
    rating_rows = []

    systems = [
        "llm_only",
        "bm25_rag",
        "intent_rag",
    ]

    for position, query in enumerate(selected):
        gold_ids = list(dict.fromkeys(
            map(str, query["relevant_doc_ids"])
        ))

        references.append({
            "query_id": query["query_id"],
            "question": query["text"],
            "domain": query.get("domain", ""),
            "reference_answers": [
                {
                    "doc_id": doc_id,
                    "text": documents[doc_id],
                }
                for doc_id in gold_ids
            ],
        })

        # Do not provide gold IDs or domain annotations as model inputs.
        model_inputs.append({
            "query_id": query["query_id"],
            "question": query["text"],
        })

        for system in systems:
            rating_rows.append({
                "query_id": query["query_id"],
                "system": system,
                "primary_reviewer": (
                    f"reviewer_{position % 3 + 1}"
                ),
                "generated_answer": "",
                "correctness": "",
                "notes": "",
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Includes existing gold IDs for retrieval scoring.
    write_jsonl(
        args.output_dir / "evaluation_queries.jsonl",
        selected,
    )

    # Safe input file for generating system outputs.
    write_jsonl(
        args.output_dir / "model_inputs.jsonl",
        model_inputs,
    )

    # Evaluation material only; do not feed to the answer generator.
    write_jsonl(
        args.output_dir / "reference_answers.jsonl",
        references,
    )

    pd.DataFrame(rating_rows).to_csv(
        args.output_dir / "rating_template.csv",
        index=False,
    )

    manifest = {
        "source_split": "test",
        "n_queries": len(selected),
        "seed": args.seed,
        "sampling": "proportional domain allocation",
        "excluded_train_dev_exact_text_overlap": excluded_overlap,
        "excluded_duplicate_test_question_text": excluded_duplicate,
        "eligible_queries": len(eligible),
        "selected_domain_counts": dict(Counter(
            q.get("domain", "") for q in selected
        )),
        "query_ids": [q["query_id"] for q in selected],
        "corpus_sha256": sha256_file(
            args.data_dir / "corpus.jsonl"
        ),
        "test_queries_sha256": sha256_file(
            args.data_dir / "test_queries.jsonl"
        ),
        "systems": systems,
    }

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
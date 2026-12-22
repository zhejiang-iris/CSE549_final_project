from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DOMAINS = [
    "auto-insurance",
    "life-insurance",
    "health-insurance",
    "other-insurance",
    "home-insurance",
    "retirement-plans",
]


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error

    return records


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def normalize(text):
    return " ".join(text.casefold().split())


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def proportional_sample(queries, n_queries, seed, requested_domains):
    """
    Allocate approximately proportionally across eligible questions.

    Largest-remainder rounding makes the allocation sum to n_queries.
    Small domains can receive zero slots.
    """
    if n_queries > len(queries):
        raise ValueError(
            f"Requested {n_queries} questions, but only "
            f"{len(queries)} are eligible."
        )

    if not queries:
        raise ValueError("No eligible questions.")

    groups = defaultdict(list)

    for query in queries:
        groups[query["domain"]].append(query)

    domains = sorted(groups)
    counts = np.array(
        [len(groups[domain]) for domain in domains],
        dtype=int,
    )

    targets = n_queries * counts / counts.sum()
    quotas = np.floor(targets).astype(int)

    remaining = n_queries - int(quotas.sum())

    remainder_order = sorted(
        range(len(domains)),
        key=lambda i: (
            -(targets[i] - quotas[i]),
            domains[i],
        ),
    )

    for index in remainder_order[:remaining]:
        quotas[index] += 1

    rng = np.random.default_rng(seed)
    selected = []
    quota_by_domain = {}
    target_by_domain = {}

    for domain, target, quota in zip(domains, targets, quotas):
        quota_by_domain[domain] = int(quota)
        target_by_domain[domain] = float(target)

        if quota == 0:
            continue

        indices = rng.choice(
            len(groups[domain]),
            size=int(quota),
            replace=False,
        )

        selected.extend(
            groups[domain][index] for index in indices
        )

    presentation_order = rng.permutation(len(selected))
    selected = [selected[index] for index in presentation_order]

    allocation = []

    for domain in sorted(requested_domains):
        count = len(groups[domain])

        allocation.append({
            "domain": domain,
            "eligible_test_questions": count,
            "eligible_percentage": 100 * count / len(queries),
            "proportional_target": target_by_domain.get(domain, 0.0),
            "selected_questions": quota_by_domain.get(domain, 0),
            "selected_percentage": (
                100 * quota_by_domain.get(domain, 0) / n_queries
            ),
        })

    return selected, allocation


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
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
    )

    # Use system labels matching your actual experiments.
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["llm_only", "dense_rag", "intent_rag"],
    )

    args = parser.parse_args()

    if args.n_queries <= 0:
        parser.error("--n-queries must be positive.")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty. "
            "Choose a new evaluation-set directory."
        )

    corpus_path = args.data_dir / "corpus.jsonl"
    test_path = args.data_dir / "test_queries.jsonl"

    corpus = load_jsonl(corpus_path)
    test = load_jsonl(test_path)

    if not corpus or not test:
        raise ValueError("Empty corpus or test set.")

    documents = {
        str(record["doc_id"]): record["text"]
        for record in corpus
    }

    if len(documents) != len(corpus):
        raise ValueError("Duplicate corpus document IDs.")

    document_ids = set(documents)
    selected_domains = sorted(set(args.domains))
    available_domains = {query["domain"] for query in test}

    unknown = set(selected_domains) - available_domains

    if unknown:
        raise ValueError(
            f"Unknown test domains: {sorted(unknown)}"
        )

    original_test_count = len(test)

    filtered_test = [
        query
        for query in test
        if query["domain"] in selected_domains
    ]

    # Exclude overlaps with ALL training/development questions,
    # not only questions in the selected domains.
    excluded_texts = set()

    for split in ["train", "dev"]:
        for query in load_jsonl(
            args.data_dir / f"{split}_queries.jsonl"
        ):
            excluded_texts.add(normalize(query["text"]))

    eligible = []
    seen_ids = set()
    seen_texts = set()

    excluded_overlap = 0
    excluded_duplicate = 0

    for query in filtered_test:
        query_id = query["query_id"]

        if query_id in seen_ids:
            raise ValueError(f"Duplicate query ID: {query_id}")

        seen_ids.add(query_id)
        normalized_text = normalize(query["text"])

        if normalized_text in excluded_texts:
            excluded_overlap += 1
            continue

        if normalized_text in seen_texts:
            excluded_duplicate += 1
            continue

        gold_ids = list(dict.fromkeys(
            map(str, query["relevant_doc_ids"])
        ))

        if not gold_ids:
            raise ValueError(f"No reference answers: {query_id}")

        missing = set(gold_ids) - document_ids

        if missing:
            raise ValueError(
                f"{query_id}: unknown reference IDs {sorted(missing)}"
            )

        seen_texts.add(normalized_text)
        eligible.append({
            **query,
            "relevant_doc_ids": gold_ids,
        })

    selected, allocation = proportional_sample(
        eligible,
        args.n_queries,
        args.seed,
        selected_domains,
    )

    references = []
    model_inputs = []
    rating_rows = []

    systems = list(dict.fromkeys(args.systems))

    for position, query in enumerate(selected):
        references.append({
            "query_id": query["query_id"],
            "question": query["text"],
            "domain": query["domain"],
            "reference_answers": [
                {
                    "doc_id": doc_id,
                    "text": documents[doc_id],
                }
                for doc_id in query["relevant_doc_ids"]
            ],
        })

        # This is the file to supply to answer-generation systems.
        # No gold IDs or annotated domains are exposed.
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
                "needs_adjudication": "",
                "notes": "",
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        args.output_dir / "evaluation_queries.jsonl",
        selected,
    )
    write_jsonl(
        args.output_dir / "model_inputs.jsonl",
        model_inputs,
    )
    write_jsonl(
        args.output_dir / "reference_answers.jsonl",
        references,
    )

    pd.DataFrame(rating_rows).to_csv(
        args.output_dir / "rating_template.csv",
        index=False,
    )

    pd.DataFrame(allocation).to_csv(
        args.output_dir / "domain_allocation.csv",
        index=False,
    )

    manifest = {
        "source_split": "test",
        "selected_domains": selected_domains,
        "original_test_queries": original_test_count,
        "domain_filtered_test_queries": len(filtered_test),
        "eligible_queries": len(eligible),
        "n_queries": len(selected),
        "seed": args.seed,
        "sampling": (
            "proportional across eligible selected-domain test "
            "questions; largest-remainder rounding; "
            "without replacement within domains"
        ),
        "guaranteed_domain_coverage": False,
        "excluded_train_dev_exact_text_overlap": excluded_overlap,
        "excluded_duplicate_test_question_text": excluded_duplicate,
        "selected_domain_counts": dict(sorted(Counter(
            query["domain"] for query in selected
        ).items())),
        "domain_allocation": allocation,
        "query_ids": [query["query_id"] for query in selected],
        "corpus_scope": "complete answer corpus",
        "n_corpus_documents": len(corpus),
        "corpus_sha256": sha256_file(corpus_path),
        "test_queries_sha256": sha256_file(test_path),
        "train_queries_sha256": sha256_file(
            args.data_dir / "train_queries.jsonl"
        ),
        "dev_queries_sha256": sha256_file(
            args.data_dir / "dev_queries.jsonl"
        ),
        "systems": systems,
    }

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(pd.DataFrame(allocation).to_string(index=False))
    print(f"\nSelected questions: {len(selected)}")
    print(f"Saved evaluation set: {args.output_dir}")


if __name__ == "__main__":
    main()
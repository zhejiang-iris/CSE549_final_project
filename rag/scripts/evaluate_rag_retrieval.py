from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as file:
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
                    f"Expected a JSON object at {path}:{line_number}"
                )

            records.append(record)

    return records


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def normalize_text(text):
    return " ".join(str(text).split())


def calculate_metrics(ranked_ids, relevant_ids, k):
    ranked = ranked_ids[:k]
    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("Query has no known relevant answers.")

    if len(ranked) != len(set(ranked)):
        raise ValueError("Duplicate document IDs in ranking.")

    hits = 0
    precision_sum = 0.0
    reciprocal_rank = 0.0
    dcg = 0.0

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
            dcg += 1.0 / np.log2(rank + 1)

            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return {
        f"recall@{k}": hits / len(relevant),
        f"mrr@{k}": reciprocal_rank,
        # Per-query AP@k; averaging produces MAP@k.
        f"map@{k}": precision_sum / len(relevant),
        f"hit_rate@{k}": float(hits > 0),
        f"ndcg@{k}": dcg / ideal_dcg,
        "relevant_retrieved": hits,
    }


def save_plot(summary, k, path):
    metric_names = [
        f"recall@{k}",
        f"mrr@{k}",
        f"map@{k}",
        f"ndcg@{k}",
    ]

    display_names = [
        f"Recall@{k}",
        f"MRR@{k}",
        f"MAP@{k}",
        f"Binary nDCG@{k}",
    ]

    values = [summary[metric] for metric in metric_names]

    plt.rcParams.update({
        "font.size": 12,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(8, 4.5))

    bars = ax.bar(
        display_names,
        values,
        color="#6B7280",
        edgecolor="black",
    )

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.4f}",
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=11,
        )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean score across queries")
    ax.set_title(
        f"{summary['system']} — {summary['n_queries']} queries\n"
        f"Ranking field: {summary['ranking_field']}"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    for extension in ["png", "pdf"]:
        fig.savefig(
            path.with_suffix(f".{extension}"),
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)

    parser.add_argument(
        "--ranking-field",
        choices=["retrieved_doc_ids", "context_doc_ids"],
        default="retrieved_doc_ids",
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be positive.")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty. "
            "Choose a new directory to preserve existing results."
        )

    queries = load_jsonl(args.queries)
    answers = load_jsonl(args.answers)
    corpus = load_jsonl(args.corpus)

    if not queries or not answers or not corpus:
        raise ValueError("Queries, answers, and corpus must be nonempty.")

    corpus_ids = {str(document["doc_id"]) for document in corpus}

    if len(corpus_ids) != len(corpus):
        raise ValueError("Duplicate corpus document IDs.")

    queries_by_id = {
        query["query_id"]: query
        for query in queries
    }
    answers_by_id = {
        answer["query_id"]: answer
        for answer in answers
    }

    if len(queries_by_id) != len(queries):
        raise ValueError("Duplicate query IDs.")

    if len(answers_by_id) != len(answers):
        raise ValueError("Duplicate answer records.")

    expected_ids = set(queries_by_id)
    received_ids = set(answers_by_id)

    if expected_ids != received_ids:
        raise ValueError(
            "Saved answers do not match the evaluation set: "
            f"{len(expected_ids - received_ids)} missing queries; "
            f"{len(received_ids - expected_ids)} unexpected queries."
        )

    systems = {answer.get("system") for answer in answers}

    if len(systems) != 1 or None in systems:
        raise ValueError(
            "Answer file must contain one consistently named system."
        )

    system = next(iter(systems))

    if system == "llm_only":
        raise ValueError(
            "Retrieval metrics are not applicable to LLM-only. "
            "Use manual correctness ratings for those answers."
        )

    timing_fields = [
        "intent_seconds",
        "retrieval_seconds",
        "reranking_seconds",
        "generation_seconds",
        "response_seconds",
        "context_tokens",
        "input_tokens",
        "output_tokens",
    ]

    rows = []

    for query in queries:
        query_id = query["query_id"]
        answer = answers_by_id[query_id]

        question = query.get("text", query.get("question"))

        if not isinstance(question, str):
            raise ValueError(f"{query_id}: invalid question text.")

        if "question" in answer:
            if normalize_text(answer["question"]) != normalize_text(question):
                raise ValueError(
                    f"{query_id}: saved question differs from query file."
                )

        relevant_raw = query.get("relevant_doc_ids")

        if not isinstance(relevant_raw, list) or not relevant_raw:
            raise ValueError(
                f"{query_id}: missing known relevant-answer IDs."
            )

        relevant = set(map(str, relevant_raw))
        ranked_raw = answer.get(args.ranking_field)

        if not isinstance(ranked_raw, list):
            raise ValueError(
                f"{query_id}: invalid or missing "
                f"{args.ranking_field}."
            )

        ranked = list(map(str, ranked_raw))

        if len(ranked) != len(set(ranked)):
            raise ValueError(
                f"{query_id}: duplicate answer IDs. "
                "Map chunks to answer IDs and deduplicate before scoring."
            )

        unknown = (relevant | set(ranked)) - corpus_ids

        if unknown:
            raise ValueError(
                f"{query_id}: unknown document IDs: {sorted(unknown)}"
            )

        metrics = calculate_metrics(ranked, relevant, args.k)

        row = {
            "query_id": query_id,
            "system": system,
            "domain": query.get("domain", "unknown"),
            "n_relevant": len(relevant),
            "n_ranked_at_k": len(ranked[:args.k]),
            **metrics,
        }

        for field in timing_fields:
            if field in answer:
                value = answer[field]

                if (
                    not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"{query_id}: invalid {field}."
                    )

                row[field] = value

        if "reached_generation_limit" in answer:
            value = answer["reached_generation_limit"]
            if not isinstance(value, bool):
                raise ValueError(
                    f"{query_id}: invalid generation-limit flag."
                )
            row["reached_generation_limit"] = value

        rows.append(row)

    per_query = pd.DataFrame(rows)

    metric_columns = [
        f"recall@{args.k}",
        f"mrr@{args.k}",
        f"map@{args.k}",
        f"hit_rate@{args.k}",
        f"ndcg@{args.k}",
    ]

    summary = {
        "system": system,
        "n_queries": len(per_query),
        "n_corpus_documents": len(corpus),
        "ranking_field": args.ranking_field,
        "k": args.k,
        "map_denominator": "all known relevant answers",
        "ndcg_relevance": "binary dataset-designated relevance",
        "n_queries_with_fewer_than_k_documents": int(
            (per_query["n_ranked_at_k"] < args.k).sum()
        ),
        "mean_documents_at_k": float(
            per_query["n_ranked_at_k"].mean()
        ),
        **{
            metric: float(per_query[metric].mean())
            for metric in metric_columns
        },
    }

    # Report optional measurements only when present for every query.
    for field in timing_fields:
        if field in per_query and per_query[field].notna().all():
            summary[f"mean_{field}"] = float(
                per_query[field].mean()
            )

    if (
        "reached_generation_limit" in per_query
        and per_query["reached_generation_limit"].notna().all()
    ):
        summary["generation_limit_count"] = int(
            per_query["reached_generation_limit"].sum()
        )

    domain_summary = (
        per_query.groupby("domain")[metric_columns]
        .mean()
        .reset_index()
    )

    domain_counts = (
        per_query.groupby("domain")
        .size()
        .rename("n_queries")
        .reset_index()
    )

    domain_summary = domain_summary.merge(
        domain_counts,
        on="domain",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_query.to_csv(
        args.output_dir / "per_query_metrics.csv",
        index=False,
    )
    domain_summary.to_csv(
        args.output_dir / "per_domain_metrics.csv",
        index=False,
    )
    pd.DataFrame([summary]).to_csv(
        args.output_dir / "summary.csv",
        index=False,
    )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    config = {
        "queries": str(args.queries),
        "answers": str(args.answers),
        "corpus": str(args.corpus),
        "queries_sha256": sha256_file(args.queries),
        "answers_sha256": sha256_file(args.answers),
        "corpus_sha256": sha256_file(args.corpus),
        "ranking_field": args.ranking_field,
        "k": args.k,
        "missing_relevance_policy": (
            "unlisted answer IDs receive no benchmark relevance credit"
        ),
        "map_denominator": "all known relevant answers",
        "short_ranking_policy": (
            "missing ranks provide no additional relevance credit"
        ),
    }

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    save_plot(
        summary,
        args.k,
        args.output_dir / "retrieval_metrics",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nSaved results: {args.output_dir}")


if __name__ == "__main__":
    main()
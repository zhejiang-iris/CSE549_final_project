from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error

    return records


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def tokenize(text):
    # preprocessing
    return re.findall(
        r"\b\w+(?:'\w+)*\b",
        text.casefold(),
    )


def retrieval_metrics(ranked_ids, gold_ids, k):
    gold = set(gold_ids)
    ranked = ranked_ids[:k]

    if not gold:
        raise ValueError("Query has no relevant document IDs.")

    hit_count = 0
    precision_sum = 0.0
    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in gold:
            hit_count += 1
            precision_sum += hit_count / rank

            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

    return {
        f"recall@{k}": hit_count / len(gold),
        f"mrr@{k}": reciprocal_rank,

        # Explicit convention: divide by ALL known relevant
        # documents, including those not retrieved within k.
        f"map@{k}": precision_sum / len(gold),

        f"hit_rate@{k}": float(hit_count > 0),
    }


def stable_top_k(scores, k):
    """
    Rank by descending score; break score ties by corpus position.

    Uses partitioning to avoid fully sorting the corpus per query.
    """
    if k == len(scores):
        candidates = np.arange(len(scores))
    else:
        threshold = np.partition(scores, len(scores) - k)[
            len(scores) - k
        ]

        above = np.flatnonzero(scores > threshold)
        ties = np.flatnonzero(scores == threshold)

        candidates = np.concatenate([
            above,
            ties[:k - len(above)],
        ])

    order = np.lexsort((
        candidates,
        -scores[candidates],
    ))

    return candidates[order][:k]


def query_rng(seed, query_id):
    # Per-query seed makes random rankings stable if a query
    # subset is selected or query-file ordering changes.
    key = f"{seed}:{query_id}".encode("utf-8")
    derived_seed = int.from_bytes(
        hashlib.sha256(key).digest()[:8],
        "big",
    )
    return np.random.default_rng(derived_seed)


def save_plot(summary, k, path):
    matplotlib.use("Agg")
    

    metric_names = [
        f"recall@{k}",
        f"mrr@{k}",
        f"map@{k}",
    ]
    labels = [f"Recall@{k}", f"MRR@{k}", f"MAP@{k}"]

    x = np.arange(len(metric_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for offset, method, hatch in [
        (-width / 2, "random", "//"),
        (width / 2, "bm25", ""),
    ]:
        row = summary[summary["method"] == method].iloc[0]
        values = [row[name] for name in metric_names]

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=method.upper(),
            hatch=hatch,
            edgecolor="black",
        )

        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean score across queries")
    ax.set_ylim(0, 1.08)
    ax.set_title("InsuranceQA full-corpus retrieval baselines")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("rag/data/processed"),
    )
    parser.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="dev",
    )

    parser.add_argument(
        "--queries-file",
        type=Path,
        help="Optional fixed evaluation query JSONL file.",
    )

    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bm25-k1", type=float, default=1.5)
    parser.add_argument("--bm25-b", type=float, default=0.75)

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be positive.")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    if args.bm25_k1 <= 0:
        parser.error("--bm25-k1 must be positive.")

    if not 0 <= args.bm25_b <= 1:
        parser.error("--bm25-b must be between 0 and 1.")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty. "
            "Choose a new experiment directory."
        )

    corpus_path = args.data_dir / "corpus.jsonl"
    query_path = (
        args.queries_file
        if args.queries_file is not None
        else args.data_dir / f"{args.split}_queries.jsonl"
    )

    if args.queries_file is not None and args.limit is not None:
        parser.error(
            "Do not use --limit with a fixed evaluation query file."
        )

    corpus = load_jsonl(corpus_path)
    queries = load_jsonl(query_path)

    if not corpus or not queries:
        raise ValueError("Corpus or query set is empty.")

    doc_ids = [str(record["doc_id"]) for record in corpus]

    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicate document IDs.")

    query_ids = [record["query_id"] for record in queries]

    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs.")

    if args.k > len(corpus):
        raise ValueError("--k exceeds corpus size.")

    corpus_ids = set(doc_ids)

    for query in queries:
        gold = set(map(str, query["relevant_doc_ids"]))

        if not gold:
            raise ValueError(
                f"No relevant answers for {query['query_id']}."
            )

        missing = gold - corpus_ids

        if missing:
            raise ValueError(
                f"Unknown relevant answer IDs for "
                f"{query['query_id']}: {sorted(missing)}"
            )

    if args.limit is not None and args.limit < len(queries):
        selected = np.random.default_rng(args.seed).choice(
            len(queries),
            size=args.limit,
            replace=False,
        )

        # Preserve source order after selecting the sample.
        queries = [queries[i] for i in sorted(selected)]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": "InsuranceQA V2",
        "split": args.split,
        "retrieval_setting": "full_corpus_answer_retrieval",
        "n_documents": len(corpus),
        "n_queries": len(queries),
        "k": args.k,
        "seed": args.seed,
        "limit": args.limit,
        "bm25_k1": args.bm25_k1,
        "bm25_b": args.bm25_b,
        "tokenizer": "casefold + regex words",
        "stopword_removal": False,
        "stemming": False,
        "tie_breaking": "corpus position",
        "random_policy": (
            "uniform sample without replacement per query; "
            "equivalent to top-k of a uniform random ranking"
        ),
        "map_denominator": "all known relevant answers",
        "retrieval_inputs": "question text only",
        "corpus_sha256": sha256_file(corpus_path),
        "query_file_sha256": sha256_file(query_path),
        "evaluation_queries_file": str(query_path),
    }

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(
        f"Corpus: {len(corpus)} answers; "
        f"queries: {len(queries)}; split: {args.split}",
        flush=True,
    )

    start = time.perf_counter()
    corpus_tokens = [tokenize(record["text"]) for record in corpus]

    if any(not tokens for tokens in corpus_tokens):
        raise ValueError("A document has no tokens.")

    bm25 = BM25Okapi(
        corpus_tokens,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )

    index_seconds = time.perf_counter() - start
    print(f"BM25 index built in {index_seconds:.2f}s", flush=True)

    metric_rows = []

    with (args.output_dir / "rankings.jsonl").open(
        "w", encoding="utf-8"
    ) as rankings:
        for position, query in enumerate(queries, start=1):
            query_id = query["query_id"]
            gold = list(map(str, query["relevant_doc_ids"]))

            for method in ["random", "bm25"]:
                start = time.perf_counter()

                if method == "random":
                    indices = query_rng(
                        args.seed, query_id
                    ).choice(
                        len(corpus),
                        size=args.k,
                        replace=False,
                    )
                    retrieved_scores = None
                else:
                    scores = np.asarray(
                        bm25.get_scores(tokenize(query["text"]))
                    )
                    indices = stable_top_k(scores, args.k)
                    retrieved_scores = [
                        float(scores[i]) for i in indices
                    ]

                retrieval_seconds = time.perf_counter() - start
                ranked_ids = [doc_ids[i] for i in indices]

                metrics = retrieval_metrics(
                    ranked_ids,
                    gold,
                    args.k,
                )

                metric_rows.append({
                    "query_id": query_id,
                    "domain": query.get("domain", ""),
                    "method": method,
                    "n_relevant": len(set(gold)),
                    "retrieval_seconds": retrieval_seconds,
                    **metrics,
                })

                rankings.write(json.dumps({
                    "query_id": query_id,
                    "method": method,
                    "retrieved_doc_ids": ranked_ids,
                    "scores": retrieved_scores,
                }) + "\n")

            if position % 100 == 0:
                rankings.flush()
                print(
                    f"Evaluated {position}/{len(queries)} queries",
                    flush=True,
                )

    per_query = pd.DataFrame(metric_rows)
    per_query.to_csv(
        args.output_dir / "per_query_metrics.csv",
        index=False,
    )

    metric_columns = [
        f"recall@{args.k}",
        f"mrr@{args.k}",
        f"map@{args.k}",
        f"hit_rate@{args.k}",
        "retrieval_seconds",
    ]

    summary = (
        per_query.groupby("method", sort=False)[metric_columns]
        .mean()
        .reset_index()
    )

    summary["n_queries"] = len(queries)
    summary.to_csv(
        args.output_dir / "summary.csv",
        index=False,
    )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    domain_summary = (
        per_query.groupby(["method", "domain"])[metric_columns]
        .mean()
        .reset_index()
    )
    domain_summary.to_csv(
        args.output_dir / "per_domain_metrics.csv",
        index=False,
    )

    save_plot(
        summary,
        args.k,
        args.output_dir / "retrieval_baselines.png",
    )

    print("\nResults:")
    print(summary.to_string(index=False))
    print(f"\nSaved in: {args.output_dir}")


if __name__ == "__main__":
    main()
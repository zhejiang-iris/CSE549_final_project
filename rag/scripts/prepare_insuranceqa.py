from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_vocabulary(path):
    vocabulary = {}

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue

            # Prefer the documented tab separator. Fall back to
            # whitespace for files whose separator differs.
            fields = line.split("\t", 1)
            if len(fields) != 2:
                fields = line.split(maxsplit=1)

            if len(fields) != 2:
                raise ValueError(
                    f"Malformed vocabulary line {line_number}"
                )

            token_id, word = fields

            if token_id in vocabulary:
                raise ValueError(
                    f"Duplicate vocabulary ID: {token_id}"
                )

            vocabulary[token_id] = word

    return vocabulary


def decode_text(encoded, vocabulary):
    decoded = []

    for token in encoded.split():
        if token.startswith("idx_"):
            if token not in vocabulary:
                raise ValueError(f"Unknown vocabulary token: {token}")
            decoded.append(vocabulary[token])
        else:
            decoded.append(token)

    text = " ".join(decoded).strip()

    if not text:
        raise ValueError("Decoded text is empty.")

    return text


def read_answers(path, vocabulary):
    answers = []
    seen = set()

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            fields = line.rstrip("\r\n").split("\t")

            if len(fields) != 2:
                raise ValueError(
                    f"Answer line {line_number}: expected 2 fields."
                )

            answer_id, encoded = fields

            if not answer_id or answer_id in seen:
                raise ValueError(
                    f"Missing or duplicate answer ID: {answer_id!r}"
                )

            seen.add(answer_id)

            answers.append({
                "doc_id": answer_id,
                "text": decode_text(encoded, vocabulary),
            })

    return answers


def read_queries(path, split, vocabulary, answer_ids):
    queries = []
    qrels = []
    domains = Counter()
    pool_with_positive = 0
    total_gold = 0

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            fields = line.rstrip("\r\n").split("\t")

            if len(fields) != 4:
                raise ValueError(
                    f"{split} row {row_id}: expected 4 fields."
                )

            domain, encoded, gold_field, pool_field = fields

            # Deduplicate answer IDs while preserving their order.
            gold_ids = list(dict.fromkeys(gold_field.split()))
            pool_ids = pool_field.split()

            if not gold_ids:
                raise ValueError(
                    f"{split} row {row_id}: no gold answers."
                )

            missing = set(gold_ids) - answer_ids
            if missing:
                raise ValueError(
                    f"{split} row {row_id}: missing gold answers "
                    f"{sorted(missing)}"
                )

            missing_pool = set(pool_ids) - answer_ids
            if missing_pool:
                raise ValueError(
                    f"{split} row {row_id}: unknown pool answer IDs."
                )

            query_id = f"{split}_{row_id:05d}"
            text = decode_text(encoded, vocabulary)

            queries.append({
                "query_id": query_id,
                "text": text,
                "domain": domain,
                "split": split,
                "relevant_doc_ids": gold_ids,
            })

            for answer_id in gold_ids:
                qrels.append((query_id, answer_id, 1))

            domains[domain] += 1
            total_gold += len(gold_ids)

            if set(gold_ids) & set(pool_ids):
                pool_with_positive += 1

    stats = {
        "n_queries": len(queries),
        "n_relevance_pairs": len(qrels),
        "mean_relevant_answers": total_gold / len(queries),
        "domain_counts": dict(sorted(domains.items())),
        "original_solr_pool_contains_any_gold": pool_with_positive,
        "original_solr_pool_hit_rate": (
            pool_with_positive / len(queries)
        ),
    }

    return queries, qrels, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("rag/data/insuranceQA/V2"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rag/data/processed"),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    vocabulary = load_vocabulary(args.input_dir / "vocabulary")

    answers = read_answers(
        args.input_dir / "InsuranceQA.label2answer.raw.encoded.gz",
        vocabulary,
    )
    answer_ids = {answer["doc_id"] for answer in answers}

    write_jsonl(args.output_dir / "corpus.jsonl", answers)

    stats = {
        "dataset": "InsuranceQA V2",
        "retrieval_setting": "full_corpus",
        "source_text": "raw variant decoded using V2 vocabulary",
        "n_documents": len(answers),
        "n_vocabulary_entries": len(vocabulary),
        "mean_document_words": (
            sum(len(a["text"].split()) for a in answers)
            / len(answers)
        ),
        "splits": {},
    }

    all_qrels = []

    for source_split, output_split in [
        ("train", "train"),
        ("valid", "dev"),
        ("test", "test"),
    ]:
        path = args.input_dir / (
            "InsuranceQA.question.anslabel.raw.100.pool.solr."
            f"{source_split}.encoded.gz"
        )

        queries, qrels, split_stats = read_queries(
            path,
            output_split,
            vocabulary,
            answer_ids,
        )

        write_jsonl(
            args.output_dir / f"{output_split}_queries.jsonl",
            queries,
        )

        all_qrels.extend(qrels)
        stats["splits"][output_split] = split_stats

    with (args.output_dir / "qrels.tsv").open(
        "w", encoding="utf-8"
    ) as f:
        f.write("query_id\tdoc_id\trelevance\n")
        for query_id, doc_id, relevance in all_qrels:
            f.write(f"{query_id}\t{doc_id}\t{relevance}\n")

    # Diagnostic only: preserve the supplied splits rather than
    # silently removing repeated question text.
    split_texts = {}
    for split in ["train", "dev", "test"]:
        with (args.output_dir / f"{split}_queries.jsonl").open(
            encoding="utf-8"
        ) as f:
            split_texts[split] = {
                json.loads(line)["text"].casefold()
                for line in f
            }

    stats["exact_question_text_overlap"] = {
        "train_dev": len(split_texts["train"] & split_texts["dev"]),
        "train_test": len(split_texts["train"] & split_texts["test"]),
        "dev_test": len(split_texts["dev"] & split_texts["test"]),
    }

    (args.output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(stats, indent=2))
    print(f"\nPrepared files saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
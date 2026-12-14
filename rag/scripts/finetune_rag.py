from pathlib import Path
import argparse
import json

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_dataset(queries, rankings_path, documents, tokenizer):
    rankings = {}
    for record in read_jsonl(rankings_path):
        if record["method"] == "bm25":
            query_id = record["query_id"]
            if query_id in rankings:
                raise ValueError(f"Duplicate ranking: {query_id}")
            rankings[query_id] = record["retrieved_doc_ids"]

    examples = []
    skipped = 0

    for query in queries:
        query_id = query["query_id"]
        if query_id not in rankings:
            raise ValueError(f"Missing ranking: {query_id}")

        # Match the default 1,024-token context budget in rag.py.
        context_blocks = []
        included_ids = []

        for doc_id in rankings[query_id]:
            doc_id = str(doc_id)
            block = f"[Answer {doc_id}]\n{documents[doc_id]}"
            trial = "\n\n".join(context_blocks + [block])

            if len(tokenizer.encode(
                trial, add_special_tokens=False
            )) <= 1024:
                context_blocks.append(block)
                included_ids.append(doc_id)

        supported_gold = [
            str(doc_id)
            for doc_id in query["relevant_doc_ids"]
            if str(doc_id) in included_ids
        ]

        if not supported_gold:
            skipped += 1
            continue

        context = "\n\n".join(context_blocks)

        # Match the instruction format in your current LongT5 rag.py.
        prompt = (
            "Answer the question using the context below. "
            "If the context does not contain enough information, "
            'respond with "I do not have enough information."\n\n'
            f"Context:\n{context}\n\n"
            f"Question: {query['text']}\n"
            "Answer:"
        )

        input_ids = tokenizer(
            prompt,
            truncation=False,
        )

        if len(input_ids["input_ids"]) > 1536:
            skipped += 1
            continue

        # One deterministic target: first gold answer present in context.
        target = documents[supported_gold[0]]
        labels = tokenizer(
            text_target=target,
            max_length=256,
            truncation=True,
        )

        examples.append({
            **input_ids,
            "labels": labels["input_ids"],
        })

    if not examples:
        raise ValueError("No supported examples were prepared.")

    return Dataset.from_list(examples), {
        "included": len(examples),
        "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path, default=Path("rag/data/processed")
    )
    parser.add_argument("--train-rankings", type=Path, required=True)
    parser.add_argument("--dev-rankings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Choose a new, empty output directory.")

    set_seed(42)

    model_name = "google/long-t5-tglobal-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    documents = {
        str(record["doc_id"]): record["text"]
        for record in read_jsonl(args.data_dir / "corpus.jsonl")
    }

    train_ds, train_stats = build_dataset(
        read_jsonl(args.data_dir / "train_queries.jsonl"),
        args.train_rankings,
        documents,
        tokenizer,
    )
    dev_ds, dev_stats = build_dataset(
        read_jsonl(args.data_dir / "dev_queries.jsonl"),
        args.dev_rankings,
        documents,
        tokenizer,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": model_name,
        "seed": 42,
        "train": train_stats,
        "dev": dev_stats,
        "context_budget": 1024,
        "maximum_input_tokens": 1536,
        "maximum_target_tokens": 256,
        "training_context": "BM25 whole-answer retrieval",
        "filter": "at least one gold answer included in context",
        "selection_metric": "validation loss on filtered examples",
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2)
    )
    print(json.dumps(config, indent=2))

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        learning_rate=5e-5,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        weight_decay=0.01,
        warmup_ratio=0.05,
        report_to="none",
        seed=42,
    )

    model.config.use_cache = False

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
        ),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=1)
        ],
    )

    trainer.train()

    model.config.use_cache = True
    final_dir = args.output_dir / "final_model"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved model: {final_dir}")


if __name__ == "__main__":
    main()
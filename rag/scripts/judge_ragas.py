"""LLM-as-a-judge evaluation of RAG answers with RAGAS (v0.4 `collections` API),
using Gemini (default) or any OpenAI-compatible gateway such as U-M GPT Toolkit
(--base-url) as the judge.

Runs AFTER rag.py. It never touches the generator; it only reads the answers
that rag.py already wrote and asks a judge LLM to score them.

Inputs (pick ONE of the two modes)
  A) Preferred -- exact contexts the generator saw:
       --answers    results/final60_v2_<mode>/answers.jsonl      (from rag.py)
       --references data/manual_eval_60_aligned/reference_answers.jsonl
                                                       (from prepare_manual_eval.py)
  B) Fallback -- only the review CSVs that ship in the repo:
       --review-csv results/evaluation/<mode>_review.csv
       --corpus     data/processed/corpus.jsonl
     Contexts are rebuilt from the FULL text of `context_doc_ids`, which is
     longer than the 128-token chunks the generator actually read, so
     faithfulness / context metrics are slightly optimistic in this mode.

Metrics (all in [0, 1] except rubric_correctness which is 1-5)
  reference-free  : faithfulness, answer_relevancy
  reference-based : factual_correctness, semantic_similarity, context_precision,
                    context_recall, rubric_correctness
  Reference-based metrics are scored once per gold answer and the BEST gold
  score is kept (InsuranceQA queries have ~1.7 equally valid gold answers).
  Context metrics are skipped (NaN) when there is no retrieved context
  (the llm_only system).
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_FREE = ["faithfulness", "answer_relevancy"]
REFERENCE_BASED = [
    "factual_correctness",
    "semantic_similarity",
    "context_precision",
    "context_recall",
    "rubric_correctness",
]
NEEDS_CONTEXT = {"faithfulness", "context_precision", "context_recall"}
ALL_METRICS = REFERENCE_FREE + REFERENCE_BASED

# Rubric mirrors a human "correctness" rating: judged against the gold answer.
CORRECTNESS_RUBRIC = {
    "score1_description": "Off-topic, empty, or just repeats the prompt; shares nothing with the reference.",
    "score2_description": "On the topic but mostly wrong or contradicts the reference; little useful insurance information.",
    "score3_description": "Partly answers the question; some points match the reference but key points are missing or off.",
    "score4_description": "Answers the question and agrees with the reference on the main point; minor omissions or noise.",
    "score5_description": "Fully answers the question and is consistent with the reference; no contradictions.",
}


# ----------------------------------------------------------------- loading --
def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_reference_blob(blob):
    """'[Answer 12]\\ntext\\n\\n[Answer 34]\\ntext' -> ['text', 'text']."""
    parts = re.split(r"\[Answer [^\]]+\]\s*", str(blob))
    return [p.strip() for p in parts if p.strip()]


def load_from_answers(answers_path, references_path):
    refs = {r["query_id"]: r for r in load_jsonl(references_path)}
    records = []
    for row in load_jsonl(answers_path):
        ref = refs.get(row["query_id"])
        if ref is None:
            continue  # answers.jsonl may cover more queries than the eval set
        records.append({
            "query_id": row["query_id"],
            "system": row["system"],
            "domain": ref.get("domain"),
            "question": row["question"],
            "response": row["generated_answer"],
            "contexts": [c["text"] for c in row.get("context_chunks", [])],
            "references": [a["text"] for a in ref["reference_answers"]],
        })
    return records


def load_from_review_csv(csv_path, corpus_path):
    corpus = {str(d["doc_id"]): d["text"] for d in load_jsonl(corpus_path)}
    df = pd.read_csv(csv_path)
    records = []
    for row in df.itertuples():
        doc_ids = ast.literal_eval(row.context_doc_ids) if isinstance(row.context_doc_ids, str) else []
        records.append({
            "query_id": row.query_id,
            "system": row.system,
            "domain": row.reference_domain,
            "question": row.question,
            "response": row.generated_answer if isinstance(row.generated_answer, str) else "",
            "contexts": [corpus[str(i)] for i in doc_ids if str(i) in corpus],
            "references": split_reference_blob(row.reference_answers),
        })
    return records


# ------------------------------------------------------------------- judge --
def build_judge(args):
    """Returns (metrics dict, cleanup coroutine factory)."""
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecision, ContextRecall, FactualCorrectness,
        Faithfulness, RubricsScoreWithReference, SemanticSimilarity,
    )

    if args.base_url:
        # OpenAI-compatible gateway (e.g. U-M GPT Toolkit)
        from openai import AsyncOpenAI
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"Set {args.api_key_env} to your gateway API key.")
        client = AsyncOpenAI(base_url=args.base_url, api_key=key, max_retries=8)
        provider = "openai"
    else:
        from google import genai
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("Set GEMINI_API_KEY (free key at aistudio.google.com) "
                             "or pass --base-url for an OpenAI-compatible gateway.")
        client = genai.Client(api_key=key)
        provider = "google"

    llm = llm_factory(
        args.judge_model, provider=provider, client=client,
        max_tokens=args.max_tokens,
    )
    # llm_factory injects temperature/top_p defaults; drop them unless asked.
    llm.model_args.pop("top_p", None)
    if args.temperature is None:
        llm.model_args.pop("temperature", None)
    else:
        llm.model_args["temperature"] = args.temperature
    # Local embeddings (same family as the retriever) -> no 2nd API key needed.
    emb = embedding_factory("huggingface", args.embedding_model)

    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "factual_correctness": FactualCorrectness(llm=llm, mode="f1"),
        "semantic_similarity": SemanticSimilarity(embeddings=emb),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "rubric_correctness": RubricsScoreWithReference(llm=llm, rubrics=CORRECTNESS_RUBRIC),
    }
    return metrics, client


def call_args(name, rec, reference):
    q, a, ctx = rec["question"], rec["response"], rec["contexts"]
    return {
        "faithfulness": dict(user_input=q, response=a, retrieved_contexts=ctx),
        "answer_relevancy": dict(user_input=q, response=a),
        "factual_correctness": dict(response=a, reference=reference),
        "semantic_similarity": dict(response=a, reference=reference),
        "context_precision": dict(user_input=q, reference=reference, retrieved_contexts=ctx),
        "context_recall": dict(user_input=q, retrieved_contexts=ctx, reference=reference),
        "rubric_correctness": dict(user_input=q, response=a, reference=reference),
    }[name]


async def score_one(metric, name, kwargs, sem, errors, tag, attempts=6):
    async with sem:
        for n in range(attempts):
            try:
                result = await metric.ascore(**kwargs)
                value = float(result.value)
                return None if math.isnan(value) else value
            except Exception as exc:
                msg = f"{type(exc).__name__}:{exc}"
                limited = any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "rate", "quota"))
                if limited and n < attempts - 1:
                    await asyncio.sleep(min(60, 5 * 2 ** n))  # back off, then retry
                    continue
                errors.append(f"{tag}:{name}:{msg[:200]}")
                return None


async def judge_record(rec, metrics, sem, wanted):
    errors = []
    has_ctx = bool(rec["contexts"])
    has_resp = bool(rec["response"].strip())
    tasks, keys = [], []

    for name in wanted:
        if name in NEEDS_CONTEXT and not has_ctx:
            continue
        if not has_resp:
            continue
        if name in REFERENCE_FREE:
            tasks.append(score_one(metrics[name], name, call_args(name, rec, None), sem, errors, rec["query_id"]))
            keys.append((name, None))
        else:
            for k, ref in enumerate(rec["references"]):
                tasks.append(score_one(metrics[name], name, call_args(name, rec, ref), sem, errors, rec["query_id"]))
                keys.append((name, k))

    values = await asyncio.gather(*tasks)

    per_metric = {}
    for (name, k), v in zip(keys, values):
        per_metric.setdefault(name, []).append(v)

    row = {
        "query_id": rec["query_id"], "system": rec["system"], "domain": rec["domain"],
        "question": rec["question"], "n_context_chunks": len(rec["contexts"]),
        "n_references": len(rec["references"]),
    }
    for name in wanted:
        vals = [v for v in per_metric.get(name, []) if v is not None]
        row[name] = max(vals) if vals else np.nan  # best-of-gold for reference metrics
    row["errors"] = " | ".join(errors)
    return row


async def run(records, metrics, args, wanted):
    sem = asyncio.Semaphore(args.concurrency)
    out_rows = []
    done = 0

    async def worker(rec):
        nonlocal done
        row = await judge_record(rec, metrics, sem, wanted)
        done += 1
        print(f"[{done}/{len(records)}] {rec['query_id']} "
              f"{ {m: round(row[m], 2) for m in wanted if not pd.isna(row[m])} }", flush=True)
        return row

    out_rows = await asyncio.gather(*(worker(r) for r in records))
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------- summaries --
def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(df, wanted):
    rows = []
    for m in wanted:
        x = df[m].dropna()
        lo, hi = bootstrap_ci(x)
        rows.append({"metric": m, "n": len(x), "mean": x.mean() if len(x) else np.nan,
                     "std": x.std(ddof=1) if len(x) > 1 else np.nan, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- main --
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--review-csv", type=Path)
    p.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--judge-model", default="gemini-2.5-flash",
                   help="Any Gemini model id your key can use, e.g. gemini-flash-latest.")
    p.add_argument("--base-url", default=None,
                   help="OpenAI-compatible endpoint (e.g. U-M GPT Toolkit). Omit to use Gemini.")
    p.add_argument("--api-key-env", default="UMGPT_API_KEY",
                   help="Env var holding the key when --base-url is used.")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--metrics", nargs="+", choices=ALL_METRICS, default=ALL_METRICS)
    p.add_argument("--temperature", type=float, default=None,
                   help="Omit for the model default.")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--concurrency", type=int, default=1,
                   help="Max simultaneous judge calls. Lower it if you hit 429s.")
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true", help="Load data and show one sample; no LLM calls.")
    a = p.parse_args()
    if bool(a.answers) == bool(a.review_csv):
        p.error("Give either --answers (+ --references) or --review-csv (+ --corpus).")
    if a.answers and not a.references:
        p.error("--answers requires --references.")
    return a


def main():
    args = parse_args()
    records = (load_from_answers(args.answers, args.references) if args.answers
               else load_from_review_csv(args.review_csv, args.corpus))
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise SystemExit("No records loaded.")

    systems = sorted({r["system"] for r in records})
    print(f"Loaded {len(records)} records | system(s): {systems}")
    if args.dry_run:
        r = records[0]
        print(json.dumps({**r, "contexts": [c[:120] + "..." for c in r["contexts"][:2]],
                          "references": [x[:120] + "..." for x in r["references"]]}, indent=2))
        return

    metrics, client = build_judge(args)
    df = asyncio.run(run(records, metrics, args, args.metrics))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = systems[0] if len(systems) == 1 else "mixed"
    df.to_csv(args.output_dir / f"{tag}_per_query.csv", index=False)
    summary = summarize(df, args.metrics)
    summary.to_csv(args.output_dir / f"{tag}_summary.csv", index=False)
    if df["domain"].notna().any():
        df.groupby("domain")[args.metrics].mean().to_csv(args.output_dir / f"{tag}_per_domain.csv")
    (args.output_dir / f"{tag}_judge_config.json").write_text(json.dumps({
        "ragas": __import__("ragas").__version__, "provider": "openai-compatible:" + args.base_url if args.base_url else "google-gemini",
        "judge_model": args.judge_model, "temperature": args.temperature,
        "embedding_model": args.embedding_model, "metrics": args.metrics,
        "reference_aggregation": "max over gold answers",
        "n_records": len(records),
        "input_mode": "answers+references" if args.answers else "review_csv (full-doc contexts)",
    }, indent=2))
    print("\n" + summary.round(3).to_string(index=False))
    n_err = int((df["errors"] != "").sum())
    if n_err:
        print(f"\n{n_err} queries had judge errors; see the 'errors' column in {tag}_per_query.csv")


if __name__ == "__main__":
    main()
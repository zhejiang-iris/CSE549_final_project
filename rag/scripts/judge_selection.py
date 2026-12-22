from __future__ import annotations
import argparse
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats
import judge_ragas as jr

DEFAULT_CSVS = [f"results/evaluation/{m}_review.csv" for m in ("llm_only", "dense_rag", "intent_rag")]
RUBRIC_TXT = "Score 1-5 how correct/useful the ANSWER is for the QUESTION, judged against the GOLD answers.\n" + "\n".join(
    f"{k[5]}: {v}" for k, v in jr.CORRECTNESS_RUBRIC.items()
)

def prepare(args):
    rng = np.random.default_rng(args.seed)
    by_system = {}
    for csv in args.review_csv:
        recs = jr.load_from_review_csv(csv, args.corpus)
        by_system[recs[0]["system"]] = {r["query_id"]: r for r in recs if r["response"].strip()}
    common = sorted(set.intersection(*[set(d) for d in by_system.values()]))
    qids = list(rng.choice(common, size=min(args.n_queries, len(common)), replace=False))

    items = []
    for system, d in by_system.items():
        for q in qids:
            r = d[q]
            items.append({**r, "query_id": f"real|{system}|{q}", "system": f"real:{system}", "contexts": []})

    
    pool_sys = "dense_rag" if "dense_rag" in by_system else next(iter(by_system))
    shuffled = list(rng.permutation(qids))
    for i, q in enumerate(qids):
        base = by_system[pool_sys][q]
        if len(base["references"]) >= 2:
            items.append({**base, "query_id": f"pos|{q}", "system": "ctrl_pos", "contexts": [],
                          "response": base["references"][0], "references": base["references"][1:]})
        other = shuffled[(shuffled.index(q) + 1) % len(shuffled)]
        items.append({**base, "query_id": f"neg|{q}", "system": "ctrl_neg", "contexts": [],
                      "response": by_system[pool_sys][other]["response"]})

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "calibration.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    real = [it for it in items if it["system"].startswith("real:")]
    rng.shuffle(real)  
    sheet = pd.DataFrame({
        "item_id": [it["query_id"] for it in real],
        "question": [it["question"] for it in real],
        "answer": [it["response"] for it in real],
        "gold_answers": ["\n---\n".join(it["references"]) for it in real],
        "human_score": "",
    })
    sheet.to_csv(out / "human_labeling_sheet.csv", index=False)
    (out / "labeling_rubric.txt").write_text(RUBRIC_TXT)
    n_pos = sum(i["system"] == "ctrl_pos" for i in items)
    print(f"Wrote {len(real)} real items to label, {n_pos} pos + {len(qids)} neg controls -> {out}")
    print("Label human_labeling_sheet.csv (column human_score, 1-5) using labeling_rubric.txt.")



def qwk(a, b, k=5):
    a, b = np.clip(np.rint(a), 1, k).astype(int) - 1, np.clip(np.rint(b), 1, k).astype(int) - 1
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return np.nan if (W * E).sum() == 0 else 1 - (W * O).sum() / (W * E).sum()


def evaluate_model(df, human):
    """df: item rows with columns query_id, system, r1 (and r2). human: Series item_id->score."""
    out = {}
    out["fail_rate"] = df["r1"].isna().mean()
    pos, neg = df.loc[df.system == "ctrl_pos", "r1"].dropna(), df.loc[df.system == "ctrl_neg", "r1"].dropna()
    out["pos_mean"], out["neg_mean"] = pos.mean(), neg.mean()
    out["control_auc"] = (stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))
                          if len(pos) and len(neg) else np.nan)
    real = df[df.system.str.startswith("real:")]
    means = real.groupby("system")["r1"].mean()
    out["llm_only_ranks_last"] = bool(means.idxmin() == "real:llm_only") if "real:llm_only" in means else np.nan
    for s, v in means.items():
        out[f"mean_{s.split(':')[1]}"] = v
    if "r2" in df:
        both = df.dropna(subset=["r1", "r2"])
        out["repeat_exact_agree"] = (both.r1.round() == both.r2.round()).mean() if len(both) else np.nan
    if human is not None:
        m = real.assign(h=real.query_id.map(human)).dropna(subset=["h", "r1"])
        if len(m) >= 5:
            out["n_human"] = len(m)
            out["spearman"] = stats.spearmanr(m.r1, m.h).statistic
            out["qwk"] = qwk(m.r1, m.h)
            out["within1"] = (np.abs(m.r1.round() - m.h) <= 1).mean()
            out["exact"] = (m.r1.round() == m.h).mean()
            out["mae"] = np.abs(m.r1 - m.h).mean()
    return out


def run(args):
    records = [json.loads(line) for line in (args.output_dir / "calibration.jsonl").open(encoding="utf-8")]
    human = None
    if args.human_labels:
        h = pd.read_csv(args.human_labels)
        h = h[pd.to_numeric(h["human_score"], errors="coerce").notna()]
        human = pd.Series(h.human_score.astype(float).values, index=h.item_id)
        print(f"Using {len(human)} human labels.")
    if args.force_ipv4:
        jr.force_ipv4()

    scores, rows = pd.DataFrame({"query_id": [r["query_id"] for r in records],
                                 "system": [r["system"] for r in records]}), []
    for model in args.models:
        ns = SimpleNamespace(base_url=args.base_url, api_key_env=args.api_key_env, judge_model=model,
                             max_tokens=args.max_tokens, temperature=args.temperature,
                             embedding_model=args.embedding_model, concurrency=args.concurrency)
        metrics, _ = jr.build_judge(ns)
        df = scores.copy()
        t0 = time.time()
        async def score_all():
            
            return [await jr.run(records, metrics, ns, ["rubric_correctness"])
                    for _ in range(args.repeats)]

        for k, res in enumerate(asyncio.run(score_all()), start=1):
            df[f"r{k}"] = res.set_index("query_id").loc[df.query_id, "rubric_correctness"].values
            errs = res.loc[res.errors != "", "errors"]
            if len(errs):
                print(f"[{model}] repeat {k}: {len(errs)} items had errors; first: {errs.iloc[0][:300]}")
        row = {"model": model, "seconds": round(time.time() - t0), **evaluate_model(df, human)}
        rows.append(row)
        df.to_csv(args.output_dir / f"scores_{model.replace('/', '_')}.csv", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "judge_selection_summary.csv", index=False)
    print("\n" + summary.round(3).T.to_string(header=False))
    key = "qwk" if "qwk" in summary and summary["qwk"].notna().any() else "control_auc"
    ok = summary[summary.fail_rate <= 0.05]
    if len(ok):
        print(f"\nBest by {key} (fail_rate<=5%): {ok.sort_values(key, ascending=False).iloc[0]['model']}")
        print("Report it with the full table: agreement with humans, control AUC, repeat consistency, cost.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--review-csv", nargs="+", default=DEFAULT_CSVS)
    a.add_argument("--corpus", default="data/processed/corpus.jsonl")
    a.add_argument("--n-queries", type=int, default=20, help="queries per system (x3 systems to label)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--output-dir", type=Path, required=True)
    b = sub.add_parser("run")
    b.add_argument("--output-dir", type=Path, required=True)
    b.add_argument("--models", nargs="+", required=True)
    b.add_argument("--human-labels", type=Path)
    b.add_argument("--repeats", type=int, default=2)
    b.add_argument("--base-url")
    b.add_argument("--api-key-env", default="UMGPT_API_KEY")
    b.add_argument("--force-ipv4", action="store_true")
    b.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    b.add_argument("--max-tokens", type=int, default=2048)
    b.add_argument("--temperature", type=float, default=None)
    b.add_argument("--concurrency", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    a.corpus = Path(a.corpus) if hasattr(a, "corpus") else None
    prepare(a) if a.cmd == "prepare" else run(a)
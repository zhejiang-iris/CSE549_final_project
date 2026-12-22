from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def short(name, n=22):
    name = str(name).split("/")[-1]
    return name if len(name) <= n else name[: n - 1] + "…"


def grouped_bars(ax, models, series, ylim=None, ylabel=""):
    """series: {label: [value per model]}"""
    x = np.arange(len(models))
    w = 0.8 / max(1, len(series))
    for i, (lab, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            if pd.notna(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([short(m) for m in models], rotation=15, ha="right")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=len(series))
    ax.spines[["top", "right"]].set_visible(False)


def col(df, name):
    return df[name].tolist() if name in df else [np.nan] * len(df)


def overview(summary, out):
    models = summary["model"].tolist()
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    ax = axs[0, 0]
    if summary.get("qwk", pd.Series(dtype=float)).notna().any():
        grouped_bars(ax, models, {"Weighted kappa": col(summary, "qwk"),
                                  "Spearman": col(summary, "spearman"),
                                  "Within ±1": col(summary, "within1")}, (0, 1.15))
        ax.set_title("Agreement with human labels (higher = better)")
    else:
        ax.text(0.5, 0.5, "No human labels provided", ha="center", va="center")
        ax.set_axis_off()

    ax = axs[0, 1]
    grouped_bars(ax, models, {"Positive control\n(other gold answer)": col(summary, "pos_mean"),
                              "Negative control\n(answer to other question)": col(summary, "neg_mean")},
                 (0, 5.8), "mean rubric score (1-5)")
    for i, a in enumerate(col(summary, "control_auc")):
        ax.text(i, 5.45, f"AUC {a:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Control items: judge should separate them")

    ax = axs[1, 0]
    sys_cols = [c for c in ("mean_llm_only", "mean_dense_rag", "mean_intent_rag") if c in summary]
    grouped_bars(ax, models, {c.replace("mean_", ""): col(summary, c) for c in sys_cols},
                 (0, 5.8), "mean rubric score (1-5)")
    ax.set_title("Mean score per RAG system (llm_only should rank last)")

    ax = axs[1, 1]
    grouped_bars(ax, models, {"Success rate": [1 - v for v in col(summary, "fail_rate")],
                              "Repeat exact agreement": col(summary, "repeat_exact_agree")},
                 (0, 1.15))
    for i, s in enumerate(col(summary, "seconds")):
        ax.text(i, 1.08, f"{s:.0f}s", ha="center", fontsize=8)
    ax.set_title("Reliability (runtime shown on top)")

    fig.suptitle("LLM-as-a-judge model selection", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def confusion(summary, d, human_path, out):
    h = pd.read_csv(human_path)
    h = h[pd.to_numeric(h["human_score"], errors="coerce").notna()]
    human = pd.Series(h.human_score.astype(float).values, index=h.item_id)
    models = summary["model"].tolist()
    fig, axs = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), squeeze=False)
    for ax, m in zip(axs[0], models):
        s = pd.read_csv(d / f"scores_{m.replace('/', '_')}.csv")
        s = s[s.system.str.startswith("real:")].assign(h=lambda x: x.query_id.map(human)).dropna(subset=["h", "r1"])
        M = np.zeros((5, 5))
        for hh, jj in zip(np.clip(np.rint(s.h), 1, 5).astype(int), np.clip(np.rint(s.r1), 1, 5).astype(int)):
            M[hh - 1, jj - 1] += 1
        ax.imshow(M, cmap="Blues")
        for i in range(5):
            for j in range(5):
                if M[i, j]:
                    ax.text(j, i, int(M[i, j]), ha="center", va="center",
                            color="white" if M[i, j] > M.max() / 2 else "black")
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(5), range(1, 6))
        ax.set_xlabel("Judge score")
        ax.set_ylabel("Human score")
        ax.set_title(short(m))
    fig.suptitle("Judge vs human (diagonal = agreement)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--human-labels", type=Path)
    a = p.parse_args()
    summary = pd.read_csv(a.dir / "judge_selection_summary.csv")
    overview(summary, a.dir / "judge_selection_overview.png")
    print("wrote", a.dir / "judge_selection_overview.png")
    if a.human_labels:
        confusion(summary, a.dir, a.human_labels, a.dir / "judge_vs_human_confusion.png")
        print("wrote", a.dir / "judge_vs_human_confusion.png")


if __name__ == "__main__":
    main()
# Long-Context RAG with Intent Awareness: Insurance Question Answering with Domain-Aware RAG
Team Members: Sampan Chaudhuri, Zhe Jiang, Sidhant Singh

## Introduction

This project investigates whether insurance-domain classification improves retrieval and generated-answer correctness.

The system combines:
- **DeBERTa-v3-base** for six-domain classification.
- **MiniLM embeddings and FAISS** for dense retrieval.
- **TF-IDF document keywords** for domain-guided reranking.
- **Fine-tuned LongT5** for answer generation.

Each question is processed independently. The system does not maintain conversation history or execute policy changes.

## Supported modes

| Mode | Retrieval | Domain-guided reranking |
|---|---|---|
| `llm_only` | No | No |
| `dense_rag` | Yes | No |
| `intent_rag` | Yes | Yes |

All modes use the same fine-tuned LongT5 checkpoint. The `intent_rag` classifier predicts six broad insurance domains.

## Dataset
### Intent
* IntentGrasp: (Dataset) https://huggingface.co/datasets/yuweiyin/IntentGrasp; (Paper) https://arxiv.org/abs/2605.06832
    * ACID (Amfam Chatbot Intent Dataset)
        * Dataset: https://github.com/AmFamMLTeam/ACID
        * Paper: https://ceur-ws.org/Vol-2666/KDD_Converse20_paper_10.pdf
    * BlendX
        * Dataset: https://github.com/HYU-NLP/BlendX
        * Paper: https://aclanthology.org/2024.lrec-main.218.pdf
    * CLINC (Out-of-Scope Eval)
        * Dataset: https://github.com/clinc/oos-eval
        * Paper: https://aclanthology.org/D19-1131.pdf
* Bitext insurance: (Dataset) https://huggingface.co/datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset

### RAG
* InsuranceQA: (Dataset) https://github.com/shuzi/insuranceQA.git

## Instructions

### 1. Setup

Run commands from the repository root using Python 3.11.

```bash
python3.11 -m venv .venv-rag
source .venv-rag/bin/activate
python -m pip install --upgrade pip

python -m pip install \
  torch==2.8.0 \
  transformers==4.57.0 \
  huggingface-hub==0.36.0 \
  datasets==4.4.1 \
  accelerate \
  sentence-transformers==3.4.1 \
  faiss-cpu \
  rank_bm25 \
  scikit-learn \
  pandas numpy matplotlib sentencepiece protobuf

python -m pip check
```

#### Required model files

Obtain the trained checkpoints from the project team or reproduce training below:

```text
rag/results/longt5_finetuned/final_model/
intent/results/domains_focal_cb_seed549/final_model/
```

The classifier directory must include `intent_labels.json`. The selected classifier uses **focal-CB with argmax, without offsets**.

Model weights and downloaded datasets are not included in ordinary Git commits.

### 2. Download and prepare InsuranceQA

```bash
mkdir -p rag/data

git clone https://github.com/shuzi/insuranceQA.git \
  rag/data/insuranceQA

python rag/scripts/prepare_insuranceqa.py \
  --input-dir rag/data/insuranceQA/V2 \
  --output-dir rag/data/processed
```

Skip cloning if the repository already exists.

The preparation script decodes vocabulary IDs and preserves original query splits, answer IDs, and correct-answer mappings. Retrieval ignores the supplied SOLR candidate pools and searches all **27,413 answer documents**.

Prepared files:

```text
rag/data/processed/
    corpus.jsonl
    train_queries.jsonl
    dev_queries.jsonl
    test_queries.jsonl
    qrels.tsv
    dataset_stats.json
```

InsuranceQA contains 12,889 training, 2,000 validation, and 2,000 test questions. The retrieval documents are answer texts, not full policy PDFs.

### 3. Ask a question interactively

The current script accepts a JSONL query file rather than providing a persistent chat loop.

#### Enter a question

```bash
mkdir -p rag/data/interactive

python -c 'import json; from pathlib import Path; q=input("Enter an insurance question: ").strip(); assert q, "Question cannot be empty"; Path("rag/data/interactive/question.jsonl").write_text(json.dumps({"query_id": "interactive_00001", "question": q}) + "\n", encoding="utf-8")'
```

This overwrites only the temporary interactive question file.

#### Run the system

```bash
source .venv-rag/bin/activate
RUN_ID=$(date +%Y%m%d_%H%M%S)

OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
python rag/src/rag.py \
  --mode intent_rag \
  --model-name rag/results/longt5_finetuned/final_model \
  --intent-model intent/results/domains_focal_cb_seed549/final_model \
  --queries rag/data/interactive/question.jsonl \
  --corpus rag/data/processed/corpus.jsonl \
  --output "rag/results/interactive_${RUN_ID}/answers.jsonl" \
  --device cpu \
  --chunk-size 128 \
  --overlap 32 \
  --candidate-k 100 \
  --top-k 10 \
  --document-keywords 5 \
  --intent-weight 0.2 \
  --context-tokens 1024 \
  --max-new-tokens 256 \
  --seed 42
```

To run without domain reranking, change `--mode` to `dense_rag` and omit `--intent-model`. For no retrieval, use `llm_only`.

Each run embeds all 27,413 corpus documents on the CPU before answering, so `dense_rag` and `intent_rag` can take 10–20 minutes per run.

#### Display the result

Run in the same terminal:

```bash
python - "$RUN_ID" <<'PY'
import json
import sys
from pathlib import Path

path = Path(f"rag/results/interactive_{sys.argv[1]}/answers.jsonl")
with path.open() as f:
    result = json.loads(next(f))

print("\nQuestion:", result["question"])
print("Predicted domain:", result["predicted_intent"])
print("\nAnswer:", result["generated_answer"])
print("\nRetrieved IDs:", result["retrieved_doc_ids"])
print("Context IDs:", result["context_doc_ids"])
print("Response seconds:", result["response_seconds"])
PY
```

The script rebuilds its embedding index on each invocation. For multiple questions, put them into one JSONL file and run once.

Existing result files are not overwritten. Use a fresh output path for each experiment.

### 4. How domain-guided retrieval works

1. DeBERTa predicts the question’s insurance domain.
2. MiniLM retrieves up to 100 distinct answer candidates.
3. TF-IDF supplies up to five keywords for each complete answer document.
4. DeBERTa embeds the predicted domain and concatenated keyword strings.
5. Candidates are reranked using:

```text
Score = 0.8 × scaled dense similarity
      + 0.2 × scaled domain-keyword similarity
```

6. The top ten answers are selected and their chunks packed into a
   1,024-token LongT5 context budget.
7. LongT5 generates the answer.

The predicted domain affects ranking but is not separately inserted into the generation prompt. This embedding-based reranking is a heuristic, not a guarantee of improved retrieval.

### 5. Reproduce classifier training (optional)

Skip this section if the trained classifier is available.

#### Download and combine source data

Sources:
- [IntentGrasp](https://huggingface.co/datasets/yuweiyin/IntentGrasp):
  selected ACID, CLINC, and BlendX examples.
- [Bitext insurance](https://huggingface.co/datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset).

```bash
python intent/data/download_dataset.py
```

If the expected Bitext CSV is not already present:

```bash
python intent/data/download_bitext.py
```

Combine the selected examples:

```bash
python intent/data/combine_dataset.py
```

Output:

```text
intent/data/insurance_intent.csv
```

Source intent labels are mapped to:
- auto-insurance
- life-insurance
- health-insurance
- other-insurance
- home-insurance
- retirement-plans

Original source splits are pooled. The training script performs additional
cleaning and creates a stratified 70/10/20 split with seed 549.

#### Train CE and focal-CB

Create the fixed evaluation set in Section 7 first; its questions are used
only for an overlap-exclusion check.

```bash
for LOSS in ce focal_cb; do
  python intent/scripts/train_intent_ablation.py \
    --dataset intent/data/insurance_intent.csv \
    --exclude-queries rag/data/manual_eval_60_aligned/model_inputs.jsonl \
    --output-dir "intent/results/domains_${LOSS}_seed549" \
    --loss "$LOSS" \
    --seed 549 \
    --max-length 512
done
```

Run substantial training on a compute node, not a Great Lakes login node.
Use a separate intent environment if needed.

Evaluate:

```bash
python intent/scripts/evaluate_intents.py \
  --run-dir intent/results/domains_ce_seed549

python intent/scripts/evaluate_intents.py \
  --run-dir intent/results/domains_focal_cb_seed549
```

The focal run saves both argmax and offset-adjusted predictions. The final
integrated classifier was selected using validation results and uses argmax.

### 6. Reproduce LongT5 training (optional)

Skip this section if the fine-tuned generator is available.

Generate full BM25 rankings:

```bash
for SPLIT in train dev; do
  python rag/scripts/evaluate_retrieval_baselines.py \
    --data-dir rag/data/processed \
    --split "$SPLIT" \
    --output-dir "rag/results/retrieval_${SPLIT}"
done
```

Fine-tune:

```bash
python rag/scripts/finetune_rag.py \
  --data-dir rag/data/processed \
  --train-rankings rag/results/retrieval_train/rankings.jsonl \
  --dev-rankings rag/results/retrieval_dev/rankings.jsonl \
  --output-dir rag/results/longt5_finetuned
```

Training starts from `google/long-t5-tglobal-base` and uses BM25-retrieved
whole-answer context. Examples are retained only when a known relevant
answer fits within the assembled context.

The reported run used 5,598 training examples and 831 validation examples,
with three epochs and validation-loss checkpoint selection.

### 7. Prepare and run the fixed evaluation set

This section prepares system outputs; it does not assign manual ratings.

```bash
python rag/scripts/prepare_manual_eval.py \
  --data-dir rag/data/processed \
  --output-dir rag/data/manual_eval_60_aligned \
  --n-queries 60 \
  --seed 42 \
  --systems llm_only dense_rag intent_rag
```

The sampler selects questions approximately proportionally within the six
specified domains, excludes exact training/development text overlaps, and
saves questions and references separately.

Reuse the existing set if already prepared. Do not resample based on results.

#### Generate answers locally

```bash
for MODE in llm_only dense_rag intent_rag; do
  EXTRA_ARGS=()
  if [ "$MODE" = "intent_rag" ]; then
    EXTRA_ARGS+=(--intent-model intent/results/domains_focal_cb_seed549/final_model)
  fi

  OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python rag/src/rag.py \
    --mode "$MODE" \
    --model-name rag/results/longt5_finetuned/final_model \
    --queries rag/data/manual_eval_60_aligned/model_inputs.jsonl \
    --corpus rag/data/processed/corpus.jsonl \
    --output "rag/results/final60_v2_${MODE}/answers.jsonl" \
    --device cpu \
    --chunk-size 128 \
    --overlap 32 \
    --candidate-k 100 \
    --top-k 10 \
    --document-keywords 5 \
    --intent-weight 0.2 \
    --context-tokens 1024 \
    --max-new-tokens 256 \
    --seed 42 \
    "${EXTRA_ARGS[@]}"
done
```

All systems use the same generator and shared evidence-conditioned prompt.
The LLM-only evidence section is empty, making it an evidence-removal
ablation of a context-trained generator. 

#### Evaluate the classifier on the fixed evaluation set

`predict_insuranceqa.py` writes predictions in the format read by
`evaluate_intents.py`; `compare_intent_results.py` prints the comparison table.

```bash
for LOSS in ce focal_cb; do
  python intent/scripts/predict_insuranceqa.py \
    --run-dir "intent/results/domains_${LOSS}_seed549" \
    --queries rag/data/manual_eval_60_aligned/evaluation_queries.jsonl \
    --output-dir "intent/results/domains_${LOSS}_seed549_insuranceqa60"

  python intent/scripts/evaluate_intents.py \
    --run-dir "intent/results/domains_${LOSS}_seed549_insuranceqa60"
done

python intent/scripts/compare_intent_results.py \
  --ce-run intent/results/domains_ce_seed549_insuranceqa60 \
  --focal-run intent/results/domains_focal_cb_seed549_insuranceqa60 \
  --output-dir intent/results/insuranceqa60_comparison
```

### 8. Great Lakes 
Submit the batch scripts from the repository root. Each script uses the
directory it was submitted from to find `intent/` and `rag/`, and Slurm writes
the logs to `slurm_logs/` there.

Classifier training. Each job trains one classifier, evaluates it on the
combined dataset's test split, and then evaluates it on the 60 InsuranceQA
questions (end of Section 7). Create `rag/data/manual_eval_60_aligned` before
submitting:

```bash
mkdir -p slurm_logs
sbatch intent/scripts/train_intent.slurm ce
```

After completion:

```bash
sbatch intent/scripts/train_intent.slurm focal_cb
```

When both jobs have finished, print the InsuranceQA comparison table:

```bash
python intent/scripts/compare_intent_results.py \
  --ce-run intent/results/domains_ce_seed549_insuranceqa60 \
  --focal-run intent/results/domains_focal_cb_seed549_insuranceqa60 \
  --output-dir intent/results/insuranceqa60_comparison
```

RAG generation:

```bash
sbatch rag/scripts/evaluate_rag.slurm llm_only
```

After each job finishes:

```bash
sbatch rag/scripts/evaluate_rag.slurm dense_rag
sbatch rag/scripts/evaluate_rag.slurm intent_rag
```

Check jobs:

```bash
squeue --me
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
```

Use the log filenames defined in the batch script.

### 9. Evaluate retrieval

The evaluation scripts can run locally without a GPU.

Random/BM25:

```bash
python rag/scripts/evaluate_retrieval_baselines.py \
  --data-dir rag/data/processed \
  --split test \
  --queries-file rag/data/manual_eval_60_aligned/evaluation_queries.jsonl \
  --output-dir rag/results/retrieval_manual60_aligned \
  --k 10 \
  --seed 42
```

The reported Random/BM25 results are already included in
`rag/results/retrieval_manual60_aligned`. The script does not overwrite a
non-empty output directory, so use a new `--output-dir` to rerun it.

Dense and domain-aware rankings:

```bash
for MODE in dense_rag intent_rag; do
  python rag/scripts/evaluate_rag_retrieval.py \
    --queries rag/data/manual_eval_60_aligned/evaluation_queries.jsonl \
    --answers "rag/results/final60_v2_${MODE}/answers.jsonl" \
    --corpus rag/data/processed/corpus.jsonl \
    --output-dir "rag/results/final60_v2_${MODE}/retrieval_evaluation" \
    --k 10
done
```

These calculate retrieval metrics, not generated-answer correctness.
Retrieval metrics are not applicable to LLM-only.

## Evaluation

Do not feed reference answers to the generator. Keep the same questions and
rubric across systems.

## Limitations

- InsuranceQA contains historical and sometimes conflicting information.
  Outputs are not verified current insurance advice.
- Fixed-token chunks may end mid-sentence.
- LongT5 may copy source-author identities or promotional language.
- Broad domain classification does not guarantee relevant answer selection.
- The script rebuilds indexes per run and does not automatically resume.
- Earlier prompt revisions followed inspection of held-out outputs; this
  limitation should be disclosed in the report.
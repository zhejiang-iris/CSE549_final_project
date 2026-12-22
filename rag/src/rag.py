from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from retrieval_utils import BM25Index, rrf_fuse
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    set_seed,
)

torch.set_num_threads(1)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["llm_only", "dense_rag", "intent_rag"],
        required=True,
    )
    p.add_argument("--model-name", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--intent-model", type=Path)
    p.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    p.add_argument(
        "--retrieval", choices=["dense", "hybrid"], default="dense",
        help="hybrid = dense + BM25 fused with Reciprocal Rank Fusion.",
    )
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument(
        "--cross-encoder", default=None,
        help="Optional cross-encoder to re-score the top candidates, "
             "e.g. cross-encoder/ms-marco-MiniLM-L-6-v2.",
    )
    p.add_argument("--rerank-depth", type=int, default=30)
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--candidate-k", type=int, default=100)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--document-keywords", type=int, default=5)
    p.add_argument("--intent-weight", type=float, default=0.2)
    p.add_argument("--context-tokens", type=int, default=1024)
    p.add_argument("--max-input-tokens", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()

    if not 0 <= args.overlap < args.chunk_size:
        p.error("Require 0 <= overlap < chunk-size.")
    if not 0 <= args.intent_weight <= 1:
        p.error("intent-weight must be between 0 and 1.")
    for name in [
        "chunk_size", "candidate_k", "top_k", "document_keywords",
        "context_tokens", "max_input_tokens", "max_new_tokens",
        "rrf_k", "rerank_depth",
    ]:
        if getattr(args, name) <= 0:
            p.error(f"{name} must be positive.")
    if args.candidate_k < args.top_k:
        p.error("candidate-k must be at least top-k.")
    if args.mode == "intent_rag" and args.intent_model is None:
        p.error("intent_rag requires --intent-model.")
    if args.limit is not None and args.limit <= 0:
        p.error("limit must be positive.")
    if not (args.model_name / "config.json").exists():
        p.error("Supply the local fine-tuned LongT5 directory.")
    return args


class IntentModel:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, use_fast=False, local_files_only=True
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True
            ).to("cpu").eval()
        )
        labels_path = path / "intent_labels.json"
        if not labels_path.exists():
            raise FileNotFoundError("Missing intent_labels.json.")
        self.labels = json.loads(labels_path.read_text())
        expected = {
            "auto-insurance", "life-insurance", "health-insurance",
            "other-insurance", "home-insurance", "retirement-plans",
        }
        if (
            set(self.labels) != expected
            or len(self.labels) != self.model.config.num_labels
        ):
            raise ValueError("Expected the six-domain classifier.")

    @torch.inference_mode()
    def predict(self, question):
        inputs = self.tokenizer(
            question, return_tensors="pt",
            truncation=True, max_length=512,
        )
        probabilities = self.model(**inputs).logits.softmax(-1)[0]
        index = int(probabilities.argmax())
        return self.labels[index], float(probabilities[index])

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 16):
            inputs = self.tokenizer(
                texts[start:start + 16],
                padding=True, truncation=True,
                max_length=256, return_tensors="pt",
            )
            hidden = self.model.base_model(
                **inputs, return_dict=True
            ).last_hidden_state

            mask = inputs["attention_mask"].bool()
            for token_id in self.tokenizer.all_special_ids:
                mask &= inputs["input_ids"] != token_id
            if not mask.any(dim=1).all():
                raise ValueError("Keyword text has no content tokens.")

            mask = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (
                (hidden * mask).sum(1)
                / mask.sum(1).clamp(min=1)
            )
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            vectors.append(pooled.cpu().numpy())
        return np.concatenate(vectors)


class Retriever:
    def __init__(self, documents, args):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.args = args
        self.n_documents = len(documents)
        self.embedder = SentenceTransformer(
            args.embedding_model, device="cpu"
        )
        tokenizer = self.embedder.tokenizer
        capacity = (
            self.embedder.max_seq_length
            - tokenizer.num_special_tokens_to_add(pair=False)
        )
        if args.chunk_size > capacity:
            raise ValueError(
                f"Chunk size exceeds embedding content limit {capacity}."
            )

        self.chunks = []
        for document in documents:
            ids = tokenizer.encode(
                document["text"], add_special_tokens=False,
                truncation=False, verbose=False,
            )
            for number, start in enumerate(
                range(0, len(ids), args.chunk_size - args.overlap)
            ):
                end = min(start + args.chunk_size, len(ids))
                text = tokenizer.decode(
                    ids[start:end], skip_special_tokens=True
                ).strip()
                if text:
                    length = len(tokenizer(
                        text, truncation=False, verbose=False
                    )["input_ids"])
                    if length > self.embedder.max_seq_length:
                        raise ValueError("Reconstructed chunk is too long.")
                    self.chunks.append({
                        "doc_id": str(document["doc_id"]),
                        "chunk_id": f"{document['doc_id']}_chunk_{number}",
                        "text": text,
                    })
                if end == len(ids):
                    break

        if not self.chunks:
            raise ValueError("No chunks created.")

        print(f"Chunks: {len(self.chunks):,}", flush=True)
        embeddings = self.embedder.encode(
            [c["text"] for c in self.chunks],
            batch_size=64, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        self.embeddings = embeddings
        self.doc_chunk_indices = {}
        for i, chunk in enumerate(self.chunks):
            self.doc_chunk_indices.setdefault(chunk["doc_id"], []).append(i)
        self.bm25 = (
            BM25Index(documents) if args.retrieval == "hybrid" else None
        )

    def retrieve(self, question):
        length = len(self.embedder.tokenizer(
            question, truncation=False, verbose=False
        )["input_ids"])
        if length > self.embedder.max_seq_length:
            raise ValueError("Question exceeds embedding input limit.")

        embedding = self.embedder.encode(
            [question], normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embedding = np.ascontiguousarray(embedding, dtype=np.float32)

        target = min(self.args.candidate_k, self.n_documents)
        search_k = min(target * 2, self.index.ntotal)

        while True:
            scores, indices = self.index.search(embedding, search_k)
            candidates, seen = [], set()
            for score, index in zip(scores[0], indices[0]):
                if index < 0:
                    continue
                chunk = self.chunks[index]
                if chunk["doc_id"] in seen:
                    continue
                candidates.append({
                    **chunk, "dense_score": float(score)
                })
                seen.add(chunk["doc_id"])
                if len(candidates) == target:
                    break

            if len(candidates) >= target or search_k == self.index.ntotal:
                break
            search_k = min(search_k * 2, self.index.ntotal)

        if self.bm25 is None:
            for c in candidates:
                c["base_score"] = float(
                    (np.clip(c["dense_score"], -1, 1) + 1) / 2
                )
            return candidates
        return self._fuse(question, embedding[0], candidates, target)

    def _fuse(self, question, query_vector, dense_candidates, target):
        """Reciprocal Rank Fusion of dense and BM25 document rankings."""
        by_doc = {c["doc_id"]: c for c in dense_candidates}
        bm25_ids = self.bm25.search(question, target)
        fused = rrf_fuse(
            [[c["doc_id"] for c in dense_candidates], bm25_ids],
            k=self.args.rrf_k,
        )[:target]

        top = fused[0][1] if fused else 1.0
        out = []
        for doc_id, fused_score in fused:
            candidate = by_doc.get(doc_id)
            if candidate is None:  
                rows = self.doc_chunk_indices[doc_id]
                sims = self.embeddings[rows] @ query_vector
                best = int(np.argmax(sims))
                candidate = {
                    **self.chunks[rows[best]],
                    "dense_score": float(sims[best]),
                }
            out.append({
                **candidate,
                "fusion_score": float(fused_score),
                "base_score": float(fused_score / top),
            })
        return out


class Reranker:
    def __init__(self, documents, classifier, args):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.classifier = classifier
        self.weight = args.intent_weight
        self.document_vectors = {}
        self.label_vectors = {}

        vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        )
        matrix = vectorizer.fit_transform(
            [d["text"] for d in documents]
        )
        terms = vectorizer.get_feature_names_out()
        self.keywords = {}
        for i, document in enumerate(documents):
            row = matrix.getrow(i)
            order = np.lexsort((row.indices, -row.data))
            ids = row.indices[order[:args.document_keywords]]
            self.keywords[str(document["doc_id"])] = terms[ids].tolist()

    def rerank(self, candidates, label):
        if label not in self.label_vectors:
            self.label_vectors[label] = self.classifier.encode(
                [label.replace("-", " ")]
            )[0]

        missing = [
            c["doc_id"] for c in candidates
            if c["doc_id"] not in self.document_vectors
            and self.keywords[c["doc_id"]]
        ]
        if missing:
            vectors = self.classifier.encode([
                " ".join(self.keywords[doc_id]) for doc_id in missing
            ])
            self.document_vectors.update(zip(missing, vectors))

        ranked = []
        for candidate in candidates:
            doc_id = candidate["doc_id"]
            vector = self.document_vectors.get(doc_id)
            similarity = (
                float(np.dot(self.label_vectors[label], vector))
                if vector is not None else None
            )
            dense = candidate.get(
                "base_score",
                (np.clip(candidate["dense_score"], -1, 1) + 1) / 2,
            )
            score = float(dense)
            if similarity is not None:
                intent = (np.clip(similarity, -1, 1) + 1) / 2
                score = float(
                    (1 - self.weight) * dense + self.weight * intent
                )
            ranked.append({
                **candidate,
                "document_keywords": self.keywords[doc_id],
                "intent_similarity": similarity,
                "combined_score": score,
            })
        return sorted(ranked, key=lambda c: -c["combined_score"])


def build_prompt(chunks, question):
    context = "\n\n".join(
        f"[Answer {c['doc_id']}]\n{c['text']}" for c in chunks
    )
    prompt = (
        "Answer the question using the context below. "
        "If the context does not contain enough information, "
        'respond with "I do not have enough information."\n\n'
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    return prompt, context


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a GPU allocation.")

    config_path = args.output.with_suffix(".config.json")
    if args.output.exists() or config_path.exists():
        raise FileExistsError("Choose a new output path.")

    queries = load_jsonl(args.queries)
    if args.limit:
        queries = queries[:args.limit]
    if not queries:
        raise ValueError("No queries.")
    ids = [q["query_id"] for q in queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate query IDs.")
    for query in queries:
        text = query.get("question", query.get("text"))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid question.")

    retriever = classifier = reranker = None
    start = time.perf_counter()

    if args.mode != "llm_only":
        documents = load_jsonl(args.corpus)
        doc_ids = [str(d["doc_id"]) for d in documents]
        if not documents or len(doc_ids) != len(set(doc_ids)):
            raise ValueError("Empty corpus or duplicate document IDs.")
        if any(
            not isinstance(d["text"], str) or not d["text"].strip()
            for d in documents
        ):
            raise ValueError("Invalid document text.")

        retriever = Retriever(documents, args)
        if args.mode == "intent_rag":
            classifier = IntentModel(args.intent_model)
            reranker = Reranker(documents, classifier, args)

    cross_encoder = None
    if args.cross_encoder and args.mode != "llm_only":
        from sentence_transformers import CrossEncoder
        cross_encoder = CrossEncoder(
            args.cross_encoder, device=args.device, max_length=512
        )

    setup_seconds = time.perf_counter() - start
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, local_files_only=True
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name, local_files_only=True,
        torch_dtype=torch.float32,
    ).to(args.device).eval()

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    config.update({
        "protocol_version": "shared_context_prompt_v2",
        "generator_finetuned_for_qa": True,
        "queries_sha256": file_hash(args.queries),
        "corpus_sha256": (
            file_hash(args.corpus) if retriever else None
        ),
        "intent_rule": "argmax; no offsets",
        "chunk_units": "MiniLM tokenizer tokens",
        "context_units": "LongT5 tokenizer tokens",
        "setup_seconds": setup_seconds,
        "llm_only_definition": "context-trained generator with evidence removed",
        "latency_excludes": "initial model loading and index construction",
        "reranking_cache": "lazy; first-use computations included in latency",
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))

    with args.output.open("w", encoding="utf-8") as output:
        for number, query in enumerate(queries, start=1):
            question = query.get("question", query.get("text"))
            synchronize()
            response_start = time.perf_counter()

            start = time.perf_counter()
            label, probability = (
                classifier.predict(question) if classifier else (None, None)
            )
            intent_seconds = time.perf_counter() - start if classifier else 0

            start = time.perf_counter()
            candidates = retriever.retrieve(question) if retriever else []
            retrieval_seconds = time.perf_counter() - start if retriever else 0

            start = time.perf_counter()
            ranked = reranker.rerank(candidates, label) if reranker else candidates
            reranking_seconds = time.perf_counter() - start if reranker else 0
            if cross_encoder is not None and ranked:
                start = time.perf_counter()
                head = ranked[:args.rerank_depth]
                ce_scores = cross_encoder.predict(
                    [(question, c["text"]) for c in head],
                    batch_size=32, show_progress_bar=False,
                )
                head = [
                    {**c, "cross_encoder_score": float(sc)}
                    for c, sc in zip(head, ce_scores)
                ]
                head.sort(key=lambda c: -c["cross_encoder_score"])
                ranked = head + ranked[args.rerank_depth:]
                reranking_seconds += time.perf_counter() - start
            retrieved = ranked[:args.top_k]

            selected = []
            for chunk in retrieved:
                trial = selected + [chunk]
                prompt, context = build_prompt(trial, question)
                context_length = len(tokenizer.encode(
                    context, add_special_tokens=False, verbose=False
                ))
                prompt_length = len(tokenizer.encode(
                    prompt, verbose=False
                ))
                if (
                    context_length <= args.context_tokens
                    and prompt_length <= args.max_input_tokens
                ):
                    selected = trial

            prompt, context = build_prompt(selected, question)
            inputs = tokenizer(
                prompt, return_tensors="pt",
                truncation=False, verbose=False,
            ).to(args.device)
            input_tokens = inputs["input_ids"].shape[1]
            if input_tokens > args.max_input_tokens:
                raise ValueError("Prompt exceeds input budget.")

            synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )[0]
            synchronize()
            generation_seconds = time.perf_counter() - start

            answer = tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip()

            record = {
                "query_id": query["query_id"],
                "system": args.mode,
                "question": question,
                "generated_answer": answer,
                "predicted_intent": label,
                "intent_probability": probability,
                "candidate_doc_ids": [c["doc_id"] for c in candidates],
                "retrieved_doc_ids": [c["doc_id"] for c in retrieved],
                "retrieved_chunks": retrieved,
                "context_doc_ids": [c["doc_id"] for c in selected],
                "context_chunks": selected,
                "context_tokens": len(tokenizer.encode(
                    context, add_special_tokens=False, verbose=False
                )),
                "input_tokens": int(input_tokens),
                "output_tokens": sum(
                    t not in tokenizer.all_special_ids
                    for t in generated.tolist()
                ),
                "intent_seconds": intent_seconds,
                "retrieval_seconds": retrieval_seconds,
                "reranking_seconds": reranking_seconds,
                "generation_seconds": generation_seconds,
                "response_seconds": time.perf_counter() - response_start,
                "reached_generation_limit": (
                    len(generated) - 1 >= args.max_new_tokens
                ),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            print(
                f"Completed {number}/{len(queries)} "
                f"| {record['response_seconds']:.2f}s",
                flush=True,
            )

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
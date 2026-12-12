"""Compare four retrieval policies on the untouched official FiQA-2018 test split."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, md5
from itertools import chain
import io
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from elasticsearch import Elasticsearch, helpers
from loguru import logger

from scripts.retrieval_benchmark import DIMENSIONS, MODEL, MODEL_FILES, REVISION
from scripts.retrieval_scifact import score

MD5 = "17918ed23cd04fb15047f73e6c3bd9d9"
TOP_K = 10
CANDIDATES = 20
BATCH = 96
WARMUP = 24
METHODS = ("bm25", "dense", "hybrid", "guarded")
METRICS = ("recall_at_5", "ndcg_at_10")


def load_archive(path):
    with path.open("rb") as stream:
        if file_digest(stream, lambda: md5(usedforsecurity=False)).hexdigest() != MD5:
            raise ValueError("Expected the public BEIR FiQA archive with published MD5")
    with ZipFile(path) as archive:
        def records(name, include_title=False):
            result = {}
            with archive.open(f"fiqa/{name}.jsonl") as stream:
                for line in stream:
                    row = json.loads(line)
                    doc_id = str(row["_id"])
                    text = row["text"]
                    if include_title and row.get("title"):
                        text = f"{row['title']}\n{text}"
                    if doc_id in result or (name == "queries" and not text.strip()):
                        raise ValueError(f"Invalid {name} record: {doc_id}")
                    result[doc_id] = text
            return result

        docs = records("corpus", True)
        queries = records("queries")
        judgments = defaultdict(dict)
        with archive.open("fiqa/qrels/test.tsv") as raw, io.TextIOWrapper(raw) as stream:
            reader = csv.reader(stream, delimiter="\t")
            if next(reader) != ["query-id", "corpus-id", "score"]:
                raise ValueError("Unexpected test qrels header")
            for query, doc, grade in reader:
                if query not in queries or doc not in docs or doc in judgments[query]:
                    raise ValueError(f"Invalid FiQA test qrel: {query}/{doc}")
                judgments[query][doc] = int(grade)
    if (len(docs), len(judgments), sum(map(len, judgments.values()))) != (57638, 648, 1706):
        raise ValueError("Unexpected FiQA corpus or test split sizes")
    return dict(sorted(docs.items())), [(q, queries[q], judgments[q]) for q in sorted(judgments)]


def guard(lexical_ids, hybrid_ids, k=TOP_K):
    """Freeze the SciFact-derived rule: pin BM25 #1, then dedup/truncate."""
    return list(dict.fromkeys(chain(lexical_ids[:1], hybrid_ids)))[:k]


def build_encoder(model_dir):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for filename, digest in MODEL_FILES.items():
        with (model_dir / filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {filename}")
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    tok.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model_quint8_avx2.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])

    def encode(texts):
        tokens = tok.encode_batch(texts)
        arrays = {field: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
                  for field, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                      ("token_type_ids", "type_ids")]}
        states = session.run(["last_hidden_state"],
                             {i.name: arrays[i.name] for i in session.get_inputs()})[0]
        mask = arrays["attention_mask"][..., None]
        pooled = (states * mask).sum(axis=1) / mask.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if pooled.shape != (len(texts), DIMENSIONS) or not np.isfinite(pooled).all() or (norms == 0).any():
            raise ValueError("Invalid MiniLM embedding")
        return (pooled / norms).tolist()
    return encode


def milliseconds(start):
    return (perf_counter_ns() - start) / 1e6


def evaluate(es, docs, queries, encode, index, workers):
    from app.core.settings import settings
    from app.vector.elasticsearch import indexes, search

    errors = []
    es_search = es.search

    def checked(*args, **kwargs):
        try:
            response = es_search(*args, **kwargs)
            if response["timed_out"] or response["_shards"]["failed"]:
                raise RuntimeError("Elasticsearch returned incomplete results")
            return response
        except Exception as e:
            errors.append(e)
            raise

    with (patch.object(settings.elasticsearch, "index_name", index),
          patch.object(settings.ai, "embedding_dimensions", DIMENSIONS),
          patch.object(indexes, "get_es", return_value=es),
          patch.object(search, "get_es", return_value=es),
          patch.object(es, "search", side_effect=checked)):
        if es.indices.exists(index=index):
            raise RuntimeError("Temporary index already exists")
        try:
            if not indexes.ensure_index(index):
                raise RuntimeError("Could not create temporary evaluation index")
            # Avoid refresh-driven segment churn; index is disposable.
            es.indices.put_settings(index=index, settings={"refresh_interval": "-1"})
            # Stable length buckets limit padding without using test labels.
            items = sorted(docs.items(), key=lambda item: (len(item[1]), item[0]))
            batches = [items[i:i+BATCH] for i in range(0, len(items), BATCH)]

            def embed_batch(batch):
                return encode([text for _, text in batch])

            def actions():
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for group in range(0, len(batches), workers):
                        ready = batches[group:group+workers]
                        for idx, (batch, vectors) in enumerate(
                            zip(ready, executor.map(embed_batch, ready), strict=True), group
                        ):
                            for i, ((key, text), vector) in enumerate(
                                zip(batch, vectors, strict=True), idx * BATCH
                            ):
                                yield {"_op_type": "create", "_index": index, "_id": key,
                                       "_source": {"text": text, "doc_id": key,
                                                   "chunk_id": i, "embedding": vector}}
                            if idx % 50 == 0:
                                print(f"Indexed batch {idx+1}/{len(batches)}", flush=True)

            count, _ = helpers.bulk(es, actions(), chunk_size=BATCH, refresh=False)
            es.indices.refresh(index=index)
            es.indices.forcemerge(index=index, max_num_segments=1)
            if count != len(docs) or es.count(index=index)["count"] != len(docs):
                raise RuntimeError("Incomplete evaluation corpus")
            print(f"Indexed {count}; evaluating {len(queries)} queries", flush=True)

            def run(text, vector, method):
                start = perf_counter_ns()
                lexical = [] if method == "dense" else search.perform_bm25_search(text, CANDIDATES)
                lexical_ids = [h["doc_id"] for h in lexical]
                dense = [] if method == "bm25" else search.perform_knn_search(vector, CANDIDATES)
                if errors:
                    raise RuntimeError("Search failed; refusing to score fallback") from errors[0]
                if method != "bm25" and len(dense) != CANDIDATES:
                    raise RuntimeError("Incomplete dense candidate list")
                if method == "bm25":
                    result = lexical_ids[:TOP_K]
                elif method == "dense":
                    result = [h["doc_id"] for h in dense[:TOP_K]]
                else:
                    hybrid = [h["doc_id"] for h in search.combine_search_results(dense, lexical, TOP_K)]
                    result = guard(lexical_ids, hybrid) if method == "guarded" else hybrid
                return result, milliseconds(start)

            # Synthetic queries warm the encoder; the same warmup prefix is discarded
            # for retrieval timing, then every official test query is measured once.
            encode(["warming the model"])
            vectors, embedding_ms = [], []
            for _, query, _ in queries:
                start = perf_counter_ns()
                vectors.append(encode([query])[0])
                embedding_ms.append(milliseconds(start))
            for (_, query, _), vector in zip(queries[:WARMUP], vectors[:WARMUP], strict=True):
                for method in METHODS:
                    run(query, vector, method)
            rows, timing = [], {m: [] for m in METHODS}
            for i, ((query_id, text, qrels), vector) in enumerate(zip(queries, vectors, strict=True)):
                row = {"query_id": query_id, "qrels": qrels}
                offset = i % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    ranking, elapsed = run(text, vector, method)
                    timing[method].append(elapsed)
                    row[method] = {"top_10": ranking, **score(ranking, qrels)}
                if row["guarded"]["top_10"] != guard(row["bm25"]["top_10"], row["hybrid"]["top_10"]):
                    raise RuntimeError(f"Nondeterministic paired ranking for {query_id}")
                rows.append(row)
            return rows, timing, embedding_ms
        finally:
            es.indices.delete(index=index, ignore_unavailable=True)


def latency(samples):
    return {"p50": round(median(samples), 3),
            "p95": round(sorted(samples)[ceil(0.95 * len(samples))-1], 3)}


def paired(rows, baseline, candidate):
    result = {}
    for key in METRICS:
        outcomes = Counter()
        for row in rows:
            delta = row[candidate][key] - row[baseline][key]
            outcomes["tied" if abs(delta) <= 1e-12 else "better" if delta > 0 else "worse"] += 1
        result[key] = {label: outcomes[label] for label in ("better", "tied", "worse")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=59200)
    parser.add_argument("--index-workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    docs, queries = load_archive(args.dataset)
    encoder = build_encoder(args.model_dir)
    logger.remove()
    with Elasticsearch(f"http://127.0.0.1:{args.port}", request_timeout=120, max_retries=0) as es:
        version = es.info()["version"]["number"]
        if version != "8.13.4":
            raise RuntimeError(f"Expected Elasticsearch 8.13.4, got {version}")
        rows, timing, embedding_ms = evaluate(
            es, docs, queries, encoder, f"rag-fiqa-{uuid4().hex}", args.index_workers
        )
    reports = {m: {**{k: round(mean(r[m][k] for r in rows), 6) for k in METRICS},
                   "retrieval_ms": latency(timing[m])} for m in METHODS}
    contrasts = [(b, c) for b, c in (("bm25", "dense"), ("bm25", "hybrid"),
                                     ("bm25", "guarded"), ("hybrid", "guarded"))]
    summary = {
        "dataset": "BEIR FiQA-2018 test", "dataset_md5": MD5, "documents": len(docs),
        "empty_source_documents": sum(not text.strip() for text in docs.values()),
        "test_queries": len(rows), "qrels": sum(len(r["qrels"]) for r in rows),
        "embedding_model": MODEL, "embedding_revision": REVISION, "model_sha256": MODEL_FILES,
        "elasticsearch": version, "warmup_queries": WARMUP, "top_k": TOP_K,
        "candidates_per_retriever": CANDIDATES, "knn_num_candidates": CANDIDATES * 5,
        "batch1_query_embedding_ms": latency(embedding_ms),
        "guard": "Pin lexical #1, then append hybrid top-10 without duplicates; truncate at 10.",
        "methods": reports, "paired": {f"{c}_vs_{b}": paired(rows, b, c) for b, c in contrasts},
    }
    args.output.write_text(json.dumps({**summary, "queries": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

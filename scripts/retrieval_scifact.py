"""Paired BM25 vs. hybrid document retrieval on the official BEIR SciFact test split."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, md5
import io
import json
from math import ceil, log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

from elasticsearch import Elasticsearch, helpers
from loguru import logger

from scripts.retrieval_benchmark import DIMENSIONS, MODEL, MODEL_FILES, REVISION, encode

MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
TOP_K = 10
CANDIDATES = 2 * TOP_K
BATCH_SIZE = 96
WARMUP = 24


def load_archive(path):
    with path.open("rb") as stream:
        if file_digest(stream, lambda: md5(usedforsecurity=False)).hexdigest() != MD5:
            raise ValueError("Expected the BEIR SciFact archive with the published MD5")
    with ZipFile(path) as archive:
        def records(name, concatenate_title=False):
            with archive.open(f"scifact/{name}.jsonl") as stream:
                result = {}
                for line in stream:
                    row = json.loads(line)
                    key = str(row["_id"])
                    if key in result:
                        raise ValueError(f"Duplicate {name} ID: {key}")
                    text = row["text"]
                    if concatenate_title and row.get("title"):
                        text = f"{row['title']}\n{text}"
                    if not text.strip():
                        raise ValueError(f"Empty {name} text: {key}")
                    result[key] = text
                return result

        docs = records("corpus", concatenate_title=True)
        queries = records("queries")
        labels = defaultdict(dict)
        with archive.open("scifact/qrels/test.tsv") as stream:
            for query, doc, grade in csv.reader(io.TextIOWrapper(stream), delimiter="\t"):
                if query == "query-id":
                    continue
                if query not in queries or doc not in docs or doc in labels[query]:
                    raise ValueError(f"Invalid qrels pair: {query}, {doc}")
                labels[query][doc] = int(grade)

    if (len(docs), len(labels), sum(len(v) for v in labels.values())) != (5183, 300, 339):
        raise ValueError("Unexpected SciFact document, test query or qrels counts")
    if any(not any(grade > 0 for grade in judged.values()) for judged in labels.values()):
        raise ValueError("A test query has no positive judgments")
    return dict(sorted(docs.items())), [(key, queries[key], labels[key]) for key in sorted(labels)]


def score(ranking, relevant):
    if len(set(ranking)) != len(ranking):
        raise ValueError("Expected unique document IDs")
    positive = {doc: grade for doc, grade in relevant.items() if grade > 0}

    def dcg(grades):
        return sum((2 ** grade - 1) / log2(rank + 1)
                   for rank, grade in enumerate(grades, 1))

    gains = [positive.get(doc, 0) for doc in ranking[:TOP_K]]
    ideal = sorted(positive.values(), reverse=True)[:TOP_K]
    if not ideal:
        raise ValueError("Expected at least one positive judgment")
    return {
        "recall_at_5": sum(grade > 0 for grade in gains[:5]) / len(positive),
        "ndcg_at_10": dcg(gains) / dcg(ideal),
    }


def encode_batches(model_dir, texts):
    for i in range(0, len(texts), BATCH_SIZE):
        yield from encode(model_dir, texts[i:i+BATCH_SIZE])


def evaluate(es, docs, queries, model_dir, index):
    from app.core.settings import settings
    from app.vector.elasticsearch import indexes, search

    errors = []
    real_search = es.search

    def checked_search(*args, **kwargs):
        try:
            response = real_search(*args, **kwargs)
            if response["timed_out"] or response["_shards"]["failed"]:
                raise RuntimeError("Incomplete Elasticsearch search")
            return response
        except Exception as error:
            errors.append(error)
            raise

    with (patch.object(settings.elasticsearch, "index_name", index),
          patch.object(settings.ai, "embedding_dimensions", DIMENSIONS),
          patch.object(indexes, "get_es", return_value=es),
          patch.object(search, "get_es", return_value=es),
          patch.object(es, "search", side_effect=checked_search)):
        if es.indices.exists(index=index):
            raise RuntimeError("Temporary evaluation index already exists")
        try:
            if not indexes.ensure_index(index):
                raise RuntimeError("Could not create the evaluation index")
            actions = (
                {"_op_type": "create", "_index": index, "_id": doc,
                 "_source": {"text": text, "doc_id": doc, "chunk_id": i, "embedding": vector}}
                for i, ((doc, text), vector) in enumerate(
                    zip(docs.items(), encode_batches(model_dir, list(docs.values())), strict=True)
                )
            )
            count, _ = helpers.bulk(es, actions, chunk_size=BATCH_SIZE, refresh=False)
            es.indices.refresh(index=index)
            es.indices.forcemerge(index=index, max_num_segments=1)
            if count != len(docs) or es.count(index=index)["count"] != len(docs):
                raise RuntimeError("Evaluation index does not contain the full corpus")

            vectors = list(encode_batches(model_dir, [q[1] for q in queries]))
            rows = []
            timings = {"bm25": [], "hybrid": []}

            def run(text, vector, method):
                start = perf_counter_ns()
                lexical = search.perform_bm25_search(text, CANDIDATES)
                if method == "hybrid":
                    dense = search.perform_knn_search(vector, CANDIDATES)
                    if len(dense) != CANDIDATES:
                        raise RuntimeError("Incomplete kNN candidates")
                    hits = search.combine_search_results(dense, lexical, TOP_K)
                else:
                    hits = lexical[:TOP_K]
                duration = (perf_counter_ns() - start) / 1_000_000
                if errors:
                    raise RuntimeError("Search failed; refusing to score an empty fallback") from errors[0]
                return [hit["doc_id"] for hit in hits], duration

            for (_, query, _), vector in zip(queries[:WARMUP], vectors[:WARMUP], strict=True):
                for method in timings:
                    run(query, vector, method)

            for i, ((query_id, query, qrels), vector) in enumerate(zip(queries, vectors, strict=True)):
                row = {"query_id": query_id, "qrels": qrels}
                methods = ("bm25", "hybrid") if i % 2 == 0 else ("hybrid", "bm25")
                for method in methods:
                    ranking, duration = run(query, vector, method)
                    timings[method].append(duration)
                    row[method] = {"top_10": ranking, **score(ranking, qrels)}
                rows.append(row)
            return rows, timings
        finally:
            es.indices.delete(index=index, ignore_unavailable=True)


def summarize(rows, timings):
    metrics = ("recall_at_5", "ndcg_at_10")
    report = {}
    for method, samples in timings.items():
        report[method] = {
            **{key: round(mean(row[method][key] for row in rows), 6) for key in metrics},
            "retrieval_p50_ms": round(median(samples), 3),
            "retrieval_p95_ms": round(sorted(samples)[ceil(0.95 * len(samples)) - 1], 3),
        }
    report["hybrid_paired_outcomes"] = {}
    for key in metrics:
        outcomes = Counter()
        for row in rows:
            delta = row["hybrid"][key] - row["bm25"][key]
            outcome = "tied" if abs(delta) < 1e-12 else "better" if delta > 0 else "worse"
            outcomes[outcome] += 1
        report["hybrid_paired_outcomes"][key] = {
            label: outcomes[label] for label in ("better", "tied", "worse")
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=59200)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logger.remove()
    docs, queries = load_archive(args.dataset)
    with Elasticsearch(f"http://127.0.0.1:{args.port}", request_timeout=120, max_retries=0) as es:
        version = es.info()["version"]["number"]
        if version != "8.13.4":
            raise RuntimeError(f"Expected Elasticsearch 8.13.4, got {version}")
        rows, timings = evaluate(es, docs, queries, args.model_dir, f"rag-scifact-{uuid4().hex}")
    report = {
        "dataset": "BEIR SciFact test", "dataset_md5": MD5, "documents": len(docs),
        "test_queries": len(rows), "qrels": sum(len(row["qrels"]) for row in rows),
        "elasticsearch": version, "embedding_model": MODEL, "embedding_revision": REVISION,
        "model_sha256": MODEL_FILES, "top_k": TOP_K, "candidates_per_retriever": CANDIDATES,
        "knn_num_candidates": CANDIDATES * 5, "warmup_queries": WARMUP,
        "latency_scope": "warm query retrieval only; excludes embedding, indexing and generation",
        "metrics": summarize(rows, timings), "queries": rows,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()

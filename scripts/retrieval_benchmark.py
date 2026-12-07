"""Compare the application's BM25 and hybrid ranking on disposable Elasticsearch."""

import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from unittest.mock import patch
from uuid import uuid4

from elasticsearch import Elasticsearch, helpers
from loguru import logger

FIXTURE = Path(__file__).with_name("retrieval_corpus.json")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}
TOP_K = 5
CANDIDATES = 2 * TOP_K
DIMENSIONS = 384


def load_corpus():
    raw = FIXTURE.read_bytes()
    corpus = json.loads(raw)
    docs, queries = corpus["documents"], corpus["queries"]
    groups = {"exact", "paraphrase", "mixed"}
    if (len(docs) < CANDIDATES or len({q["id"] for q in queries}) != len(queries)
            or {q["group"] for q in queries} != groups):
        raise ValueError("Invalid benchmark corpus")
    for q in queries:
        labels = q["relevant"]
        if not labels or len(set(labels)) != len(labels) or not set(labels) <= docs.keys():
            raise ValueError(f"Invalid relevance judgments for {q['id']}")
        if q["group"] == "paraphrase":
            query_tokens = set(re.findall(r"[a-z0-9]+", q["text"].lower()))
            for doc in labels:
                doc_tokens = set(re.findall(r"[a-z0-9]+", docs[doc].lower()))
                if query_tokens & doc_tokens:
                    raise ValueError(f"Unexpected token overlap in {q['id']}")
    return docs, queries, sha256(raw).hexdigest()


def encode(model_dir, texts):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for filename, digest in MODEL_FILES.items():
        with (model_dir / filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {filename}")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=128)
    tokens = tokenizer.encode_batch(texts)
    arrays = {
        "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
        "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
        "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model_quint8_avx2.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    states = session.run(["last_hidden_state"], {i.name: arrays[i.name] for i in session.get_inputs()})[0]
    mask = arrays["attention_mask"][..., None]
    pooled = (states * mask).sum(axis=1) / mask.sum(axis=1)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if pooled.shape != (len(texts), DIMENSIONS) or not np.isfinite(pooled).all() or (norms == 0).any():
        raise ValueError("Encoder returned an invalid embedding")
    return (pooled / norms).tolist()


def score(ranking, relevant):
    positions = {doc: i for i, doc in enumerate(ranking[:TOP_K], 1)}
    ranks = {doc: positions.get(doc) for doc in relevant}
    found = [rank for rank in ranks.values() if rank is not None]
    return {"ranks": ranks, "recall_at_5": len(found) / len(relevant),
            "reciprocal_rank_at_5": 1 / min(found) if found else 0.0}


def evaluate(es, docs, queries, vectors, index):
    from app.core.settings import settings
    from app.vector.elasticsearch import indexes, search

    errors = []
    real_search = es.search

    def checked_search(*args, **kwargs):
        try:
            response = real_search(*args, **kwargs)
            if response["timed_out"] or response["_shards"]["failed"]:
                raise RuntimeError("Elasticsearch returned incomplete search results")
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
                raise RuntimeError("Unable to create the evaluation index")
            count, _ = helpers.bulk(es, [
                {"_op_type": "create", "_index": index, "_id": doc_id,
                 "_source": {"text": body, "doc_id": doc_id, "chunk_id": i,
                             "filename": f"{doc_id}.txt", "embedding": vectors[i]}}
                for i, (doc_id, body) in enumerate(docs.items())
            ], refresh="wait_for")
            if count != len(docs) or es.count(index=index)["count"] != len(docs):
                raise RuntimeError("Evaluation corpus was not fully indexed")
            results = []
            for offset, q in enumerate(queries, len(docs)):
                # Both methods see the identical BM25 candidate list; hybrid adds kNN.
                lexical = search.perform_bm25_search(q["text"], CANDIDATES)
                dense = search.perform_knn_search(vectors[offset], CANDIDATES)
                if errors:
                    raise RuntimeError(f"Failed retrieval on {q['id']}") from errors[0]
                if len(dense) != CANDIDATES:
                    raise RuntimeError(f"Incomplete dense candidates for {q['id']}")
                hybrid = search.combine_search_results(dense, deepcopy(lexical), TOP_K)
                rankings = {
                    "bm25": [hit["doc_id"] for hit in lexical[:TOP_K]],
                    "hybrid": [hit["doc_id"] for hit in hybrid],
                }
                results.append({**q, **{
                    name: {"top_5": ranking, **score(ranking, q["relevant"])}
                    for name, ranking in rankings.items()
                }})
            return results
        finally:
            es.indices.delete(index=index, ignore_unavailable=True)


def summarize(rows):
    groups = {"all": rows}
    groups.update({g: [row for row in rows if row["group"] == g]
                   for g in sorted({row["group"] for row in rows})})
    return {
        group: {
            "queries": len(items),
            **{
                name: {metric: round(sum(row[name][metric] for row in items) / len(items), 6)
                       for metric in ("recall_at_5", "reciprocal_rank_at_5")}
                for name in ("bm25", "hybrid")
            },
        }
        for group, items in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=59200, help="Local disposable Elasticsearch port")
    parser.add_argument("--output", type=Path, help="Write a reproducible JSON report")
    args = parser.parse_args()
    logger.remove()
    docs, queries, digest = load_corpus()
    vectors = encode(args.model_dir, [*docs.values(), *(q["text"] for q in queries)])
    index = f"rag-retrieval-benchmark-{uuid4().hex}"
    with Elasticsearch(f"http://127.0.0.1:{args.port}", request_timeout=15, max_retries=0) as es:
        version = es.info()["version"]["number"]
        if version != "8.13.4":
            raise RuntimeError(f"Expected Elasticsearch 8.13.4, got {version}")
        rows = evaluate(es, docs, queries, vectors, index)
    report = {
        "corpus_sha256": digest, "documents": len(docs), "elasticsearch": version,
        "embedding_model": MODEL, "embedding_revision": REVISION, "model_sha256": MODEL_FILES,
        "top_k": TOP_K, "bm25_candidates": CANDIDATES, "knn_candidates": CANDIDATES,
        "knn_num_candidates": CANDIDATES * 5, "metrics": summarize(rows), "queries": rows,
    }
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

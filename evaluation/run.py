"""Evaluate three local retrieval baselines on a labelled synthetic fixture."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from time import perf_counter_ns


FIXTURE = Path(__file__).with_name("synthetic.json")
DIMENSIONS = 512
METHODS = ("bm25", "dense_hash", "hybrid_rrf")


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def dense_vector(text):
    """Fixed signed character-trigram hashing; no semantic model or API."""
    normalized = " " + " ".join(tokens(text)) + " "
    values = [0.0] * DIMENSIONS
    for i in range(len(normalized) - 2):
        gram = normalized[i:i + 3].encode("utf-8")
        bucket = int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "big")
        values[(bucket >> 1) % DIMENSIONS] += 1 if bucket & 1 else -1
    norm = math.sqrt(sum(x * x for x in values))
    return [x / norm for x in values] if norm else values


def rank(scores):
    """Stable document-ID tie-break; no relevance labels participate."""
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


def fuse(*rankings, offset=60):
    # Reciprocal rank fusion avoids incomparable BM25 and cosine scales.
    scores = Counter()
    for ranking in rankings:
        for i, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (offset + i)
    return rank(scores)


class Index:
    def __init__(self, corpus):
        self.terms = {row["id"]: Counter(tokens(row["text"])) for row in corpus}
        self.lengths = {doc_id: sum(terms.values()) for doc_id, terms in self.terms.items()}
        self.avg_length = sum(self.lengths.values()) / len(self.lengths)
        self.df = Counter(term for terms in self.terms.values() for term in terms)
        self.vectors = {row["id"]: dense_vector(row["text"]) for row in corpus}

    def bm25(self, query):
        n = len(self.terms)
        k1, b = 1.2, 0.75
        weighted_query = {}
        for term in sorted(set(tokens(query))):
            if (df := self.df.get(term)):
                weighted_query[term] = math.log1p((n - df + 0.5) / (df + 0.5))
        scores = {}
        for doc, terms in self.terms.items():
            factor = k1 * (1 - b + b * self.lengths[doc] / self.avg_length)
            scores[doc] = sum(
                idf * tf * (k1 + 1) / (tf + factor)
                for term, idf in weighted_query.items()
                if (tf := terms.get(term))
            )
        return rank(scores)

    def dense_hash(self, query):
        q = dense_vector(query)
        scores = {doc: sum(a * b for a, b in zip(q, d)) for doc, d in self.vectors.items()}
        return rank(scores)

    def hybrid_rrf(self, query):
        return fuse(self.bm25(query), self.dense_hash(query))


def validate(data):
    ids = set()
    for doc in data["corpus"]:
        if not doc["id"] or doc["id"] in ids or not tokens(doc["text"]):
            raise ValueError(f"Bad document row: {doc['id']!r}")
        ids.add(doc["id"])
    query_ids, query_texts = set(), set()
    for query in data["queries"]:
        gold = query["relevant"]
        normalized = tuple(tokens(query["text"]))
        if (not query["id"] or query["id"] in query_ids or not normalized
                or normalized in query_texts or not gold or len(set(gold)) != len(gold)
                or not set(gold) <= ids):
            raise ValueError(f"Bad query or relevance labels: {query['id']!r}")
        query_ids.add(query["id"])
        query_texts.add(normalized)
    if not ids or not query_ids:
        raise ValueError("Nonempty corpus and queries are required")


def recall(ranked, gold, k):
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def evaluate(data, k=5, repeats=10):
    validate(data)
    if repeats < 1 or not 1 <= k <= len(data["corpus"]):
        raise ValueError("repeats must be positive and k must be within the corpus size")
    index = Index(data["corpus"])
    report = {}
    queries = data["queries"]
    for name in METHODS:
        retrieve = getattr(index, name)
        expected = [retrieve(query["text"]) for query in queries]  # warmup
        score, misses = 0.0, []
        for query, ranking in zip(queries, expected):
            value = recall(ranking, query["relevant"], k)
            score += value
            if value < 1:
                misses.append({
                    "id": query["id"],
                    "query": query["text"],
                    "missed": sorted(set(query["relevant"]) - set(ranking[:k])),
                    "retrieved": ranking[:k],
                })
        timings = []
        for _ in range(repeats):
            for query in queries:
                t0 = perf_counter_ns()
                retrieve(query["text"])
                timings.append((perf_counter_ns() - t0) / 1e6)
        timings.sort()
        report[name] = {
            f"recall@{k}": round(score / len(queries), 6),
            "median_ms": round(median(timings), 6),
            "p95_ms": round(timings[math.ceil(0.95 * len(timings)) - 1], 6),
            "misses": misses,
        }
    return {
        "mode": "synthetic_local_baselines_not_application_benchmark",
        "documents": len(data["corpus"]),
        "queries": len(queries),
        "repeats": repeats,
        "results": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="include all individual misses")
    args = parser.parse_args()
    try:
        report = evaluate(json.loads(FIXTURE.read_text(encoding="utf-8")), args.k, args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        metric = f"recall@{args.k}"
        print(f"Synthetic local baselines: {report['documents']} docs, {report['queries']} queries")
        print(f"{'method':<14} {metric:>9} {'p50 ms':>10} {'p95 ms':>10} {'misses':>6}")
        for method, result in report["results"].items():
            print(f"{method:<14} {result[metric]:9.3f} {result['median_ms']:10.4f} "
                  f"{result['p95_ms']:10.4f} {len(result['misses']):6}")
        print("Retrieval only. Run with --json to inspect missed sources.")


if __name__ == "__main__":
    main()

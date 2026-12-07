# Retrieval benchmark

We compared the application's BM25 search with its production weighted min-max BM25 + kNN fusion on Elasticsearch 8.13.4. Both used the same top 10 BM25 candidates. Hybrid added 10 cosine kNN candidates (50 explored candidates) and used the application's weights and minimum score. Both returned up to five passages. Every synthetic document consists of one passage.

| Query group | Queries | BM25 Recall@5 | Hybrid Recall@5 | BM25 MRR@5 | Hybrid MRR@5 |
|---|---:|---:|---:|---:|---:|
| Exact ID or version | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| No-overlap paraphrase | 6 | 0.000 | 1.000 | 0.000 | 0.917 |
| Mixed | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| All | 16 | 0.625 | 1.000 | 0.625 | 0.969 |

- `PA-042 v2`: the right adapter was #1 under both methods.
- `mend bike flats`: the workshop was absent from BM25's top five and #2 with hybrid.
- `wireless setup for guests and students`: the two relevant sources swapped #1 and #2; both methods retrieved both.

The [24-document fixture and all labels](retrieval_corpus.json) were fixed before scoring. The [JSON report](retrieval_results.json) includes all ranks, model hashes and corpus hash. Recall is averaged per query, including the two-label case. The paraphrase split deliberately has no shared alphanumeric tokens with its relevant passages, so this is not an estimate of gains on naturally distributed queries. The run exercises the actual search and fusion code with local quantized MiniLM embeddings, not OpenAI embeddings or answer generation. It is not a comparison with the earlier offline hash-vector/RRF pilot.

## Reproduce

On x86-64 Linux with AVX2, Python 3.12 and Docker Compose:

```sh
python3.12 -m venv .venv-retrieval
. .venv-retrieval/bin/activate
python -m pip install -r scripts/retrieval_requirements.txt
sh scripts/retrieval_model.sh /tmp/rag-retrieval-model
docker compose -f compose.integration.yml up -d --wait elasticsearch
python -m scripts.retrieval_benchmark --model-dir /tmp/rag-retrieval-model --output /tmp/retrieval-report.json
docker compose -f compose.integration.yml down -v
```

Model artifacts are fetched once; inference runs on CPU and requires no key. Elasticsearch listens only on loopback. The runner creates and deletes its own temporary index. It does not write to the application's index or contact external model APIs.

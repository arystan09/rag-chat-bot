# SciFact retrieval benchmark

Compare the repository's existing BM25 and BM25 + kNN ranking functions on
[BEIR SciFact](https://github.com/beir-cellar/beir/wiki/Datasets-available).
This evaluates evidence retrieval, not scientific claim verification or answer quality.

## Protocol

- The BEIR archive is checked against its published MD5. Index all 5,183 abstracts
  as one document each, joining title and abstract. Score all 300 queries in the
  official test qrels (339 judgments). No parameter tuning on these queries.
- Elasticsearch 8.13.4 uses the application index mapping (one shard), merged to
  one segment before evaluation. Both methods use the same indexed text and
  application BM25 expansion. Each gets 20 lexical candidates; hybrid adds 20
  cosine kNN hits (100 explored) and uses the existing weighted fusion and score
  threshold. Both return up to 10 unique documents.
- Use the pinned, local, quantized MiniLM encoder from the synthetic benchmark
  with its 128-token cap. This is not the deployed OpenAI embedding model.
- Report macro Recall@5, nDCG@10, and paired per-query better/tied/worse counts
  for both metrics. Treat unjudged documents as nonrelevant for scoring.
- Report median and p95 wall time on loopback after 24 unmeasured warm-up
  queries, alternating which retriever is timed first. Query embeddings are
  precomputed. Timings exclude encoding, indexing, API overhead and generation;
  they are machine-specific and are not production latency.

## Reproduce

CI tests the metric calculation and continues to run the small synthetic
benchmark; the full SciFact run below is on demand.

From the repository root, on x86-64 with AVX2 and Docker Compose:

```sh
python -m pip install -r scripts/retrieval_requirements.txt
sh scripts/retrieval_model.sh /tmp/rag-retrieval-model
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -o /tmp/scifact.zip
docker compose -f compose.integration.yml up -d --wait elasticsearch
python -m scripts.retrieval_scifact --dataset /tmp/scifact.zip \
  --model-dir /tmp/rag-retrieval-model --output /tmp/scifact-results.json
docker compose -f compose.integration.yml down -v
```

## Results

Measured on AMD EPYC 9V74 80-Core Processor (x86_64, CPU). A fresh index matched both rankings for 298/300 queries and both scores for all 300. Two hybrid lists
changed only unjudged results (queries `141` and `649`). Timings below are
from the first run; repeat p95 was 6.18 ms for BM25 and 11.60 ms for hybrid.

| Metric | BM25 | Hybrid |
| --- | ---: | ---: |
| Recall@5 | 0.7243 | 0.7563 |
| nDCG@10 | 0.6610 | 0.6796 |
| Retrieval p50 | 5.40 ms | 11.23 ms |
| Retrieval p95 | 12.24 ms | 23.59 ms |

Hybrid better / tied / worse: **32 / 250 / 18**
on Recall@5, and **78 / 167 / 55** on nDCG@10.
Hybrid improved both ranking metrics on this split; compare the latency and per-query regressions before treating it as a default.

- Hybrid better, query `1`: relevant document rank (BM25 → hybrid) `31715818` >10 → 4.
- Hybrid worse, query `1041`: relevant document rank (BM25 → hybrid) `16626264` 3 → 9; `25254425` 5 → 6.

[Raw metrics and rankings](retrieval_scifact_results.json).

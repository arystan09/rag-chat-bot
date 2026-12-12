# FiQA retrieval benchmark

A held-out check of the safeguard explored on [SciFact](retrieval_scifact.md). The rule was fixed before scoring FiQA: return the top BM25 document first, then the current hybrid top 10, removing duplicates and truncating to 10. When BM25 has no match, keep the hybrid list. No production code or thresholds changed.

- [BEIR FiQA-2018](https://huggingface.co/datasets/BeIR/fiqa): full 57,638-document corpus, 648 official test queries, 1,706 relevance judgments. Preserve the archive as published, including 38 whitespace-only or empty documents (one has a test judgment). Do not use train/development labels or test results to tune the guard.
- Four methods share one fresh, single-shard Elasticsearch 8.13.4 index per run. BM25 here means the application's lexical search, including its query expansion. Candidate depth is 20 per retriever (kNN `num_candidates=100`); application fusion is unchanged.
- All vector methods use the same pinned quantized MiniLM ONNX weights, mean pooling, L2 normalization and 128-token truncation. One source document per hit; no chunking, external provider or answer generation.
- Rotate method order for each query and discard 24 retrieval warmups. Time each complete local retrieval call separately, including Elasticsearch HTTP and application fusion. Time single-query CPU embeddings separately; do not add percentiles to estimate end-to-end p95.

## Reproduce

Use Python 3.12, a CPU with AVX2, and a **disposable local** Elasticsearch node. Do not point this benchmark at a live service.

```bash
python -m pip install -r scripts/retrieval_requirements.txt
python -m unittest scripts.retrieval_fiqa_test scripts.retrieval_scifact_test
sh scripts/retrieval_model.sh /tmp/fiqa-model
curl -fL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip -o /tmp/fiqa.zip
docker compose -f compose.integration.yml up -d --wait elasticsearch
TOKENIZERS_PARALLELISM=false python -m scripts.retrieval_fiqa \
  --dataset /tmp/fiqa.zip --model-dir /tmp/fiqa-model \
  --index-workers 6 --output /tmp/fiqa-report.json
```

The measured run used the official Linux tarball on loopback with a 2 GiB JVM heap and `-XX:ActiveProcessorCount=4`. The Compose service is a convenience option; increase its heap if needed. Do not compare latencies across hosts without rerunning all four methods on the same host.

The runner validates the dataset and model hashes, prints totals, and writes query-level rankings, labels and scores to the JSON report. It deletes its uniquely named test index when finished. Metrics are retrieval relevance, not answer quality; latency depends on hardware and workload.

## Measured run (12 December 2026)

Fresh index, AMD EPYC 9V74, one local Elasticsearch node. Each p95 is the
observed nearest-rank percentile; one run, no claim about live traffic.

| Method | Recall@5 | nDCG@10 | Retrieval p95 |
| --- | ---: | ---: | ---: |
| BM25 | 0.233602 | 0.239947 | 7.174 ms |
| Dense | 0.342434 | 0.352566 | 7.613 ms |
| Hybrid | 0.359137 | 0.369793 | 14.567 ms |
| Guarded hybrid | 0.361966 | 0.339719 | 14.431 ms |

Batch-1 query embedding p95 was 5.087 ms (separate from retrieval).
Hybrid versus BM25: Recall@5 improved on 207 queries, declined on 41, and
tied on 400. The guard reduced the number of losses versus BM25 from 41
to 33, but directly versus hybrid it improved nDCG@10 on only 48 queries
and worsened it on 221 (379 tied).

A paired query bootstrap (10,000 draws; descriptive, 95%) puts guarded
minus hybrid Recall@5 at +0.002829, interval [-0.006845, +0.013246], and
nDCG@10 at -0.030074, interval [-0.042330, -0.017464]. The small recall
change is not a good trade for worse ordering. Keep the guard out of the
application. Dense-only is a useful latency/quality comparison, not a
production recommendation from one dataset.

Ten unit tests passed (five FiQA, five SciFact). The independent audit
recomputed scores and pair counts directly from test labels and verified
that all 648 stored guarded rankings implement the frozen rule. The raw
report contains document IDs and judgments, not question or document
text. No application changes, paid API calls, or CI run were made.

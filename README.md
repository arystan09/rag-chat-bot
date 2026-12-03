# RAG Chat Bot

A document question-answering prototype with FastAPI and an optional Telegram bot. It ingests documents, combines keyword and vector retrieval in Elasticsearch, and returns answers with source links so the reader can inspect the evidence.

**Python · FastAPI · Elasticsearch · PostgreSQL · OpenAI · Docker Compose**

## How it works

1. Ingest a document and store its metadata and text chunks.
2. Run Elasticsearch BM25 keyword search and dense kNN search, then combine their normalized scores. If embedding or hybrid retrieval fails, the service can fall back to keyword search.
3. Generate an answer from the retrieved context. The API response includes retrieved chunks and citations; this does not independently verify every generated claim.

`Document → chunks and embeddings → BM25 + kNN → ranked context → answer and source links`

## Run locally

Requires Git, Docker with Compose v2, and enough memory for Elasticsearch (configured for a 1 GiB JVM heap). An OpenAI key is required to exercise embedding and generation; the offline benchmark below needs neither Docker nor a key.

```sh
git clone https://github.com/arystan09/rag-chat-bot.git
cd rag-chat-bot
cp env.example .env
# Set OPENAI_API_KEY in .env to try document Q&A. Never commit it.
# Optionally set LLM_MODEL to a chat model available to that key.
docker compose up --build -d
curl -fsS http://localhost:8000/health
```

Open [the local interactive API docs](http://localhost:8000/docs). The health endpoint checks process availability, not end-to-end retrieval. Create a synthetic example and try the full flow:

```sh
sample=$(mktemp -d)
printf '%s\n' 'The campus bicycle workshop fixes punctures on Thursdays.' > "$sample/workshop.txt"
curl -fsS -F "file=@$sample/workshop.txt" http://localhost:8000/api/v1/files/upload
curl -fsS -H 'Content-Type: application/json' \
  -d '{"user_id":1,"question":"When does the bicycle workshop fix punctures?","top_k":3}' \
  http://localhost:8000/api/v1/chat/query
```

Inspect `answer`, `retrieved_chunks` and `citations`. Set `TELEGRAM_BOT_TOKEN` and optionally `TELEGRAM__ADMIN_TELEGRAM_IDS` (JSON array) in `.env` to enable the bot; leave the token blank for API-only use. Stop with `docker compose down`, which retains named volumes.

The API binds to loopback by default. This is a local development configuration, not a public deployment guide. Only upload documents you are entitled to use and share with the configured model provider. A new named volume is used for runtime documents: tracked `storage/` is not served by default. If upgrading an existing deployment, back up and review your prior storage before explicitly selecting it with `RAG_STORAGE_SOURCE`; this branch does not delete or migrate it.

## Evaluate retrieval offline

Python 3.10+ and its standard library are enough:

```sh
python3 -m evaluation.run
python3 -m evaluation.run --k 5 --json
python3 -m unittest discover -s evaluation -v
```

The [fixture](evaluation/synthetic.json) has 18 hand-authored synthetic documents and 38 separately phrased, document-labelled questions. Several questions need more than one source. The runner reports macro Recall@5, median and p95 retrieval time, and individual missed sources.

| Baseline | What it compares |
| --- | --- |
| BM25 | Word-token lexical retrieval |
| Dense hash | Cosine ranking over fixed 512-dimensional hashed character trigrams; no semantic model |
| Hybrid RRF | Reciprocal rank fusion of the two offline rankings |

This is a local baseline comparison, not a benchmark of the app's OpenAI embeddings, Elasticsearch implementation, LLM answers, or production latency. Timings exclude index construction, service calls and generation. Results from the small synthetic fixture are not generalization claims.

### Example result

One local run (Python 3.12.16; 10 timed passes after warmup):

| Baseline | Recall@5 | Median | p95 |
| --- | ---: | ---: | ---: |
| BM25 | 0.961 | 0.020 ms | 0.026 ms |
| Dense hash | 0.947 | 0.436 ms | 0.529 ms |
| Hybrid RRF | 0.961 | 0.479 ms | 0.581 ms |

Hybrid did **not** improve Recall@5 over BM25 on this fixture. All three missed the source for “Where can I get a flat tyre fixed?” The BM25 and hybrid rankings also missed the frost alert source for a two-part question that included rainfall records. Hardware and runtime affect timing; rerun locally before comparing latency.

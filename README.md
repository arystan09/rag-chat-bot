# RAG Chat Bot

A FastAPI prototype for asking questions about documents. It combines keyword and vector search in Elasticsearch and returns answers with source links. PostgreSQL stores document metadata, and a Telegram bot provides another way to query the collection.

## Demo without API keys

With Python 3.11 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m scripts.keyless_demo
```

The demo uploads two sample documents, asks when the bicycle workshop fixes punctures, and checks that the citation downloads the original file. It also checks that an unrelated question returns no sources. The real FastAPI routes run in-process with local test doubles for indexing, search, persistence, and answer generation. It does not test Elasticsearch, PostgreSQL, OpenAI, or Telegram. GitHub Actions runs the demo and the smoke tests on pushes and pull requests.

## Integration test

With the same Python environment and Docker Compose:

```sh
docker compose -f compose.integration.yml up -d --wait
python -m scripts.integration_demo
docker compose -f compose.integration.yml down -v
```

The test uses fresh PostgreSQL 17 and Elasticsearch 8 services on loopback. It runs the migrations and checks upload, persisted ownership and chunks, hybrid retrieval, citation and byte-for-byte download. It also checks the empty index. Only the embedding and answer adapters are replaced; this is not a model-quality benchmark.

## Retrieval benchmark

On 16 fixed synthetic queries against real Elasticsearch, Recall@5 was 0.625 for BM25 and 1.000 for hybrid with local MiniLM embeddings. Both ranked all six exact identifiers first; the gain came from paraphrases without shared keywords. [Results and reproduction steps](scripts/retrieval_benchmark.md).

On BEIR SciFact (300 test queries, 5,183 abstracts), Recall@5 was 0.724 for BM25 and 0.756 for hybrid; nDCG@10 was 0.661 and 0.680. See the [independent benchmark](scripts/retrieval_scifact.md) for per-query regressions and retrieval-only latency.

## Run locally

Requires Docker Compose and an OpenAI API key for embeddings and answer generation.

```sh
git clone https://github.com/arystan09/rag-chat-bot.git
cd rag-chat-bot
cp env.example .env
# Set OPENAI_API_KEY and an available LLM_MODEL in .env.
docker compose up -d --build
curl -fsS http://localhost:8000/health
```

Open [Swagger UI](http://localhost:8000/docs) to try the upload and query endpoints. For Telegram, configure `TELEGRAM_BOT_TOKEN` and replace the example admin IDs in `.env` with your own before starting the bot.

This Compose setup is for local development. Run it on a trusted network and use sample documents; model requests can include retrieved document text. The health endpoint checks that the API is up, not that retrieval or generation works end to end. The query endpoint returns HTTP 503 when search fails and no fallback can provide results, rather than reporting that the documents contain no answer.

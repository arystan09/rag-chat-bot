# RAG Chat Bot

A FastAPI prototype for asking questions about documents. It combines keyword and vector search in Elasticsearch and returns answers with source links. PostgreSQL stores document metadata, and a Telegram bot provides another way to query the collection.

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

This Compose setup is for local development. Run it on a trusted network and use sample documents; model requests can include retrieved document text. The health endpoint checks that the API is up, not that retrieval or generation works end to end.

"""Exercise the HTTP RAG flow against disposable PostgreSQL and Elasticsearch."""

from hashlib import sha256
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

from alembic import command
from alembic.config import Config
from elasticsearch.exceptions import ConnectionError
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text

INDEX = "docs_chunks"
QUESTION = "When does the bicycle workshop fix punctures?"
FILENAME = "workshop.txt"
SOURCE = "The campus bicycle workshop fixes punctures on Thursdays."
OTHER = "The campus library lends calculators on Mondays."


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def vector(value):
    # Synthetic directional vectors, not model embeddings or a quality benchmark.
    return [1.0, 0.0] if "bicycle" in value.lower() else [0.0, 1.0]


def extract_answer(gists, context, question, history):
    require(question == QUESTION and not history, "Unexpected model request")
    require(gists[0] == SOURCE and SOURCE in context, "Answer source was not retrieved first")
    return gists[0], 0, 0


def observe_results(search, output):
    def observed(*args, **kwargs):
        hits = search(*args, **kwargs)
        output.append(hits)
        return hits

    return observed


def run(storage):
    # Bind this script to its own disposable services and prevent external AI/bot calls.
    os.environ.update({
        "DATABASE__HOST": "127.0.0.1",
        "DATABASE__PORT": "55432",
        "DATABASE__NAME": "rag_integration",
        "DATABASE__USER": "rag_integration",
        "DATABASE__PASSWORD": "rag_integration",
        "ELASTICSEARCH__HOST": "127.0.0.1",
        "ELASTICSEARCH__PORT": "59200",
        "ELASTICSEARCH__INDEX_NAME": INDEX,
        "ELASTICSEARCH__USERNAME": "",
        "ELASTICSEARCH__PASSWORD": "",
        "AI__OPENAI_API_KEY": "",
        "OPENAI_API_KEY": "",
        "AI__EMBEDDING_MODEL": "text-embedding-3-small",
        "AI__EMBEDDING_DIMENSIONS": "2",
        "AI__LLM_MODEL": "integration-extractive",
        "TELEGRAM_BOT_TOKEN": "",
        "TELEGRAM__BOT_TOKEN": "",
        "STORAGE__UPLOAD_DIR": storage,
        "STORAGE__BASE_URL": "http://testserver",
        "APP_BASE_URL": "http://testserver",
    })

    from app.api import chat
    from app.db.models import Chunk, Document, User
    from app.db.session import SessionLocal, engine
    from app.ingestion import embeddings
    from app.main import create_app
    from app.vector.elasticsearch import search
    from app.vector.elasticsearch.client import close_es, get_es

    es = get_es()
    try:
        version = es.info()["version"]["number"]
        require(version.split(".")[0] == "8", f"Expected Elasticsearch 8, got {version}")
        require(not es.indices.exists(index=INDEX), "Run against a fresh Elasticsearch instance")
        with engine.connect() as conn:
            require(conn.execute(text("SHOW server_version_num")).scalar_one().startswith("17"),
                    "Expected PostgreSQL 17")
            require(not inspect(conn).get_table_names(), "Run against a fresh PostgreSQL database")
        command.upgrade(Config("alembic.ini"), "head")

        with SessionLocal() as db:
            user = User(telegram_id="10000001")
            db.add(user)
            db.flush()
            user_id = user.id
            db.commit()

        knn_hits, bm25_hits = [], []
        with (
            patch.object(embeddings, "_embed_with_openai",
                         side_effect=lambda values: [vector(v) for v in values]) as embed,
            patch.object(chat, "call_llm", side_effect=extract_answer) as answer,
            patch.object(search, "perform_knn_search",
                         side_effect=observe_results(search.perform_knn_search, knn_hits)) as knn,
            patch.object(search, "perform_bm25_search",
                         side_effect=observe_results(search.perform_bm25_search, bm25_hits)) as bm25,
            patch.object(es, "ping", side_effect=AssertionError("Unexpected preflight ping")) as ping,
            patch.object(es, "close", wraps=es.close) as close,
            TestClient(create_app()) as client,
        ):
            require(es.count(index=INDEX)["count"] == 0, "Startup index is not empty")

            def ask():
                response = client.post("/api/v1/chat/query", json={"user_id": user_id, "question": QUESTION})
                response.raise_for_status()
                return response.json()

            empty = ask()
            require(empty["answer"] == "В документах этого нет.", "Wrong empty-index response")
            require(not empty["citations"] and not empty["retrieved_chunks"], "Empty index returned sources")
            require(answer.call_count == 0, "Empty index reached answer generation")

            originals = {FILENAME: (SOURCE + "\r\n").encode(), "library.txt": (OTHER + "\n").encode()}
            ids = {}
            for filename, original in originals.items():
                response = client.post(
                    "/api/v1/files/upload", params={"user_id": user_id},
                    files={"file": (filename, original, "text/plain")},
                )
                response.raise_for_status()
                data = response.json()
                require(data["filename"] == filename, f"Unexpected upload result: {data}")
                ids[filename] = data["doc_id"]

            es.indices.refresh(index=INDEX)
            for filename, doc_id in ids.items():
                original = originals[filename]
                with SessionLocal() as db:
                    doc = db.get(Document, int(doc_id))
                    require(doc is not None and doc.owner_user_id == user_id, "Wrong/missing document owner")
                    require(doc.filename == filename and doc.sha256 == sha256(original).hexdigest(),
                            "Wrong persisted metadata")
                    chunks = db.scalars(select(Chunk).where(Chunk.document_id == doc.id)).all()
                    require(len(chunks) == 1, "Expected one persisted chunk for the synthetic document")
                    chunk_id = chunks[0].chunk_id

                hits = es.search(index=INDEX, query={"term": {"doc_id": doc_id}})["hits"]["hits"]
                require(len(hits) == 1, f"Expected one searchable Elasticsearch chunk for {filename}")
                indexed = hits[0]["_source"]
                require(indexed["filename"] == filename and indexed["chunk_id"] == chunk_id,
                        "PostgreSQL and Elasticsearch disagree about the chunk")
                require(indexed["text"] == original.decode().strip(), "Wrong indexed text")
                require(indexed["embedding"] == vector(indexed["text"]), "Wrong indexed vector")

            knn.reset_mock()
            bm25.reset_mock()
            knn_hits.clear()
            bm25_hits.clear()
            result = ask()
            require(knn.call_count == bm25.call_count == 1, "Expected both kNN and BM25 in the HTTP query")
            require(knn.call_args.args[0] == vector(QUESTION), "Wrong search vector")
            for name, result_sets in (("kNN", knn_hits), ("BM25", bm25_hits)):
                require(result_sets and any(hit["doc_id"] == ids[FILENAME] for hit in result_sets[0]),
                        f"{name} did not retrieve the expected source")
            require(embed.call_count == 4 and answer.call_count == 1, "Unexpected model adapter calls")
            require(result["answer"] == SOURCE, "Wrong answer")
            require(len(result["citations"]) == 1, "Expected one citation")
            citation = result["citations"][0]
            doc_id = ids[FILENAME]
            require(citation["doc_id"] == doc_id and citation["filename"] == FILENAME
                    and citation["snippet"] == SOURCE, "Wrong citation")
            require(result["retrieved_chunks"][0]["doc_id"] == doc_id, "Wrong top-ranked document")
            url = urlsplit(citation["url"])
            require((url.scheme, url.netloc, url.path) ==
                    ("http", "testserver", f"/api/v1/docs/{doc_id}/download"), "Unexpected citation URL")
            download = client.get(url.path)
            download.raise_for_status()
            require(download.content == originals[FILENAME], "Download bytes differ from upload")

            with patch.object(embeddings, "embed_text", return_value=[]):
                fallback = ask()
                require(fallback["answer"] == SOURCE, "Keyword fallback lost the answer")
                require(fallback["retrieved_chunks"][0]["url"] == citation["url"]
                        and fallback["citations"][0]["url"] == citation["url"],
                        "Keyword fallback lost the indexed source URL")

            answers_before_failure = answer.call_count
            with patch.object(es, "search", side_effect=ConnectionError("simulated outage")):
                unavailable = client.post(
                    "/api/v1/chat/query", json={"user_id": user_id, "question": QUESTION},
                )
                require(unavailable.status_code == 503, "Search outage returned a false empty result")
            require(answer.call_count == answers_before_failure, "Search outage reached answer generation")
            require(ask()["answer"] == SOURCE, "Search did not recover after the simulated outage")

            require(get_es() is es, "HTTP flow replaced the shared Elasticsearch client")
            ping.assert_not_called()

        close.assert_called_once_with()
        return {
            "postgresql_documents": len(ids),
            "elasticsearch_version": version,
            "elasticsearch_chunks": len(ids),
            "empty_index_without_sources": True,
            "hybrid_search_citation": FILENAME,
            "keyword_fallback_preserves_source": True,
            "simulated_search_outage_returns_503_and_recovers": True,
            "downloaded_source_matches_upload": True,
            "model_calls": "Deterministic local test doubles; no OpenAI or Telegram",
        }
    finally:
        close_es()
        engine.dispose()


if __name__ == "__main__":
    with TemporaryDirectory(prefix="rag-integration-") as directory:
        print(json.dumps(run(directory), indent=2))

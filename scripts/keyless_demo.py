"""Run the real API against two synthetic documents and local test doubles."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient


SAMPLES = {
    "workshop.txt": "The campus bicycle workshop fixes punctures on Thursdays.",
    "library.txt": "The campus library lends calculators on Mondays.",
}
QUESTION = "When does the bicycle workshop fix punctures?"
NO_MATCH = "What is the observatory telescope aperture?"


def words(value):
    return set(re.findall(r"[^\W_]+", value.casefold()))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def demo(directory):
    # Set the upload directory before importing the app (it mounts it on import).
    with patch.dict("os.environ", {"STORAGE__UPLOAD_DIR": str(directory)}):
        from app import main
        from app.api import chat, files
        from app.core.settings import TelegramSettings
        from app.db.models import Document

    documents = {}

    def index_document(content, filename, _user_id):
        doc_id = str(uuid4())
        path = directory / doc_id
        path.write_bytes(content)
        url = f"/api/v1/docs/{doc_id}/download"
        documents[doc_id] = SimpleNamespace(
            filename=filename, storage_path=str(path), mime="text/plain",
            url=url, public_url=url, text=content.decode("utf-8"),
        )
        return doc_id, filename

    def search(question, limit):
        query_words = words(question)
        hits = []
        for chunk_id, (doc_id, doc) in enumerate(documents.items(), 1):
            overlap = len(query_words & words(doc.text))
            if overlap >= 2:
                hits.append({
                    "chunk_id": chunk_id, "doc_id": doc_id,
                    "filename": doc.filename, "url": doc.url, "text": doc.text,
                    "score": overlap / len(query_words), "has_image": False, "image_urls": [],
                })
        return sorted(hits, key=lambda hit: -hit["score"])[:limit]

    def answer(gists, context, _question, _history):
        snippet = gists[0].rstrip(".") + "."
        require(snippet in context, "Answer must be an extract from retrieved context")
        return snippet, 0, 0

    def session():
        db = MagicMock()

        def query(model):
            if model is not Document:
                return SimpleNamespace(filter=lambda *_: SimpleNamespace(first=lambda: None))
            return SimpleNamespace(
                filter=lambda predicate: SimpleNamespace(
                    first=lambda: documents.get(predicate.right.value)
                )
            )

        db.query.side_effect = query
        return db

    with (
        patch.object(main.settings.storage, "upload_dir", str(directory)),
        patch.object(main.settings, "telegram", TelegramSettings.model_construct(bot_token="")),
        patch.object(main, "check_db_connection", return_value=True),
        patch.object(main, "check_es_connection", return_value=True),
        patch.object(main, "ensure_index", return_value=True),
        patch.object(main, "stop_bot", new_callable=AsyncMock),
        patch.object(files, "index_document", side_effect=index_document),
        patch.object(files, "SessionLocal", side_effect=session),
        patch.object(chat, "SessionLocal", side_effect=session),
        patch.object(chat, "hybrid_search", side_effect=search),
        patch.object(chat, "call_llm", side_effect=answer) as answer_adapter,
        TestClient(main.create_app()) as client,
    ):
        for filename, sample in SAMPLES.items():
            upload = client.post(
                "/api/v1/files/upload", params={"user_id": 42},
                files={"file": (filename, sample.encode(), "text/plain")},
            )
            upload.raise_for_status()

        def ask(question):
            response = client.post("/api/v1/chat/query", json={"user_id": 42, "question": question})
            response.raise_for_status()
            return response.json()

        result = ask(QUESTION)
        expected = SAMPLES["workshop.txt"]
        require(result["answer"] == expected, "Wrong answer")
        require(len(result["citations"]) == 1, "Expected exactly one citation")
        source = result["citations"][0]
        require(source["filename"] == "workshop.txt" and source["snippet"] == expected, "Wrong source")
        download = client.get(source["url"])
        download.raise_for_status()
        require(download.content == expected.encode(), "Citation did not download the original bytes")

        empty = ask(NO_MATCH)
        require(not empty["citations"] and not empty["retrieved_chunks"], "No-match query returned sources")
        require(answer_adapter.call_count == 1, "No-match query reached the answer adapter")

        return {
            "mode": "Offline demo: synthetic documents, in-memory retrieval and extractive answers",
            "question": QUESTION,
            "answer": result["answer"],
            "source": source["filename"],
            "downloaded_source_matches_upload": True,
            "irrelevant_question_has_no_sources": True,
        }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="rag-keyless-") as directory:
        print(json.dumps(demo(Path(directory)), indent=2))

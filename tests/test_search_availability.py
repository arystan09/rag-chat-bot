"""Exercise retrieval degradation through the FastAPI query endpoint."""

import unittest
from unittest.mock import Mock, patch

from elasticsearch.exceptions import ConnectionError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import chat
from app.ingestion import embeddings
from app.vector.elasticsearch import search

SOURCE_URL = "/api/v1/docs/12/download"
HITS = {
    "hits": {"hits": [{"_score": 2.0, "_source": {
        "chunk_id": 1,
        "doc_id": "12",
        "filename": "workshop.txt",
        "text": "The bicycle workshop repairs punctures on Thursdays.",
        "url": SOURCE_URL,
    }}]},
}
EMPTY = {"hits": {"hits": []}}


class SearchAvailabilityTest(unittest.TestCase):
    def ask(self, responses, vector=(1.0, 0.0)):
        app = FastAPI()
        app.include_router(chat.router)
        es = Mock()
        es.search.side_effect = responses
        db = Mock()
        db.query.return_value.filter.return_value.first.return_value = Mock(
            id=1, public_url="/uploads/12", url="/legacy/12",
        )
        with (
            patch.object(embeddings, "embed_text", return_value=list(vector)),
            patch.object(search, "get_es", return_value=es),
            patch.object(chat, "SessionLocal", return_value=db),
            patch.object(chat, "call_llm", return_value=("On Thursdays.", 0, 0)) as answer,
            TestClient(app) as client,
        ):
            response = client.post("/api/v1/chat/query", json={"user_id": 1, "question": "Punctures?"})
        return response, answer, es.search

    def assert_unavailable(self, response, answer):
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json(), {"detail": "Document search temporarily unavailable"})
        answer.assert_not_called()

    def assert_cited(self, response, answer):
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["answer"], "On Thursdays.")
        self.assertEqual(data["retrieved_chunks"][0]["url"], SOURCE_URL)
        self.assertEqual(data["citations"][0]["url"], SOURCE_URL)
        answer.assert_called_once()

    def test_total_search_outage_is_not_reported_as_an_empty_corpus(self):
        response, answer, es_search = self.ask([ConnectionError("unavailable")] * 2)
        self.assert_unavailable(response, answer)
        self.assertEqual(es_search.call_count, 2)

    def test_missing_embeddings_and_failed_keyword_search_return_503(self):
        response, answer, es_search = self.ask([ConnectionError("unavailable")], vector=())
        self.assert_unavailable(response, answer)
        es_search.assert_called_once()

    def test_successful_empty_search_still_returns_no_sources(self):
        response, answer, _ = self.ask([EMPTY, EMPTY])
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["answer"], "В документах этого нет.")
        self.assertEqual(data["citations"], [])
        answer.assert_not_called()

    def test_embedding_fallback_retains_citation_url(self):
        response, answer, es_search = self.ask([HITS], vector=())
        self.assert_cited(response, answer)
        es_search.assert_called_once()

    def test_one_failed_path_can_still_answer_from_the_other(self):
        for responses in ([ConnectionError("unavailable"), HITS], [HITS, ConnectionError("unavailable")]):
            with self.subTest(responses=responses):
                response, answer, _ = self.ask(responses)
                self.assert_cited(response, answer)

    def test_partial_failure_without_hits_does_not_claim_no_documents(self):
        response, answer, _ = self.ask([EMPTY, ConnectionError("unavailable")])
        self.assert_unavailable(response, answer)


if __name__ == "__main__":
    unittest.main()

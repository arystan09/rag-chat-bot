"""Exercise provider failures through the chat HTTP endpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import APITimeoutError

from app.api import chat

SOURCE_URL = "/api/v1/docs/12/download"
HITS = [{
    "chunk_id": 1,
    "doc_id": "12",
    "filename": "workshop.txt",
    "text": "The workshop repairs punctures on Thursdays.",
    "url": SOURCE_URL,
    "score": 1.0,
    "has_image": False,
    "image_urls": [],
}]


def completion(content, *, finish_reason="stop", usage=True):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=17, completion_tokens=8) if usage else None,
    )


class GenerationAvailabilityTest(unittest.TestCase):
    def ask(self, result=None, *, key="test-key", hits=HITS, side_effect=None):
        app = FastAPI()
        app.include_router(chat.router)
        db = Mock()
        db.query.return_value.filter.return_value.first.return_value = Mock(
            id=1, public_url="/uploads/12", url="/legacy/12",
        )
        provider = Mock()
        provider.return_value.chat.completions.create.configure_mock(
            return_value=result, side_effect=side_effect,
        )
        with (
            patch.object(chat.settings.ai, "openai_api_key", key),
            patch.object(chat, "hybrid_search", return_value=hits),
            patch.object(chat, "SessionLocal", return_value=db) as session,
            patch("openai.OpenAI", provider),
            TestClient(app) as client,
        ):
            response = client.post("/api/v1/chat/query", json={"user_id": 1, "question": "Punctures?"})
        return response, session, db, provider

    def assert_failure(self, result=None, *, code, detail, **kwargs):
        response, session, db, provider = self.ask(result, **kwargs)
        self.assertEqual(response.status_code, code, response.text)
        self.assertEqual(response.json(), {"detail": detail})
        session.assert_not_called()
        db.add.assert_not_called()
        db.commit.assert_not_called()
        return provider

    def test_unconfigured_provider_does_not_write_an_answer(self):
        provider = self.assert_failure(
            key="", code=503, detail="Answer generation temporarily unavailable",
        )
        provider.assert_not_called()

    def test_provider_timeout_does_not_write_an_answer(self):
        self.assert_failure(
            code=503, detail="Answer generation temporarily unavailable",
            side_effect=APITimeoutError(request=httpx.Request("POST", "https://example.test")),
        )

    def test_unusable_completions_do_not_write_answers(self):
        for response in (
            completion("plain error text"),
            completion('{"other":"field"}'),
            completion('{"answer":"   "}'),
            completion('{"answer":123}'),
            completion('{"answer":"truncated"}', finish_reason="length"),
            completion(None),
            SimpleNamespace(choices=[], usage=None),
        ):
            with self.subTest(response=response):
                self.assert_failure(code=502, detail="Answer provider returned an unusable response", result=response)

    def test_valid_response_keeps_citation_and_history(self):
        response, _, db, _ = self.ask(completion('```json\n{"answer":"On Thursdays."}\n```'))
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["answer"], "On Thursdays.")
        self.assertEqual(data["citations"][0]["url"], SOURCE_URL)
        self.assertEqual((data["token_in"], data["token_out"]), (17, 8))
        db.add.assert_called_once()
        self.assertEqual(db.add.call_args.args[0].answer, "On Thursdays.")
        db.commit.assert_called_once()

    def test_successful_empty_retrieval_does_not_need_a_provider(self):
        response, session, _, provider = self.ask(key="", hits=[])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "В документах этого нет.")
        self.assertEqual(response.json()["citations"], [])
        provider.assert_not_called()
        session.assert_not_called()

"""Blocking chat dependencies must not stall HTTP liveness checks."""
import asyncio
import threading
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from app.api import chat, health
from app.ingestion import embeddings


class ChatConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def assert_liveness_during_dependency(self, module, name, result, method, path, **kwargs):
        app = FastAPI()
        app.include_router(chat.router)
        app.include_router(health.router)
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def slow_dependency(*args, **kwargs):
            started.set()
            # A bounded guard ensures the regression also terminates on the
            # old implementation, where this blocks the event loop.
            release.wait(timeout=5)
            finished.set()
            return result

        transport = httpx.ASGITransport(app=app)
        with patch.object(module, name, side_effect=slow_dependency):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                pending = asyncio.create_task(client.request(method, path, **kwargs))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 3))
                    response = await client.get("/health")
                    self.assertEqual(response.status_code, 200)
                    self.assertFalse(finished.is_set(),
                                     "liveness request waited for a blocking dependency")
                finally:
                    release.set()
                    dependency_response = await pending
                self.assertEqual(dependency_response.status_code, 200)
                return dependency_response.json()

    async def test_health_remains_responsive_during_retrieval(self):
        result = await self.assert_liveness_during_dependency(
            chat, "hybrid_search", [], "POST", "/api/v1/chat/query",
            json={"user_id": 1, "question": "Question?"},
        )
        self.assertEqual(result["retrieved_chunks"], [])

    async def test_health_remains_responsive_during_provider_probe(self):
        result = await self.assert_liveness_during_dependency(
            embeddings, "test_openai_connection", {"status": "ok"},
            "GET", "/api/v1/chat/health/openai",
        )
        self.assertEqual(result["status"], "ok")

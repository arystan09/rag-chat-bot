"""Regression tests for Elasticsearch client reuse without a network preflight."""
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import AsyncMock, Mock, patch

from elasticsearch.exceptions import ConnectionError
from fastapi.testclient import TestClient

from app.vector.elasticsearch import client as es


class ElasticsearchClientTest(unittest.TestCase):
    def setUp(self):
        es.close_es()
        constructor = patch.object(es, "Elasticsearch")
        self.factory = constructor.start()
        self.addCleanup(constructor.stop)
        self.addCleanup(es.close_es)

    def test_concurrent_callers_share_one_pool_and_never_ping(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            clients = list(executor.map(lambda _: es.get_es(), range(32)))

        self.assertTrue(all(client is clients[0] for client in clients))
        self.assertIs(es.get_es_client(), clients[0])
        self.factory.assert_called_once()
        clients[0].ping.assert_not_called()
        clients[0].info.assert_not_called()

    def test_startup_check_recovers_after_transient_failure_without_a_new_pool(self):
        client = es.get_es()
        client.info.side_effect = [
            ConnectionError("test connection unavailable"),
            {"version": {"number": "8.13.4"}},
        ]

        self.assertFalse(es.check_es_connection())
        self.assertTrue(es.check_es_connection())
        self.factory.assert_called_once()
        client.ping.assert_not_called()

    def test_close_is_idempotent_and_next_lookup_builds_a_new_pool(self):
        self.factory.side_effect = [Mock(), Mock()]
        first = es.get_es()
        es.close_es()
        es.close_es()

        first.close.assert_called_once_with()
        self.assertIsNot(es.get_es(), first)
        self.assertEqual(self.factory.call_count, 2)

    def test_fastapi_shutdown_releases_the_startup_pool(self):
        from app import main

        pool = self.factory.return_value
        pool.info.return_value = {"version": {"number": "8.13.4"}}
        with (
            patch.object(main.settings.telegram, "bot_token", ""),
            patch.object(main, "check_db_connection", return_value=True),
            patch.object(main, "ensure_index", return_value=True),
            patch.object(main, "stop_bot", new_callable=AsyncMock),
            TestClient(main.create_app()) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertIs(es.get_es(), pool)
            pool.close.assert_not_called()

        pool.info.assert_called_once_with()
        pool.ping.assert_not_called()
        pool.close.assert_called_once_with()

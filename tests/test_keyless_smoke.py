"""Keyless smoke tests for configuration and the real FastAPI routes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.core.settings import Settings, TelegramSettings, settings


class ConfigTest(unittest.TestCase):
    def test_compose_telegram_env_contract(self):
        with patch.dict(
            "os.environ",
            {
                "TELEGRAM_BOT_TOKEN": "test-bot-token-not-used",
                "TELEGRAM__ADMIN_TELEGRAM_IDS": '["42"]',
                "TELEGRAM__ALLOWED_USER_IDS": "[42,43]",
            },
            clear=True,
        ):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.telegram.bot_token, "test-bot-token-not-used")
        self.assertEqual(settings.telegram.admin_telegram_ids, ["42"])
        self.assertEqual(settings.telegram.allowed_user_ids, [42, 43])

    def test_local_compose_uses_the_supported_config_names(self):
        compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
        self.assertIn('127.0.0.1:8000:8000', compose)
        self.assertIn('TELEGRAM_BOT_TOKEN=${TELEGRAM_BOT_TOKEN:-}', compose)
        self.assertNotIn('TELEGRAM__BOT_TOKEN=', compose)
        self.assertIn('TELEGRAM__ADMIN_TELEGRAM_IDS=${TELEGRAM__ADMIN_TELEGRAM_IDS:-[]}', compose)
        self.assertIn('TELEGRAM__ALLOWED_USER_IDS=${TELEGRAM__ALLOWED_USER_IDS:-[]}', compose)

    def test_empty_bot_token_keeps_api_only_configuration(self):
        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": ""}, clear=True):
            self.assertEqual(Settings(_env_file=None).telegram.bot_token, "")


class ApiSmokeTest(unittest.TestCase):
    def test_uploaded_bytes_are_grounded_and_downloadable_without_services(self):
        filename = "workshop.txt"
        corpus = b"The campus bicycle workshop fixes punctures on Thursdays."
        question = "When does the bicycle workshop fix punctures?"
        document_id = "synthetic-workshop"
        citation_path = f"/api/v1/docs/{document_id}/download"
        db_password = "test-database-password-must-not-be-logged"

        with TemporaryDirectory() as directory:
            storage = str(Path(directory) / "uploads")
            with patch.object(settings.storage, "upload_dir", storage):
                from app import main

            self.assertTrue(Path(storage).is_dir())
            from app.api import chat, files
            from app.db.models import Document

            documents = {}

            def index_document(content, name, user):
                self.assertEqual((content, name, user), (corpus, filename, 42))
                path = Path(storage) / filename
                path.write_bytes(content)
                documents[document_id] = SimpleNamespace(
                    filename=name,
                    storage_path=str(path),
                    mime="text/plain",
                    public_url=citation_path,
                    url=citation_path,
                    text=content.decode("utf-8"),
                )
                return document_id, name

            def retrieve(text, limit):
                self.assertEqual(text, question)
                self.assertGreaterEqual(limit, 1)
                doc = documents[document_id]
                return [{
                    "chunk_id": 1,
                    "doc_id": document_id,
                    "filename": doc.filename,
                    "url": citation_path,
                    "text": doc.text,
                    "score": 0.9,
                    "has_image": False,
                    "image_urls": [],
                }]

            def generate(gists, context, text, history):
                self.assertEqual(text, question)
                self.assertEqual(history, [])
                self.assertIn(corpus.decode("utf-8"), context)
                self.assertIn("Thursdays", gists[0])
                return "The workshop fixes punctures on Thursdays.", 0, 0

            def db_session():
                session = MagicMock()
                session.query.side_effect = lambda model: SimpleNamespace(
                    filter=lambda *_: SimpleNamespace(
                        first=lambda: documents.get(document_id) if model is Document else None
                    )
                )
                return session

            log = []
            log_sink = main.logger.add(lambda msg: log.append(str(msg)))
            try:
                with (
                    patch.object(main.settings.storage, "upload_dir", storage),
                    patch.object(main.settings.database, "password", db_password),
                    patch.object(main.settings, "telegram", TelegramSettings.model_construct(bot_token="")),
                    patch.object(main, "check_db_connection", return_value=True),
                    patch.object(main, "check_es_connection", return_value=True),
                    patch.object(main, "ensure_index", return_value=True),
                    patch.object(main, "start_bot", new_callable=AsyncMock) as smoke_bot_start,
                    patch.object(main, "stop_bot", new_callable=AsyncMock),
                    patch.object(files, "index_document", side_effect=index_document),
                    patch.object(files, "SessionLocal", side_effect=db_session),
                    patch.object(chat, "SessionLocal", side_effect=db_session),
                    patch.object(chat, "hybrid_search", side_effect=retrieve),
                    patch.object(chat, "call_llm", side_effect=generate),
                    TestClient(main.create_app()) as client,
                ):
                    self.assertEqual(client.get("/health").status_code, 200)
                    upload = client.post(
                        "/api/v1/files/upload",
                        params={"user_id": 42},
                        files={"file": (filename, corpus, "text/plain")},
                    )
                    self.assertEqual(upload.status_code, 200, upload.text)
                    self.assertEqual(upload.json()["doc_id"], document_id)
                    response = client.post(
                        "/api/v1/chat/query",
                        json={"user_id": 42, "question": question, "top_k": 3},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertIn("Thursdays", result["answer"])
                    self.assertEqual(result["retrieved_chunks"][0]["doc_id"], document_id)
                    self.assertEqual(result["citations"][0]["doc_id"], document_id)
                    self.assertEqual(result["citations"][0]["url"], citation_path)
                    downloaded = client.get(result["citations"][0]["url"])
                    self.assertEqual(downloaded.status_code, 200)
                    self.assertEqual(downloaded.content, corpus)
                smoke_bot_start.assert_not_awaited()
            finally:
                main.logger.remove(log_sink)
            self.assertIn("Database host:", "".join(log))
            self.assertNotIn(db_password, "".join(log))


class TelegramHandlerTest(unittest.IsolatedAsyncioTestCase):
    async def test_ask_and_text_format_present_missing_and_absent_citations(self):
        from app.bot import handlers

        for callback, text in ((handlers.ask_command, "/ask When?"), (handlers.text_message, "When?")):
            for citations, expected in (
                ([{"filename": "notes.txt", "url": "https://example.invalid/source"}], "https://example.invalid/source"),
                ([{"filename": "notes.txt", "public_url": "doc_id:example"}], "url отсутствует"),
                ([], None),
            ):
                with self.subTest(callback=callback.__name__, citations=citations):
                    message = SimpleNamespace(
                        from_user=SimpleNamespace(id=42),
                        chat=SimpleNamespace(id=5),
                        bot=SimpleNamespace(send_chat_action=AsyncMock()),
                        text=text,
                        reply=AsyncMock(),
                    )
                    with (
                        patch.object(handlers, "get_or_create_user", new=AsyncMock(return_value=SimpleNamespace(id=42))),
                        patch.object(handlers, "get_user_conversation_id", return_value="offline-conversation"),
                        patch.object(
                            handlers,
                            "call_rag_api",
                            new=AsyncMock(return_value={"answer": "Thursday.", "citations": citations}),
                        ),
                    ):
                        await callback(message)
                    message.reply.assert_awaited_once()
                    reply = message.reply.await_args.args[0]
                    self.assertIn("Thursday.", reply)
                    if expected:
                        self.assertIn(expected, reply)
                    else:
                        self.assertNotIn("Источники:", reply)


if __name__ == "__main__":
    unittest.main()

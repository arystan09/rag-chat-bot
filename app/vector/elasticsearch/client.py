"""Process-local Elasticsearch connection pool."""
from threading import Lock

from elasticsearch import Elasticsearch
from loguru import logger

from app.core.settings import settings

_client: Elasticsearch | None = None
_client_lock = Lock()


def get_es() -> Elasticsearch:
    """Return the shared client; network checks belong to startup, not retrieval."""
    global _client
    with _client_lock:
        if _client is None:
            config = {
                "hosts": [settings.elasticsearch.url],
                "request_timeout": 30,
                "max_retries": 3,
                "retry_on_timeout": True,
                "verify_certs": False,
                "ssl_show_warn": False,
                "headers": {
                    "Accept": "application/vnd.elasticsearch+json; compatible-with=8"
                },
            }
            if settings.elasticsearch.username and settings.elasticsearch.password:
                config["basic_auth"] = (
                    settings.elasticsearch.username,
                    settings.elasticsearch.password,
                )
            _client = Elasticsearch(**config)
        return _client


def close_es() -> None:
    """Release the pool on shutdown, after the application stops serving requests."""
    global _client
    with _client_lock:
        client, _client = _client, None
        if client is not None:
            client.close()


def check_es_connection() -> bool:
    """Verify startup connectivity with an actual Elasticsearch request."""
    try:
        info = get_es().info()
        logger.info(f"Elasticsearch version: {info['version']['number']}")
        return True
    except Exception as e:
        logger.error(f"Elasticsearch connection check failed: {e}")
        return False


def get_es_client() -> Elasticsearch:
    """Backward-compatible alias for the shared client."""
    return get_es()

"""create_db_engine: pool class, pool sizes and statement cache come from env."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy.pool import NullPool, QueuePool

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.infrastructure.db as db  # noqa: E402

URL = "postgresql+asyncpg://user:pass@localhost:5432/husc"


@pytest.fixture
def spy_engine(monkeypatch):
    """Wrap the real create_async_engine so the kwargs passed by create_db_engine are visible."""
    calls: list[dict] = []
    real = db.create_async_engine

    def spy(url, **kwargs):
        calls.append(kwargs)
        return real(url, **kwargs)

    monkeypatch.setattr(db, "create_async_engine", spy)
    monkeypatch.delenv("DB_STATEMENT_CACHE_SIZE", raising=False)
    monkeypatch.delenv("DB_POOL_SIZE", raising=False)
    return calls


def test_default_env_uses_bounded_queue_pool(spy_engine):
    engine = db.create_db_engine(URL)
    assert isinstance(engine.pool, QueuePool)
    assert engine.pool.size() == 5
    kwargs = spy_engine[-1]
    assert kwargs["pool_size"] == 5
    assert kwargs["max_overflow"] == 5
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_recycle"] == 300
    assert kwargs["pool_timeout"] == 3
    assert "poolclass" not in kwargs
    assert "connect_args" not in kwargs


def test_db_pool_size_env_overrides_size(monkeypatch, spy_engine):
    monkeypatch.setenv("DB_POOL_SIZE", "7")
    engine = db.create_db_engine(URL)
    assert isinstance(engine.pool, QueuePool)
    assert engine.pool.size() == 7
    assert spy_engine[-1]["pool_size"] == 7


def test_db_pool_size_zero_keeps_null_pool(monkeypatch, spy_engine):
    monkeypatch.setenv("DB_POOL_SIZE", "0")
    engine = db.create_db_engine(URL)
    assert isinstance(engine.pool, NullPool)
    assert spy_engine[-1]["poolclass"] is NullPool
    assert "pool_size" not in spy_engine[-1]


def test_statement_cache_size_env_is_passed_to_asyncpg(monkeypatch, spy_engine):
    monkeypatch.setenv("DB_STATEMENT_CACHE_SIZE", "0")
    db.create_db_engine(URL)
    assert spy_engine[-1]["connect_args"] == {"statement_cache_size": 0}


def test_statement_cache_size_unset_leaves_driver_default(spy_engine):
    db.create_db_engine(URL)
    assert "connect_args" not in spy_engine[-1]

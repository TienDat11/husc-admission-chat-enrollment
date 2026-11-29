"""Upload isolation: a teacher upload must never block or slow student chat."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from starlette.datastructures import UploadFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.routers import admin_document_upload as upload_module  # noqa: E402
from src.routers.admin import router as admin_router  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from src.services.source_document_service import UploadParseFailed  # noqa: E402

HEADERS = {"X-Admin-Token": "tok-admin"}
URL = "/admin/source-documents/upload"


class _StubService:
    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.calls = 0
        self.thread_names: list[str] = []
        self.received: list[int] = []

    def upload_document(self, raw, filename, **kwargs):
        self.calls += 1
        self.thread_names.append(threading.current_thread().name)
        self.received.append(len(raw))
        time.sleep(self.delay)
        if self.fail:
            raise UploadParseFailed("boom")
        return SimpleNamespace(
            document_id="uploads/x.pdf", sha256="a" * 64, kind="pdf", page_count=1,
            chars_per_page=100.0, scan_pages=[], pii_detected=False, table_count=0,
            draft_record_ids=[], warnings=[],
        )


@pytest.fixture
def stub_env(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "ADMIN_IDENTITIES",
        json.dumps([{"token": "tok-admin", "actor_id": "cb.quan-tri", "role": "admin"}]),
    )
    monkeypatch.setenv("ADMIN_API_TOKEN", "shared-ops-token")
    monkeypatch.setattr(upload_module.tempfile, "tempdir", str(tmp_path))
    upload_module._active_parses = 0

    def install(service):
        monkeypatch.setattr(upload_module, "_writable_service", lambda request: service)
        app = FastAPI()
        app.include_router(admin_router)
        return app

    return install


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def _post(client, content=b"%PDF-1.4 hello"):
    return client.post(URL, files={"file": ("a.pdf", content)}, headers=HEADERS)


def test_slow_parse_does_not_stall_event_loop(stub_env):
    service = _StubService(delay=1.5)
    app = stub_env(service)

    async def run():
        gaps: list[float] = []
        stop = asyncio.Event()

        async def ticker():
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last - 0.01)
                last = now

        async with _client(app) as client:
            task = asyncio.create_task(ticker())
            response = await _post(client)
            stop.set()
            await task
        return response, max(gaps)

    response, worst = asyncio.run(run())
    assert response.status_code == 202, response.text
    assert worst < 0.05, f"event loop lagged {worst:.3f}s"
    assert service.thread_names and all(n.startswith("io") for n in service.thread_names)


def test_second_simultaneous_upload_gets_429_fast(stub_env, monkeypatch):
    monkeypatch.delenv("PARSE_MAX_CONCURRENT", raising=False)
    service = _StubService(delay=1.0)
    app = stub_env(service)

    async def run():
        async with _client(app) as client:
            first = asyncio.create_task(_post(client))
            await asyncio.sleep(0.3)
            t0 = time.perf_counter()
            second = await _post(client)
            elapsed = time.perf_counter() - t0
            return await first, second, elapsed

    first, second, elapsed = asyncio.run(run())
    assert first.status_code == 202
    assert second.status_code == 429
    assert "Retry-After" in second.headers
    assert "Hệ thống đang xử lý một tài liệu khác" in second.json()["detail"]
    assert elapsed < 0.3
    assert service.calls == 1


def test_oversize_upload_413_streams_in_chunks(stub_env, monkeypatch):
    monkeypatch.setattr(upload_module, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(upload_module, "MAX_UPLOAD_BYTES", 4096)
    sizes: list[int] = []
    original = UploadFile.read

    async def spy(self, size=-1):
        sizes.append(size)
        return await original(self, size)

    monkeypatch.setattr(UploadFile, "read", spy)
    service = _StubService()
    app = stub_env(service)

    async def run():
        async with _client(app) as client:
            return await _post(client, b"%PDF-1.4\n" + b"x" * 100_000)

    response = asyncio.run(run())
    assert response.status_code == 413
    assert sizes and all(0 < s <= 1024 for s in sizes)
    assert len(sizes) <= 6  # stopped just past the 4096 cap, did not read the rest
    assert service.calls == 0
    assert list(Path(upload_module.tempfile.tempdir).iterdir()) == []


def test_temp_file_removed_on_parse_failure(stub_env):
    service = _StubService(fail=True)
    app = stub_env(service)

    async def run():
        async with _client(app) as client:
            return await _post(client)

    response = asyncio.run(run())
    assert response.status_code == 400
    assert service.calls == 1
    assert list(Path(upload_module.tempfile.tempdir).iterdir()) == []
    assert upload_module._active_parses == 0

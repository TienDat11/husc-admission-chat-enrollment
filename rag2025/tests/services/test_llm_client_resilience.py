"""Fake-gateway tests for UnifiedLLMClient resilience: breaker, queue cap, timeouts.

An in-process httpx.MockTransport stands in for the OpenAI-compatible gateway:
no socket is opened and no real model is called.
"""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from src.services import llm_client
from src.services.llm_client import LLMUnavailable, ProviderConfig, UnifiedLLMClient

BASE = "https://gateway.test/v1"
OK_BODY = {
    "id": "cmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "test-model",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class FakeGateway:
    def __init__(self) -> None:
        self.mode = "ok"  # ok | 5xx | hang
        self.latency = 0.0
        self.requests = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.mode == "hang":
                await asyncio.sleep(60)
            if self.latency:
                await asyncio.sleep(self.latency)
            if self.mode == "5xx":
                return httpx.Response(500, json={"error": {"message": "boom", "type": "server_error"}})
            return httpx.Response(200, json=OK_BODY)
        finally:
            self.in_flight -= 1


def make_client(gw: FakeGateway, monkeypatch: pytest.MonkeyPatch) -> UnifiedLLMClient:
    monkeypatch.setenv("NS24_STREAM", "false")
    client = UnifiedLLMClient(
        providers=[ProviderConfig("ns24", "test-key", BASE, "test-model")], role="gen"
    )
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(gw.handler))
    return client


@pytest.fixture(autouse=True)
def _fresh_breakers():
    llm_client.reset_llm_breakers()
    yield
    llm_client.reset_llm_breakers()


def test_launch_defaults_and_error_type() -> None:
    assert llm_client.LLM_MAX_CONCURRENCY == 12
    assert llm_client.LLM_QUEUE_TIMEOUT_S == 3.0
    assert llm_client.CHAT_MAX_ATTEMPTS == 2
    assert llm_client.LLM_GEN_TIMEOUT_S == 25.0
    assert issubclass(LLMUnavailable, RuntimeError)


def test_pool_timeout_is_two_seconds() -> None:
    client = UnifiedLLMClient(
        providers=[ProviderConfig("ns24", "k", BASE, "test-model")], role="gen"
    )
    assert client._http_client.timeout.pool == 2.0


@pytest.mark.asyncio
async def test_5xx_gateway_opens_breaker_and_sixth_call_makes_no_request(monkeypatch) -> None:
    gw = FakeGateway()
    gw.mode = "5xx"
    client = make_client(gw, monkeypatch)
    for _ in range(3):
        with pytest.raises(LLMUnavailable):
            await client.chat("hi")
    # 5 failing attempts across the first three calls open the breaker.
    assert gw.requests == 5
    with pytest.raises(LLMUnavailable):
        await client.chat("hi")
    assert gw.requests == 5  # the sixth call never reached the network


@pytest.mark.asyncio
async def test_hanging_gateway_fails_within_generation_timeout(monkeypatch) -> None:
    gw = FakeGateway()
    gw.mode = "hang"
    monkeypatch.setattr(llm_client, "LLM_GEN_TIMEOUT_S", 0.5)
    client = make_client(gw, monkeypatch)
    start = time.perf_counter()
    with pytest.raises(LLMUnavailable):
        await client.chat("hi")
    assert time.perf_counter() - start < 5.0
    assert gw.requests == 1


@pytest.mark.asyncio
async def test_half_open_probe_recovers_after_gateway_heals(monkeypatch) -> None:
    gw = FakeGateway()
    gw.mode = "5xx"
    client = make_client(gw, monkeypatch)
    for _ in range(3):
        with pytest.raises(LLMUnavailable):
            await client.chat("hi")
    assert gw.requests == 5
    # Let the open interval elapse without wall-clock sleeps.
    llm_client.get_provider_breaker("ns24/test-model").open_s = 0.0
    gw.mode = "ok"
    resp = await client.chat("hi")
    assert resp.content == "ok"
    assert llm_client.get_provider_breaker("ns24/test-model").state == "closed"
    await client.chat("again")
    assert gw.requests == 7


@pytest.mark.asyncio
async def test_concurrency_cap_holds_under_thirty_parallel_calls(monkeypatch) -> None:
    monkeypatch.setattr(llm_client, "LLM_MAX_CONCURRENCY", 12)
    gw = FakeGateway()
    gw.latency = 0.05
    client = make_client(gw, monkeypatch)
    results = await asyncio.gather(*(client.chat(f"q{i}") for i in range(30)))
    assert len(results) == 30
    assert gw.max_in_flight <= 12
    assert gw.max_in_flight > 1  # calls really overlapped; the cap did not serialise them


@pytest.mark.asyncio
async def test_queue_timeout_raises_llm_unavailable_without_network(monkeypatch) -> None:
    monkeypatch.setattr(llm_client, "LLM_MAX_CONCURRENCY", 1)
    monkeypatch.setattr(llm_client, "LLM_QUEUE_TIMEOUT_S", 0.2)
    gw = FakeGateway()
    gw.latency = 1.0
    client = make_client(gw, monkeypatch)
    first = asyncio.ensure_future(client.chat("a"))
    await asyncio.sleep(0.05)
    start = time.perf_counter()
    with pytest.raises(LLMUnavailable):
        await client.chat("b")
    assert time.perf_counter() - start < 0.9
    assert (await first).content == "ok"
    assert gw.requests == 1

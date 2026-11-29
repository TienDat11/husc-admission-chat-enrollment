"""Extractive fallback when LLM generation raises: no LLM call on that path."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

RAG_SRC = Path(__file__).resolve().parents[2] / "src"
if str(RAG_SRC) not in sys.path:
    sys.path.insert(0, str(RAG_SRC))

CHUNK_TEXT = "Chỉ tiêu tuyển sinh năm 2026 ngành Sư phạm Toán: 120 sinh viên."
SOURCE = "TB74 2026"
HEADER = "Dưới đây là thông tin liên quan từ tài liệu tuyển sinh:"


def _chunks() -> list[dict]:
    return [
        {
            "text": CHUNK_TEXT,
            "summary": "Chỉ tiêu 2026",
            "metadata": {
                "data_year": 2026,
                "source": SOURCE,
                "source_url": "https://tuyensinh.husc.edu.vn/thongbao.php?id=74",
                "info_type": "chi_tieu",
                "notification_id": 74,
                "chunk_method": "rule_v2",
            },
        }
    ]


def _generator_with_failing_llm():
    from services.llm_generator import LLMGenerator

    gen = LLMGenerator.__new__(LLMGenerator)
    gen.generation_system_prompt = "TEST"
    gen.has_any_provider = True
    gen.gen_model = "test-model"
    fake = MagicMock()
    fake._providers = ["primary"]
    fake.chat = AsyncMock(side_effect=RuntimeError("upstream unavailable"))
    gen.unified_client = fake
    return gen, fake


@pytest.mark.asyncio
async def test_llm_failure_returns_extractive_answer_with_chunk_and_source(monkeypatch):
    monkeypatch.setenv("CURRENT_ADMISSION_YEAR", "2026")
    gen, fake = _generator_with_failing_llm()

    result = await gen.generate_answer(
        query="Chỉ tiêu ngành Sư phạm Toán năm 2026?",
        chunks=_chunks(),
        confidence=0.7,
    )

    answer = result["answer"]
    assert CHUNK_TEXT in answer
    assert SOURCE in answer
    assert HEADER in answer
    assert result["generation_failed"] is True
    assert result["provider"] == "Fallback(Extractive)"
    # Only the failing generation call; no Vietnamese-enforcement retry.
    assert fake.chat.await_count == 1


@pytest.mark.asyncio
async def test_empty_retrieval_gives_polite_message_without_llm_call(monkeypatch):
    monkeypatch.setenv("CURRENT_ADMISSION_YEAR", "2026")
    gen, fake = _generator_with_failing_llm()

    result = await gen.generate_answer(
        query="Học phí ngành Toán năm 2026?",
        chunks=[],
        confidence=0.0,
    )

    assert isinstance(result["answer"], str) and result["answer"].strip()
    assert fake.chat.await_count == 0


def test_extractive_builder_caps_chunks_and_length_and_handles_empty():
    from services.llm_generator import _build_extractive_answer

    many = [
        {"text": f"Đoạn {i} " + "x" * 2000, "metadata": {"source": f"TB{i}"}}
        for i in range(5)
    ]
    answer = _build_extractive_answer(many)
    assert answer.startswith(HEADER)
    assert "TB0" in answer and "TB2" in answer
    assert "TB3" not in answer and "TB4" not in answer
    assert "x" * 601 not in answer

    empty = _build_extractive_answer([])
    assert empty.strip()
    assert HEADER not in empty

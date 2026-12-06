"""QueryProcessor, Synthesizer and LLMReranker construction, with the real prompt files,
output parsers and verbatim.llm.chat_model, but a fake chat model in place of ChatOllama."""

import json
from typing import Any

import pytest

from tests.conftest import FakeDecisionModel, RecordingChatModel
from verbatim import processor, reranker, synthesizer
from verbatim.llm import DEFAULT_BASE_URL


def _install_fake_chat(
    monkeypatch: pytest.MonkeyPatch, response: str = ""
) -> tuple[RecordingChatModel, list[dict[str, Any]]]:
    """Replace ChatOllama; return the fake model and the kwargs it was built with."""
    model = RecordingChatModel(responses=[response])
    created: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> RecordingChatModel:
        created.append(kwargs)
        return model

    monkeypatch.setattr("verbatim.llm.ChatOllama", factory)
    return model, created


class _StubDB:
    def get_unique_companies(self) -> list[str]:
        return ["HDFC_Bank", "Infosys"]


def test_query_processor_extracts_json_and_injects_companies(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"company": "HDFC_Bank", "fy": "FY26", "quarter": None, "search_query": "NIM guidance"}
    model, created = _install_fake_chat(monkeypatch, json.dumps(payload))

    qp = processor.QueryProcessor(_StubDB())  # type: ignore[arg-type]
    result = qp.process_query("What did HDFC say about NIM?")

    assert result == payload
    assert created == [
        {"model": "gemma4:12b", "base_url": DEFAULT_BASE_URL, "temperature": 0, "num_ctx": 8192, "num_predict": 512,
         "reasoning": False, "format": "json"}
    ]
    system, user = model.seen[0]
    assert "VALID COMPANIES: HDFC_Bank, Infosys" in system.content
    assert user.content == "What did HDFC say about NIM?"


def test_query_processor_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_chat(monkeypatch, '```json\n{"company": null}\n```')
    assert processor.QueryProcessor(_StubDB()).process_query("hi") == {"company": None}  # type: ignore[arg-type]


def test_synthesizer_formats_context_and_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    model, created = _install_fake_chat(monkeypatch, "Answer [HDFC_Bank, FY26, Q2, Page 14]")
    chunks = [
        {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 14, "content": "NIM will improve"},
        {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q1", "page_number": 3, "content": "CD ratio"},
    ]

    answer = synthesizer.Synthesizer().generate_answer("NIM outlook?", chunks)

    assert answer == "Answer [HDFC_Bank, FY26, Q2, Page 14]"
    assert created[0]["temperature"] == 0.2 and created[0]["format"] is None
    assert created[0]["num_predict"] == 1024
    system, user = model.seen[0]
    assert "Source: [HDFC_Bank, FY26, Q2, Page 14]\nContent: NIM will improve" in system.content
    assert "Source: [HDFC_Bank, FY26, Q1, Page 3]\nContent: CD ratio" in system.content
    assert user.content == "Question: NIM outlook?"


def test_synthesizer_answerable_probability_asks_the_decision_model_with_the_real_question_file(
    monkeypatch: pytest.MonkeyPatch, decision_model: FakeDecisionModel
) -> None:
    _install_fake_chat(monkeypatch)
    decision_model.probability = 0.31
    chunks = [{"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 14, "content": "NIM will improve"}]

    assert synthesizer.Synthesizer().answerable_probability("NIM outlook?", chunks) == 0.31

    (request,) = decision_model.requests
    assert request["state"] == {
        "question": "NIM outlook?",
        "transcript_chunks": "Source: [HDFC_Bank, FY26, Q2, Page 14]\nContent: NIM will improve",
    }
    assert request["questions"]["q"] == json.loads(open("prompts/answerability.json").read())
    assert request["questions"]["q"]["type"] == "noul"


def test_llm_reranker_asks_for_a_bare_index_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _, created = _install_fake_chat(monkeypatch)

    r = reranker.LLMReranker()

    assert created[0]["model"] == "gemma4:12b"
    assert created[0]["format"] == {"type": "array", "items": {"type": "integer"}}
    assert created[0]["num_predict"] == 512
    assert "{query}" in r.prompt_template and "{chunks}" in r.prompt_template

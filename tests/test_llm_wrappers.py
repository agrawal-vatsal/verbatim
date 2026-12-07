"""QueryProcessor, Synthesizer and LLMReranker construction, with the real prompt files,
output parsers and verbatim.llm.chat_model, but a fake chat model in place of ChatOllama."""

import json
from typing import Any

import pytest

from tests.conftest import FakeDecisionModel, RecordingChatModel
from verbatim import processor, reranker, synthesizer
from verbatim.graph import Turn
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

    assert result == {**payload, "question": "What did HDFC say about NIM?"}
    assert created == [
        {"model": "gemma4:12b", "base_url": DEFAULT_BASE_URL, "temperature": 0, "num_ctx": 8192, "num_predict": 512,
         "reasoning": False, "format": "json"}
    ]
    system, user = model.seen[0]
    assert "VALID COMPANIES: HDFC_Bank, Infosys" in system.content
    assert "CONVERSATION SO FAR" in system.content and "\n(none)\n" in system.content
    assert user.content == "What did HDFC say about NIM?"


def test_query_processor_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_chat(monkeypatch, '```json\n{"company": null}\n```')
    assert processor.QueryProcessor(_StubDB()).process_query("hi") == {"company": None, "question": "hi"}  # type: ignore[arg-type]


ANSWERED_TURN: Turn = Turn(
    question="What about NIM?",
    extracted={"question": "What did HDFC Bank say about NIM in Q2 FY26?", "company": "HDFC_Bank", "fy": "FY26", "quarter": None},
    answer="Margins dipped.",
    sources=[],
)
STOPPED_TURN: Turn = Turn(question="Deposit growth?", extracted=None, answer="Specify a company.", sources=[])


def test_format_conversation() -> None:
    assert processor.format_conversation([]) == "(none)"
    assert processor.format_conversation([ANSWERED_TURN, STOPPED_TURN]) == (
        "[1] User: What did HDFC Bank say about NIM in Q2 FY26?\n"
        "Scope: company=HDFC_Bank, fy=FY26, quarter=null\n"
        "Assistant: Margins dipped.\n\n"
        "[2] User: Deposit growth?\n"
        "Scope: not answered\n"
        "Assistant: Specify a company."
    )


def test_query_processor_shows_the_conversation_and_keeps_the_resolved_question(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"question": "What did HDFC Bank say about deposits in Q2 FY26?", "company": "HDFC_Bank"}
    model, _ = _install_fake_chat(monkeypatch, json.dumps(payload))

    result = processor.QueryProcessor(_StubDB()).process_query("And deposits?", [ANSWERED_TURN])  # type: ignore[arg-type]

    assert result == payload
    system, user = model.seen[0]
    assert "[1] User: What did HDFC Bank say about NIM in Q2 FY26?" in system.content
    assert user.content == "And deposits?"


@pytest.mark.parametrize(
    ("history", "model_question"),
    [
        ([], "A rewritten first question"),  # a first question is never rewritten
        ([ANSWERED_TURN], None),
        ([ANSWERED_TURN], "   "),
        ([ANSWERED_TURN], 42),
    ],
)
def test_query_processor_falls_back_to_the_message_as_typed(
    monkeypatch: pytest.MonkeyPatch, history: list[Turn], model_question: Any
) -> None:
    _install_fake_chat(monkeypatch, json.dumps({"question": model_question, "company": "HDFC_Bank"}))
    result = processor.QueryProcessor(_StubDB()).process_query("And deposits?", history)  # type: ignore[arg-type]
    assert result["question"] == "And deposits?"


SYNTH_CHUNKS = [
    {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 14, "content": "NIM will improve"},
    {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q1", "page_number": 3, "content": "CD ratio"},
]


def test_synthesizer_returns_clean_text_and_the_chunks_it_used(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {"answer": " NIM should get better. ", "sources": [2, 2, 1]}
    model, created = _install_fake_chat(monkeypatch, json.dumps(reply))

    answer = synthesizer.Synthesizer().generate_answer("NIM outlook?", SYNTH_CHUNKS)

    assert answer == synthesizer.SynthesizedAnswer(text="NIM should get better.", sources=[SYNTH_CHUNKS[1], SYNTH_CHUNKS[0]])
    assert created[0]["temperature"] == 0.2 and created[0]["num_predict"] == 1024
    assert model.call_kwargs[0]["format"] == synthesizer.answer_schema(2)  # Ollama constrains the reply
    system, user = model.seen[0]
    assert "[1] HDFC_Bank FY26 Q2, page 14\nNIM will improve" in system.content
    assert "[2] HDFC_Bank FY26 Q1, page 3\nCD ratio" in system.content
    assert user.content == "Question: NIM outlook?"


def test_synthesizer_with_no_chunks_refuses_without_calling_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    model, _ = _install_fake_chat(monkeypatch, "unused")
    refusal = synthesizer.SynthesizedAnswer(text=synthesizer.REFUSAL_TEXT, sources=[])
    assert synthesizer.Synthesizer().generate_answer("q", []) == refusal
    assert model.seen == []


def test_answer_schema_only_allows_numbers_of_given_chunks() -> None:
    schema = synthesizer.answer_schema(3)
    assert schema["required"] == ["answer", "sources"]
    assert schema["properties"]["sources"]["items"]["enum"] == [1, 2, 3]


def test_resolve_sources_drops_repeats_and_numbers_out_of_range() -> None:
    assert synthesizer.resolve_sources([2, 0, 9, 2, True, "1", 1], SYNTH_CHUNKS) == [SYNTH_CHUNKS[1], SYNTH_CHUNKS[0]]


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
        "transcript_chunks": "[1] HDFC_Bank FY26 Q2, page 14\nNIM will improve",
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

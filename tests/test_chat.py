from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from scripts import chat
from tests.conftest import run_main
from verbatim.reranker import RerankerResult
from verbatim.synthesizer import REFUSAL_TEXT, SynthesizedAnswer

CANDIDATES: list[dict[str, Any]] = [
    {"id": "a", "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 4, "content": "both", "rrf_score": 0.033, "found_by_vector": True, "found_by_keyword": True},
    {"id": "b", "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 7, "content": "vec", "rrf_score": 0.020, "found_by_vector": True, "found_by_keyword": False},
    {"id": "c", "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 9, "content": "kw", "rrf_score": 0.010, "found_by_vector": False, "found_by_keyword": True},
]
EXTRACTED: dict[str, Any] = {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "search_query": "NIM guidance"}


@dataclass
class Fakes:
    extracted: dict[str, Any] = field(default_factory=lambda: dict(EXTRACTED))
    candidates: list[dict[str, Any]] = field(default_factory=lambda: list(CANDIDATES))
    log_error: Exception | None = None
    answerable: float = 0.9
    answerable_error: Exception | None = None
    synth_errors: list[Exception] = field(default_factory=list)
    search_calls: list[dict[str, Any]] = field(default_factory=list)
    logged: list[dict[str, Any]] = field(default_factory=list)
    synth_calls: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)
    answerable_calls: list[str] = field(default_factory=list)
    extract_calls: list[tuple[str, list[Any]]] = field(default_factory=list)
    embedded: list[str] = field(default_factory=list)

    # Database
    def get_unique_companies(self) -> list[str]:
        return ["HDFC_Bank", "Infosys"]

    def search_hybrid_rrf(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.search_calls.append(kwargs)
        return self.candidates

    def log_query(self, data: dict[str, Any]) -> None:
        if self.log_error:
            raise self.log_error
        self.logged.append(data)

    # QueryProcessor: like the real one, it keeps the message as the question unless told otherwise
    def process_query(self, user_input: str, history: Any = ()) -> dict[str, Any]:
        self.extract_calls.append((user_input, list(history)))
        return {"question": user_input, **self.extracted}

    # LLMReranker: reverse order, keep 2
    def rerank(self, query: str, chunks: list[dict[str, Any]], top_n: int = 5) -> RerankerResult:
        picked = list(reversed(chunks))[:2]
        return RerankerResult(
            chunks=picked,
            pre_ce_ids=[c["id"] for c in chunks],
            post_ce_ids=[c["id"] for c in picked],
            displacement_score=0.42,
        )

    # Synthesizer
    def answerable_probability(self, question: str, chunks: list[dict[str, Any]]) -> float:
        self.answerable_calls.append(question)
        if self.answerable_error:
            raise self.answerable_error
        return self.answerable

    def generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> SynthesizedAnswer:
        self.synth_calls.append((question, chunks))
        if self.synth_errors:
            raise self.synth_errors.pop(0)
        return SynthesizedAnswer(text="the answer", sources=chunks)

    # embed_query
    def embed_query(self, text: str) -> list[float]:
        self.embedded.append(text)
        return [0.1, 0.2]


def _patch(monkeypatch: pytest.MonkeyPatch, fakes: Fakes, prefix: dict[str, str]) -> None:
    for name, target in prefix.items():
        if name == "embed_query":
            monkeypatch.setattr(target, fakes.embed_query)
        else:
            monkeypatch.setattr(target, lambda *_a, **_k: fakes)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    f = Fakes()
    _patch(monkeypatch, f, {
        "Database": "scripts.chat.Database",
        "QueryProcessor": "scripts.chat.QueryProcessor",
        "LLMReranker": "scripts.chat.LLMReranker",
        "Synthesizer": "scripts.chat.Synthesizer",
        "embed_query": "scripts.chat.embed_query",
    })
    return f


# --- track_latency ------------------------------------------------------------

def test_track_latency_records_ms_and_returns_result() -> None:
    class Thing:
        def __init__(self) -> None:
            self.latencies: dict[str, int] = {}

        @chat.track_latency
        def work(self, x: int) -> int:
            return x * 2

    thing = Thing()
    assert thing.work(21) == 42
    assert set(thing.latencies) == {"work"} and thing.latencies["work"] >= 0


# --- _extract guardrails ----------------------------------------------------------

@pytest.mark.parametrize("company", [None, "", "null"])
def test_extract_rejects_missing_company(fakes: Fakes, company: Any, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.extracted = {"company": company, "search_query": "x"}
    assert chat.ChatManager()._extract("q") is None
    assert "Specify a company. Options: HDFC_Bank, Infosys" in capsys.readouterr().out


def test_extract_rejects_quarter_without_fy(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.extracted = {"company": "HDFC_Bank", "quarter": "Q3", "fy": None, "search_query": "x"}
    assert chat.ChatManager()._extract("q") is None
    assert "Financial Year" in capsys.readouterr().out


def test_extract_passes_valid_query_and_records_latency(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    assert manager._extract("q") == {**EXTRACTED, "question": "q"}
    assert "_extract" in manager.latencies


# --- _retrieve ------------------------------------------------------------------

def test_retrieve_embeds_search_query_and_counts_signals(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    result = manager._retrieve(EXTRACTED)

    assert result == CANDIDATES
    assert fakes.embedded == ["NIM guidance"]
    call = fakes.search_calls[0]
    assert call["query_text"] == "NIM guidance"
    assert call["query_embedding"] == [0.1, 0.2]
    assert (call["company"], call["fy"], call["quarter"]) == ("HDFC_Bank", "FY26", "Q2")
    assert call["final_limit"] == chat.ChatManager.CANDIDATE_POOL
    assert manager.search_stats == {"overlap": 1, "vector_only": 1, "keyword_only": 1}


def test_retrieve_with_no_candidates_leaves_stats_empty(fakes: Fakes) -> None:
    fakes.candidates = []
    manager = chat.ChatManager()
    assert manager._retrieve(EXTRACTED) == []
    assert manager.search_stats == {}


# --- run_pipeline -----------------------------------------------------------------

def test_run_pipeline_happy_path(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    chat.ChatManager().run_pipeline("What about NIM?")

    question, chunks = fakes.synth_calls[0]
    assert question == "What about NIM?"
    assert [c["id"] for c in chunks] == ["c", "b"]

    log = fakes.logged[0]
    assert log["question"] == "What about NIM?"
    assert log["refined_query"] == "NIM guidance"
    assert (log["company_filter"], log["fy_filter"], log["quarter_filter"]) == ("HDFC_Bank", "FY26", "Q2")
    assert log["top_distance"] == 0.010  # rrf_score of the top reranked chunk
    assert log["pre_ce_chunk_ids"] == ["a", "b", "c"]
    assert log["post_ce_chunk_ids"] == ["c", "b"]
    assert log["reranker_displacement"] == 0.42
    assert log["answerable_probability"] == 0.9
    assert (log["search_overlap_count"], log["vector_signal"], log["keyword_signal"]) == (1, 1, 1)
    stages = ["processing_time_ms", "retrieval_time_ms", "rerank_time_ms", "answerable_time_ms", "synthesis_time_ms"]
    assert log["response_time_ms"] == sum(log[s] for s in stages)

    out = capsys.readouterr().out
    assert "VERBATIM RESPONSE" in out
    assert "Context: HDFC Bank FY26 Q2" in out
    assert "the answer" in out
    assert "the answer\n\nSources: HDFC Bank FY26 Q2 (p. 7, 9)" in out  # citations stay out of the text


def test_refusal_prints_no_sources(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.answerable = 0.01
    chat.ChatManager().run_pipeline("What about dividends?")
    out = capsys.readouterr().out
    assert REFUSAL_TEXT in out and "Sources:" not in out


def test_format_sources_groups_pages_per_transcript() -> None:
    chunks = [
        {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 7},
        {"company": "HDFC_Bank", "fy": "FY25", "quarter": "Q4", "page_number": 3},
        {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 6},
        {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "page_number": 7},
    ]
    assert chat.format_sources(chunks) == "HDFC Bank FY26 Q2 (p. 6, 7); HDFC Bank FY25 Q4 (p. 3)"


def test_run_pipeline_stops_when_extraction_fails(fakes: Fakes) -> None:
    fakes.extracted = {"company": None}
    state = chat.ChatManager().run_pipeline("q")
    assert fakes.search_calls == [] and fakes.synth_calls == [] and fakes.logged == []
    assert state["stopped_at"] == "extract"


def test_run_pipeline_resets_latencies_between_questions(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    manager.run_pipeline("first")
    fakes.extracted = {"company": None}
    manager.run_pipeline("second")
    assert set(manager.latencies) == {"_extract"}


def test_run_pipeline_stops_when_nothing_retrieved(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.candidates = []
    chat.ChatManager().run_pipeline("q")
    assert fakes.synth_calls == [] and fakes.logged == []
    assert "No relevant data found" in capsys.readouterr().out


def test_run_pipeline_survives_telemetry_failure(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.log_error = RuntimeError("db down")
    chat.ChatManager().run_pipeline("q")
    out = capsys.readouterr().out
    assert "Telemetry logging failed: db down" in out
    assert "the answer" in out


def test_run_pipeline_refuses_and_logs_when_chunks_cannot_answer(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes.answerable = chat.ChatManager.ANSWERABLE_THRESHOLD - 0.01
    state = chat.ChatManager().run_pipeline("What about NIM?")

    assert fakes.synth_calls == []
    assert state["answer"] == REFUSAL_TEXT
    assert REFUSAL_TEXT in capsys.readouterr().out
    log = fakes.logged[0]
    assert log["answerable_probability"] == fakes.answerable
    assert log["synthesis_time_ms"] == 0


def test_run_pipeline_answers_when_answerability_check_fails(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes.answerable_error = ConnectionError("model not found")
    state = chat.ChatManager().run_pipeline("What about NIM?")

    assert state["answer"] == "the answer"
    assert "Answerability check unavailable, answering anyway: model not found" in capsys.readouterr().out
    assert fakes.logged[0]["answerable_probability"] is None


# --- conversation history ---------------------------------------------------------

def test_each_question_sees_the_earlier_turns(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    first = manager.run_pipeline("What about NIM?")
    second = manager.run_pipeline("And deposits?")

    assert first["history"] == []
    assert second["history"] == [{
        "question": "What about NIM?",
        "extracted": {**EXTRACTED, "question": "What about NIM?"},
        "answer": "the answer",
        "sources": [CANDIDATES[2], CANDIDATES[1]],
    }]


def test_refusals_and_early_stops_are_kept_with_what_the_user_was_shown(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    fakes.extracted = {"company": None}
    manager.run_pipeline("What about deposits?")
    fakes.extracted, fakes.candidates = dict(EXTRACTED), []
    manager.run_pipeline("HDFC Bank, deposits in FY26 Q2")
    fakes.candidates, fakes.answerable = list(CANDIDATES), 0.01
    manager.run_pipeline("And dividends?")

    assert [(t["extracted"] and t["extracted"]["company"], t["answer"], t["sources"]) for t in manager.history] == [
        (None, "Specify a company. Options: HDFC_Bank, Infosys", []),
        ("HDFC_Bank", "No relevant data found.", []),
        ("HDFC_Bank", REFUSAL_TEXT, []),
    ]


def test_follow_up_is_extracted_with_history_and_answered_as_resolved(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    manager = chat.ChatManager()
    manager.run_pipeline("What about NIM?")
    fakes.extracted = {**EXTRACTED, "question": "What did HDFC Bank say about deposits in Q2 FY26?"}
    capsys.readouterr()

    manager.run_pipeline("And deposits?")

    question, history = fakes.extract_calls[-1]
    assert question == "And deposits?"
    assert [t["question"] for t in history] == ["What about NIM?"]
    resolved = "What did HDFC Bank say about deposits in Q2 FY26?"
    assert fakes.answerable_calls[-1] == resolved and fakes.synth_calls[-1][0] == resolved
    assert fakes.logged[-1]["question"] == "And deposits?"  # the log keeps what the user typed
    assert manager.history[-1]["extracted"]["question"] == resolved  # type: ignore[index]
    assert capsys.readouterr().out.startswith(f"🔎 Interpreted as: {resolved}\n")


def test_interpretation_is_shown_only_when_it_differs(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    chat.ChatManager().run_pipeline("What about NIM?")
    assert "Interpreted as" not in capsys.readouterr().out


def test_interpretation_is_shown_before_a_stop(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.extracted, fakes.candidates = {**EXTRACTED, "question": "What did HDFC Bank say about capex?"}, []
    chat.ChatManager().run_pipeline("capex?")
    assert capsys.readouterr().out == (
        "🔎 Interpreted as: What did HDFC Bank say about capex?\n⚠️ No relevant data found. Searched: HDFC Bank FY26 Q2\n"
    )


@pytest.mark.parametrize("fy, quarter, scope", [
    ("FY26", "Q2", "Infosys FY26 Q2"),
    ("FY25", None, "Infosys FY25"),
    (None, None, "Infosys, all periods"),
])
def test_format_scope(fy: str | None, quarter: str | None, scope: str) -> None:
    assert chat.format_scope({"company": "Infosys", "fy": fy, "quarter": quarter}) == scope


def test_a_search_with_no_period_says_so_when_nothing_is_found(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.extracted, fakes.candidates = {**EXTRACTED, "company": "Infosys", "fy": None, "quarter": None}, []
    chat.ChatManager().run_pipeline("What did Infosys say about attrition?")
    assert capsys.readouterr().out == "⚠️ No relevant data found. Searched: Infosys, all periods\n"


def test_a_failed_question_starts_a_new_conversation(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    manager.run_pipeline("What did HDFC Bank say about NIM in Q2 FY26?")
    fakes.synth_errors = [ValueError("bad JSON from model")]
    with pytest.raises(ValueError):
        manager.run_pipeline("What did ICICI Bank say about NIM in Q1 FY26?")

    # Without the failed ICICI turn, "And deposits?" must not resolve against the HDFC turn.
    assert manager.run_pipeline("And deposits?")["history"] == []


def test_history_keeps_only_the_latest_turns(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    for i in range(chat.ChatManager.HISTORY_TURNS + 2):
        manager.run_pipeline(f"question {i}")

    state = manager.run_pipeline("latest")

    assert [t["question"] for t in state["history"]] == [f"question {i}" for i in range(2, 7)]


def test_reset_starts_a_new_conversation(fakes: Fakes) -> None:
    manager = chat.ChatManager()
    manager.run_pipeline("What about NIM?")
    manager.reset()
    assert manager.run_pipeline("And deposits?")["history"] == []


def test_log_interaction_with_no_chunks_logs_null_top_score(fakes: Fakes) -> None:
    chat.ChatManager()._log_interaction("q", EXTRACTED, [], [], [], 0.0, None)
    assert fakes.logged[0]["top_distance"] is None


# --- interactive loop (python -m scripts.chat) ------------------------------------------

def _scripted_input(answers: list[Any]) -> Callable[[str], str]:
    it: Iterator[Any] = iter(answers)

    def fake_input(_prompt: str) -> str:
        value = next(it)
        if isinstance(value, BaseException):
            raise value
        return str(value)

    return fake_input


@pytest.fixture
def main_fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    # run_main re-imports names from their source modules, so patch those.
    f = Fakes()
    _patch(monkeypatch, f, {
        "Database": "verbatim.db.Database",
        "QueryProcessor": "verbatim.processor.QueryProcessor",
        "LLMReranker": "verbatim.reranker.LLMReranker",
        "Synthesizer": "verbatim.synthesizer.Synthesizer",
        "embed_query": "verbatim.llm.embed_query",
    })
    return f


@pytest.mark.parametrize("terminator", ["exit", "QUIT", KeyboardInterrupt(), EOFError()])
def test_main_loop_answers_until_terminated(
    main_fakes: Fakes, monkeypatch: pytest.MonkeyPatch, terminator: Any
) -> None:
    monkeypatch.setattr("builtins.input", _scripted_input(["", "   ", "What about NIM?", terminator]))
    run_main("scripts.chat")
    assert [q for q, _ in main_fakes.synth_calls] == ["What about NIM?"]


def test_main_loop_survives_a_failed_question(
    main_fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    main_fakes.synth_errors = [ValueError("bad JSON from model")]
    monkeypatch.setattr("builtins.input", _scripted_input(["first?", "second?", "exit"]))
    run_main("scripts.chat")
    out = capsys.readouterr().out
    assert "Couldn't answer that: ValueError: bad JSON from model" in out
    assert "Started a new conversation" in out
    assert [q for q, _ in main_fakes.synth_calls] == ["first?", "second?"]
    assert "the answer" in out


def test_main_loop_reset_command_clears_history(
    main_fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", _scripted_input(["first?", "RESET", "second?", "exit"]))
    manager = run_main("scripts.chat")["manager"]
    assert "Started a new conversation" in capsys.readouterr().out
    assert [t["question"] for t in manager.history] == ["second?"]
    assert [q for q, _ in main_fakes.synth_calls] == ["first?", "second?"]

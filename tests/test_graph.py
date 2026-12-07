from dataclasses import dataclass, field
from typing import Any

import pytest

from verbatim.graph import PipelineGraph, PipelineState, Turn, _extracted, build_pipeline_graph, gate_passes, run_graph
from verbatim.reranker import RerankerResult
from verbatim.synthesizer import REFUSAL_TEXT, SynthesizedAnswer

RESOLVED = "What did HDFC Bank say about NIM in Q2 FY26?"
EXTRACTED: dict[str, Any] = {
    "question": RESOLVED, "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2", "search_query": "NIM guidance",
}
CANDIDATES: list[dict[str, Any]] = [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}]
THRESHOLD = 0.5


@dataclass
class Stages:
    """Fake stage functions that record the order and arguments of every call."""

    extracted: dict[str, Any] | None = field(default_factory=lambda: dict(EXTRACTED))
    candidates: list[dict[str, Any]] = field(default_factory=lambda: list(CANDIDATES))
    answerable: float | None = 0.9
    calls: list[tuple[str, tuple[Any, ...]]] = field(default_factory=list)

    def extract(self, question: str, history: list[Turn]) -> dict[str, Any] | None:
        self.calls.append(("extract", (question, history)))
        return self.extracted

    def retrieve(self, extracted: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("retrieve", (extracted,)))
        return self.candidates

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> RerankerResult:
        self.calls.append(("rerank", (query, candidates)))
        picked = list(reversed(candidates))[:1]
        return RerankerResult(
            chunks=picked, pre_ce_ids=[c["id"] for c in candidates],
            post_ce_ids=[c["id"] for c in picked], displacement_score=0.5,
        )

    def check_answerable(self, question: str, chunks: list[dict[str, Any]]) -> float | None:
        self.calls.append(("check_answerable", (question, chunks)))
        return self.answerable

    def synthesize(self, question: str, chunks: list[dict[str, Any]]) -> SynthesizedAnswer:
        self.calls.append(("synthesize", (question, chunks)))
        return SynthesizedAnswer(text="answer", sources=chunks[:1])

    def log(self, *args: Any) -> None:
        self.calls.append(("log", args))

    def graph(self) -> PipelineGraph:
        return build_pipeline_graph(
            self.extract, self.retrieve, self.rerank, self.check_answerable, self.synthesize, self.log,
            answerable_threshold=THRESHOLD,
        )

    def run(self, question: str = "What about NIM?", history: list[Turn] | None = None) -> PipelineState:
        return run_graph(self.graph(), question, history or [])

    @property
    def order(self) -> list[str]:
        return [name for name, _ in self.calls]


def test_full_run_calls_every_stage_in_order_with_the_right_inputs() -> None:
    stages = Stages()
    state = stages.run("What about NIM?")

    assert stages.order == ["extract", "retrieve", "rerank", "check_answerable", "synthesize", "log"]
    calls = dict(stages.calls)
    assert calls["extract"] == ("What about NIM?", [])
    assert calls["retrieve"] == (EXTRACTED,)
    assert calls["rerank"] == ("NIM guidance", CANDIDATES)
    # The gate and synthesis get the question as extraction resolved it, not the raw message.
    assert calls["check_answerable"] == (RESOLVED, [CANDIDATES[1]])
    assert calls["synthesize"] == (RESOLVED, [CANDIDATES[1]])
    assert calls["log"] == ("What about NIM?", EXTRACTED, [CANDIDATES[1]], ["a", "b"], ["b"], 0.5, 0.9)

    assert state["answer"] == "answer"
    assert state["sources"] == [CANDIDATES[1]]  # the chunks the answer used, kept apart from its text
    assert state["answerable_probability"] == 0.9
    assert state["extracted"] == EXTRACTED
    assert state["candidates"] == CANDIDATES
    assert state["rerank"]["post_ce_ids"] == ["b"]
    assert "stopped_at" not in state


def test_stops_after_extract_when_guardrails_reject() -> None:
    stages = Stages(extracted=None)
    state = stages.run()

    assert stages.order == ["extract"]
    assert state["stopped_at"] == "extract"
    assert state["extracted"] is None
    assert "answer" not in state


def test_stops_after_retrieve_when_nothing_found() -> None:
    stages = Stages(candidates=[])
    state = stages.run()

    assert stages.order == ["extract", "retrieve"]
    assert state["stopped_at"] == "retrieve"
    assert state["candidates"] == []
    assert "answer" not in state


def test_unanswerable_chunks_refuse_without_synthesizing_and_still_log() -> None:
    stages = Stages(answerable=0.1)
    state = stages.run("What about NIM?")

    assert stages.order == ["extract", "retrieve", "rerank", "check_answerable", "log"]
    assert state["answer"] == REFUSAL_TEXT
    assert state["sources"] == []
    assert dict(stages.calls)["log"][-1] == 0.1


def test_unknown_probability_lets_synthesis_run() -> None:
    stages = Stages(answerable=None)
    state = stages.run()

    assert "synthesize" in stages.order
    assert state["answer"] == "answer"
    assert dict(stages.calls)["log"][-1] is None


@pytest.mark.parametrize(
    ("probability", "passes"),
    [(None, True), (THRESHOLD, True), (THRESHOLD + 0.01, True), (THRESHOLD - 0.01, False), (0.0, False)],
)
def test_gate_passes_at_and_above_threshold(probability: float | None, passes: bool) -> None:
    assert gate_passes(probability, THRESHOLD) is passes


def test_graph_shape() -> None:
    drawn = Stages().graph().get_graph()

    assert set(drawn.nodes) == {
        "__start__", "extract", "retrieve", "rerank", "check_answerable", "synthesize", "refuse", "log", "__end__",
    }
    edges = {(e.source, e.target, e.conditional) for e in drawn.edges}
    assert edges == {
        ("__start__", "extract", False),
        ("extract", "retrieve", True),
        ("extract", "__end__", True),
        ("retrieve", "rerank", True),
        ("retrieve", "__end__", True),
        ("rerank", "check_answerable", False),
        ("check_answerable", "synthesize", True),
        ("check_answerable", "refuse", True),
        ("synthesize", "log", False),
        ("refuse", "log", False),
        ("log", "__end__", False),
    }


def test_each_run_starts_from_fresh_state() -> None:
    stages = Stages()
    graph = stages.graph()
    run_graph(graph, "first", [])
    stages.extracted = None

    second = run_graph(graph, "second", [])

    assert second["stopped_at"] == "extract"
    assert "answer" not in second and "candidates" not in second


def test_extraction_reads_the_history() -> None:
    history = [Turn(question="earlier?", extracted=dict(EXTRACTED), answer="earlier answer", sources=[])]
    stages = Stages()
    state = stages.run("And deposits?", history)
    assert dict(stages.calls)["extract"] == ("And deposits?", history)
    assert state["history"] == history


def test_extracted_guard() -> None:
    with pytest.raises(AssertionError, match="after extraction stopped"):
        _extracted({"question": "q", "extracted": None})

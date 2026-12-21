import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from evals import pipeline
from evals.harness import load_cases
from evals.synthesis import parse_citations
from tests.conftest import cited
from verbatim.reranker import RerankerResult
from verbatim.synthesizer import REFUSAL_TEXT, SynthesizedAnswer

H = "HDFC_Bank"
SCOPE: dict[str, Any] = {"company": H, "fy": "FY26", "quarter": "Q2"}


def _chunk(page: int, fy: str = "FY26", quarter: str = "Q2", company: str = H) -> dict[str, Any]:
    return {"id": f"id-{page}", "company": company, "fy": fy, "quarter": quarter, "page_number": page,
            "content": f"content {page}", "rrf_score": 0.01}


def _cite(page: int, fy: str = "FY26", quarter: str = "Q2") -> str:
    return f"[HDFC_Bank, {fy}, {quarter}, Page {page}]"


@dataclass
class FakeManager:
    extracted: dict[str, Any] | None = field(default_factory=lambda: {**SCOPE, "search_query": "nim margin"})
    candidates: list[dict[str, Any]] = field(default_factory=lambda: [_chunk(1), _chunk(2), _chunk(3)])
    answer: str = f"Margins were stable {_cite(3)}."
    answerable: float | None = 0.9
    ANSWERABLE_THRESHOLD: float = 0.5
    latencies: dict[str, int] = field(default_factory=lambda: {"stale": 1})
    calls: list[str] = field(default_factory=list)

    def _extract(self, user_input: str) -> dict[str, Any] | None:
        self.calls.append("extract")
        self.latencies["_extract"] = 5
        return None if self.extracted is None else {"question": user_input, **self.extracted}

    def _retrieve(self, extracted: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append("retrieve")
        return self.candidates

    def _rerank(self, query: str, candidates: list[dict[str, Any]]) -> RerankerResult:
        self.calls.append(f"rerank:{query}")
        picked = list(reversed(candidates))[:2]
        return RerankerResult(chunks=picked, pre_ce_ids=[], post_ce_ids=[], displacement_score=0.3)

    def _check_answerable(self, user_input: str, chunks: list[dict[str, Any]]) -> float | None:
        self.calls.append("check_answerable")
        return self.answerable

    def _synthesize(self, user_input: str, chunks: list[dict[str, Any]]) -> SynthesizedAnswer:
        self.calls.append("synthesize")
        return cited(self.answer)


def _case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {"id": "p1", "flow": "scoped_fy_quarter", "question": "NIM in Q2 FY26?",
                            "expected_scope": dict(SCOPE), "expect_stop": None, "keywords": ["margin"]}
    case.update(overrides)
    return case


# --- graders --------------------------------------------------------------------------

@pytest.mark.parametrize(("value", "expected"), [(None, None), ("", None), ("null", None), ("None", None), (" FY26 ", "FY26")])
def test_normalize_value(value: Any, expected: str | None) -> None:
    assert pipeline.normalize_value(value) == expected


def test_expected_stops() -> None:
    assert pipeline.expected_stops({}) == {None}
    assert pipeline.expected_stops({"expect_stop": "extract"}) == {"extract"}
    assert pipeline.expected_stops({"expect_stop": ["extract", "retrieve"]}) == {"extract", "retrieve"}
    with pytest.raises(ValueError, match="unknown stage"):
        pipeline.expected_stops({"expect_stop": "synthesize"})


def test_extraction_scope_score() -> None:
    assert pipeline.extraction_scope_score({"company": "hdfc_bank", "fy": "FY26", "quarter": "null"},
                                           {"company": H, "fy": "FY26", "quarter": None}) == 1.0
    assert pipeline.extraction_scope_score({"company": H, "fy": "FY25", "quarter": "Q2"}, SCOPE) == pytest.approx(2 / 3)
    assert pipeline.extraction_scope_score({"company": H}, {}) == 1.0


def test_chunks_in_scope_checks_only_non_null_fields() -> None:
    assert pipeline.chunks_in_scope([_chunk(1), _chunk(2)], SCOPE) == 1.0
    assert pipeline.chunks_in_scope([_chunk(1), _chunk(2, quarter="Q1")], SCOPE) == 0.0
    fy_only = {"company": H, "fy": "FY26", "quarter": None}
    assert pipeline.chunks_in_scope([_chunk(1, quarter="Q1"), _chunk(2)], fy_only) == 1.0
    assert pipeline.chunks_in_scope([_chunk(1, company="ICICI_Bank")], fy_only) == 0.0


def test_citations_in_scope() -> None:
    def scoped(text: str) -> float:
        return pipeline.citations_in_scope(parse_citations(text)[0], SCOPE)

    assert scoped(f"x {_cite(1)} y [HDFC Bank, FY26, Q2, Page 2]") == 1.0
    assert scoped(f"x {_cite(1, quarter='Q1')}") == 0.0
    assert scoped("x [ICICI_Bank, FY26, Q2, Page 1]") == 0.0
    assert scoped("no citations") == 1.0


# --- evaluate_case -----------------------------------------------------------------------

def test_full_run_passes_and_records_details() -> None:
    manager = FakeManager()
    result = pipeline.evaluate_case(_case(), manager)

    assert result.passed, result.scores
    assert manager.calls == ["extract", "retrieve", "rerank:nim margin", "check_answerable", "synthesize"]
    assert result.scores["stop_stage_correct"] == 1.0
    assert result.scores["extraction_scope"] == 1.0
    assert result.details["final_sources"] == [[H, "FY26", "Q2", 3], [H, "FY26", "Q2", 2]]
    assert result.details["latency_ms"] == {"_extract": 5}  # reset per case, stale entry dropped
    assert result.details["stopped_at"] is None
    assert result.details["displacement"] == 0.3


def test_keyword_recall_is_soft() -> None:
    result = pipeline.evaluate_case(_case(keywords=["nonexistent"]), FakeManager())
    assert result.passed and result.scores["keyword_recall"] == 0.0


@pytest.mark.parametrize(
    ("manager_kwargs", "failed_score"),
    [
        ({"extracted": {**SCOPE, "fy": "FY25", "search_query": "q"}}, "extraction_scope"),
        ({"candidates": [_chunk(1, quarter="Q1"), _chunk(2), _chunk(3)]}, "scope_respected_candidates"),
        ({"candidates": [_chunk(1), _chunk(2), _chunk(3, quarter="Q1")], "answer": f"x {_cite(2)}"}, "scope_respected_chunks"),
        ({"answer": f"x {_cite(3)} {_cite(9, quarter='Q1')}"}, "scope_respected_citations"),
        ({"answer": f"x {_cite(1)}"}, "citations_valid"),  # page 1 was retrieved but dropped by the reranker
        ({"answer": "Margins were stable."}, "citation_present"),
        ({"answer": "   "}, "answer_nonempty"),
        ({"answer": REFUSAL_TEXT}, "refusal_correct"),
        ({"candidates": []}, "stop_stage_correct"),
        ({"extracted": None}, "stop_stage_correct"),
    ],
)
def test_failures(manager_kwargs: dict[str, Any], failed_score: str) -> None:
    result = pipeline.evaluate_case(_case(), FakeManager(**manager_kwargs))
    assert not result.passed
    assert result.scores[failed_score] < 1.0


def test_expected_stop_at_extract() -> None:
    manager = FakeManager(extracted=None)
    result = pipeline.evaluate_case(_case(expect_stop="extract", expected_scope={}), manager)
    assert result.passed and result.details["stopped_at"] == "extract"
    assert manager.calls == ["extract"]
    assert set(result.scores) == {"stop_stage_correct"}


def test_expected_stop_at_retrieve_or_extract() -> None:
    case = _case(expect_stop=["extract", "retrieve"], expected_scope={})
    assert pipeline.evaluate_case(case, FakeManager(candidates=[])).passed
    assert pipeline.evaluate_case(case, FakeManager(extracted=None)).passed
    assert not pipeline.evaluate_case(case, FakeManager()).passed  # ran to completion instead of stopping


def test_not_found_case() -> None:
    case = _case(expect_not_found=True, keywords=[])
    refused = pipeline.evaluate_case(case, FakeManager(answer=REFUSAL_TEXT))
    assert refused.passed and "citation_present" not in refused.scores
    answered = pipeline.evaluate_case(case, FakeManager())
    assert not answered.passed and answered.scores["refusal_correct"] == 0.0


def test_gate_refuses_like_the_pipeline_without_synthesizing() -> None:
    manager = FakeManager(answerable=0.2)
    result = pipeline.evaluate_case(_case(expect_not_found=True, keywords=[]), manager)

    assert "synthesize" not in manager.calls
    assert result.passed
    assert (result.details["answer"], result.details["gated"]) == (REFUSAL_TEXT, True)
    assert result.details["answerable_probability"] == 0.2


def test_unknown_answerability_still_synthesizes() -> None:
    manager = FakeManager(answerable=None)
    result = pipeline.evaluate_case(_case(), manager)
    assert manager.calls[-1] == "synthesize" and result.passed and result.details["gated"] is False


# --- the real dataset ------------------------------------------------------------------------------

def test_pipeline_dataset_is_well_formed() -> None:
    cases = load_cases("pipeline.jsonl")
    assert len(cases) >= 15
    assert {"guardrail", "scoped_fy_quarter", "scoped_fy", "unscoped", "not_found"} <= {c["flow"] for c in cases}

    manifest = json.loads(Path("manifest.json").read_text())["transcripts"]
    ingested = {(t["company"], t["fy"], t["quarter"]) for t in manifest}
    ingested_fys = {(c, fy) for c, fy, _ in ingested}

    for case in cases:
        cid = case["id"]
        assert isinstance(case["question"], str) and case["question"], cid
        stops = pipeline.expected_stops(case)
        scope = case.get("expected_scope", {})
        assert set(scope) <= {"company", "fy", "quarter"}, cid
        if None in stops:
            assert scope.get("company"), f"{cid}: full-run cases must name the expected company"
            company, fy, quarter = scope["company"], scope.get("fy"), scope.get("quarter")
            if fy and quarter:
                assert (company, fy, quarter) in ingested, f"{cid}: {company} {fy} {quarter} not in manifest.json"
            elif fy:
                assert (company, fy) in ingested_fys, cid
        else:
            assert not case.get("expect_not_found"), cid

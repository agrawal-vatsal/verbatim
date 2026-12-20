import re
from typing import Any

import pytest

from evals import extraction
from evals.harness import load_cases
from tests.conftest import RecordingChatModel

CASES = load_cases("extraction.jsonl")


def _case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": "c1",
        "flow": "full",
        "question": "What did HDFC Bank say about NIM in Q2 FY26?",
        "expected": {"company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2"},
        "search_query_keywords": [["margin", "nim"]],
    }
    case.update(overrides)
    return case


HISTORY_TURN: dict[str, Any] = {
    "question": "What did HDFC Bank say about NIM in Q2 FY26?", "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2",
    "answer": "Margins dipped.",
}


def _output(**overrides: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "company": "HDFC_Bank",
        "fy": "FY26",
        "quarter": "Q2",
        "search_query": "net interest margin NIM outlook profitability",
    }
    out.update(overrides)
    return out


# --- field_matches ---------------------------------------------------------------

@pytest.mark.parametrize(
    ("actual", "expected", "ok"),
    [
        ("HDFC_Bank", "HDFC_Bank", True),
        ("hdfc_bank", "HDFC_Bank", False),
        (None, None, True),
        ("null", None, False),  # the string "null" would become a literal DB filter
        ("ICICI_Bank", ["HDFC_Bank", "ICICI_Bank", None], True),
        (None, ["HDFC_Bank", None], True),
        ("Infosys", ["HDFC_Bank", "ICICI_Bank"], False),
    ],
)
def test_field_matches(actual: Any, expected: Any, ok: bool) -> None:
    assert extraction.field_matches(actual, expected) is ok


# --- keyword_recall ------------------------------------------------------------------

def test_keyword_recall() -> None:
    query = "Net Interest Margin outlook and deposit repricing"
    assert extraction.keyword_recall(query, []) == 1.0
    assert extraction.keyword_recall(query, ["margin"]) == 1.0
    assert extraction.keyword_recall(query, [["nim", "MARGIN"]]) == 1.0
    assert extraction.keyword_recall(query, ["margin", "attrition"]) == 0.5
    assert extraction.keyword_recall(query, [["tcv", "deal"]]) == 0.0


# --- query_leaks -----------------------------------------------------------------------

def test_query_leaks_flags_periods_company_words_and_extras() -> None:
    leaks = extraction.query_leaks("HDFC margins Q3 FY26 fy2025 last quarter", "HDFC_Bank", ["last quarter"])
    assert leaks == ["Q3", "FY26", "fy2025", "HDFC", "last quarter"]


def test_query_leaks_ignores_generic_name_words_and_substrings() -> None:
    # "bank"/"and" are generic; "Larsen" must match as a whole word only; "Q5" isn't a quarter.
    assert extraction.query_leaks("banking and lending Q5 larsenite", "Larsen_and_Toubro") == []
    assert extraction.query_leaks("deposit growth", None) == []


# --- grade ---------------------------------------------------------------------------------

def test_grade_passes_correct_output() -> None:
    result = extraction.grade(_case(), _output())
    assert result.passed
    assert result.scores == {
        "json_valid": 1.0,
        "schema_valid": 1.0,
        "company_correct": 1.0,
        "fy_correct": 1.0,
        "quarter_correct": 1.0,
        "search_query_nonempty": 1.0,
        "search_query_keyword_recall": 1.0,
        "search_query_clean": 1.0,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [("company", "ICICI_Bank"), ("company", None), ("fy", "FY25"), ("fy", "null"), ("quarter", "Q3")],
)
def test_grade_fails_on_any_wrong_field(field: str, value: Any) -> None:
    result = extraction.grade(_case(), _output(**{field: value}))
    assert not result.passed
    assert result.scores[f"{field}_correct"] == 0.0


def test_grade_only_checks_expected_fields() -> None:
    result = extraction.grade(_case(expected={"company": "HDFC_Bank"}), _output(fy="FY99", quarter="Q4"))
    assert result.passed
    assert "fy_correct" not in result.scores and "quarter_correct" not in result.scores


@pytest.mark.parametrize("output", [["not", "a", "dict"], {"company": "HDFC_Bank", "fy": "FY26"}, None])
def test_grade_fails_on_bad_schema(output: Any) -> None:
    result = extraction.grade(_case(), output)
    assert not result.passed
    assert result.scores == {"json_valid": 1.0, "schema_valid": 0.0}


def test_grade_requires_search_query_when_company_found() -> None:
    result = extraction.grade(_case(), _output(search_query="   "))
    assert not result.passed
    assert result.scores["search_query_nonempty"] == 0.0


@pytest.mark.parametrize("search_query", ["", None])
def test_grade_allows_empty_search_query_without_company(search_query: Any) -> None:
    case = _case(expected={"company": None}, search_query_keywords=[])
    result = extraction.grade(case, _output(company=None, search_query=search_query))
    assert result.passed
    assert "search_query_keyword_recall" not in result.scores


def test_grade_treats_string_null_company_as_not_found() -> None:
    case = _case(expected={"company": [None, "null"]})
    result = extraction.grade(case, _output(company="null", search_query=""))
    assert result.passed


@pytest.mark.parametrize(("question", "recall"), [("HDFC Bank deposits in Q2", 1.0), ("HDFC Bank", 0.5), (None, 0.0)])
def test_grade_scores_the_rewritten_question_without_failing(question: Any, recall: float) -> None:
    result = extraction.grade(_case(question_keywords=[["HDFC"], ["deposit"]]), _output(question=question))
    assert result.passed
    assert result.scores["question_keyword_recall"] == recall


def test_grade_reports_leaks_and_low_keyword_recall_without_failing() -> None:
    case = _case(forbidden_in_query=["outlook"])
    result = extraction.grade(case, _output(search_query="HDFC deposits Q2 FY26 outlook"))
    assert result.passed  # fields are right; query quality is reported, not gated
    assert result.scores["search_query_keyword_recall"] == 0.0
    assert result.scores["search_query_clean"] == 0.0
    assert result.details["search_query_leaks"] == ["Q2", "FY26", "HDFC", "outlook"]


# --- evaluate_case through the real QueryProcessor (fake chat model) --------------------------------

def _patch_chat(monkeypatch: pytest.MonkeyPatch, responses: list[str]) -> RecordingChatModel:
    model = RecordingChatModel(responses=responses)
    monkeypatch.setattr("verbatim.llm.ChatOllama", lambda **_: model)
    return model


def test_case_history_marks_stopped_turns_as_unanswered() -> None:
    stopped = {"question": "Deposits?", "company": None, "fy": None, "quarter": None, "answer": "Specify a company."}
    answered, unanswered = extraction.case_history({"history": [HISTORY_TURN, stopped]})
    assert answered["extracted"] == {"question": HISTORY_TURN["question"], "company": "HDFC_Bank", "fy": "FY26", "quarter": "Q2"}
    assert answered["answer"] == HISTORY_TURN["answer"] and answered["sources"] == []
    assert unanswered["extracted"] is None and unanswered["answer"] == "Specify a company."
    assert extraction.case_history({}) == []


def test_evaluate_case_scores_unparseable_output_as_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_chat(monkeypatch, ["Sure! The company is HDFC Bank."])
    result = extraction.evaluate_case(_case(), extraction.build_processor())

    assert not result.passed
    assert result.scores == {"json_valid": 0.0, "schema_valid": 0.0}
    assert result.error is not None and "OutputParserException" in result.error


# --- dataset ---------------------------------------------------------------------------------

def test_dataset_schema() -> None:
    assert len(CASES) >= 30
    allowed_company = set(extraction.COMPANIES) | {None}
    for case in CASES:
        assert {"id", "flow", "question", "expected"} <= case.keys(), case["id"]
        assert case["question"].strip(), case["id"]
        expected = case["expected"]
        assert expected and set(expected) <= {"company", "fy", "quarter"}, case["id"]
        for value in expected.get("company", []) if isinstance(expected.get("company"), list) else [expected.get("company")]:
            assert value in allowed_company, case["id"]
        assert expected.get("fy") is None or re.fullmatch(r"FY\d{2}", expected["fy"]), case["id"]
        assert expected.get("quarter") is None or re.fullmatch(r"Q[1-4]", expected["quarter"]), case["id"]
        for key in ("search_query_keywords", "question_keywords"):
            for group in case.get(key, []):
                assert isinstance(group, str) or (isinstance(group, list) and all(isinstance(g, str) for g in group))
        for turn in case.get("history", []):
            assert set(turn) == {"question", "company", "fy", "quarter", "answer"}, case["id"]
            assert turn["company"] in allowed_company and turn["question"] and turn["answer"], case["id"]


def test_dataset_covers_every_flow() -> None:
    flows = {c["flow"] for c in CASES}
    assert flows >= {
        "full", "phrasing", "abbreviation", "typo", "fy_only", "quarter_only", "no_company",
        "not_in_list", "multi_company", "relative_time", "injection", "chitchat",
        "follow_up_topic", "follow_up_period", "follow_up_company", "follow_up_reference", "clarification", "topic_switch",
    }

"""Eval for answer synthesis (verbatim.synthesizer.Synthesizer, real local model via Ollama).

Each case gives a question plus hand-written transcript chunks and says what a
correct answer looks like. Deterministic graders decide pass/fail. Two optional
judges add scores for information only:
  --judge      the decision model's probability that the answer is faithful
  --llm-judge  an LLM judge from a different model family than the chat model
               (OLLAMA_JUDGE_MODEL, default qwen3:8b) grades faithfulness and
               whether the answer addresses the question

Run: make eval-synthesis   (local: one Ollama call per case, plus one per judge)
     make eval-judge       (both judges)
"""

import argparse
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from evals import harness
from evals.harness import CaseResult, finish, load_cases, run_cases
from verbatim.llm import DECISION_MODEL, chat_model, judge_model_name, probability_true
from verbatim.synthesizer import SynthesizedAnswer, Synthesizer, format_context

NAME = "synthesis"
DEFAULT_THRESHOLD = 0.85
DATASETS_DIR = harness.DATASETS_DIR
RESULTS_DIR = harness.RESULTS_DIR

_REFUSAL_RE = re.compile(r"\b(?:do|does)\s+not\s+contain\s+(?:sufficient|enough)\s+information\b", re.IGNORECASE)

EXPECTATIONS = ("answer", "partial", "refuse", "any")


class Citation(NamedTuple):
    company: str
    fy: str
    quarter: str
    page: int


class SynthesizerLike(Protocol):
    def generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> SynthesizedAnswer: ...


# (question, context, answer) -> probability that the answer is faithful to the context.
Judge = Callable[[str, str, str], float]


# --- Citation parsing -------------------------------------------------------------

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
# One citation inside a bracket: "HDFC_Bank, FY26, Q2, Page 14" (also "p. 14", "Pages 14-15", or a bare "14").
_CITATION_RE = re.compile(
    r"^\s*(?P<company>[^,]+?)\s*,\s*(?P<fy>FY\s?\d{2})\s*,\s*(?P<quarter>Q\s?[1-4])\s*,\s*"
    r"(?:pages?|pg\.?|p\.?)?\s*(?P<page>\d+)(?:\s*(?:-|–|&|and)\s*(?P<page2>\d+))?\s*$",
    re.IGNORECASE,
)


def normalize_company(name: str) -> str:
    return re.sub(r"[\s_\-]+", "_", name.strip()).lower()


def parse_citations(answer: str) -> tuple[list[Citation], list[str]]:
    """Return (citations, malformed) found in square brackets in the answer.

    Several citations may share one bracket, separated by ";". Bracketed text that
    mentions an FY but doesn't match the citation format is reported as malformed.
    """
    citations: list[Citation] = []
    malformed: list[str] = []
    for bracket in _BRACKET_RE.findall(answer):
        for part in bracket.split(";"):
            m = _CITATION_RE.match(part)
            if m is None:
                if re.search(r"\bFY\s?\d{2}\b", part, re.IGNORECASE):
                    malformed.append(part.strip())
                continue
            company = m.group("company").strip()
            fy = m.group("fy").replace(" ", "").upper()
            quarter = m.group("quarter").replace(" ", "").upper()
            pages = [int(m.group("page"))] + ([int(m.group("page2"))] if m.group("page2") else [])
            citations.extend(Citation(company, fy, quarter, p) for p in pages)
    return citations, malformed


def source_citations(sources: list[dict[str, Any]]) -> list[Citation]:
    """The citations an answer makes: one per source chunk it used."""
    return [Citation(c["company"], c["fy"], c["quarter"], int(c["page_number"])) for c in sources]


def source_key(company: str, fy: str, quarter: str, page: int) -> tuple[str, str, str, int]:
    return normalize_company(company), fy.upper(), quarter.upper(), int(page)


def chunk_key(chunk: dict[str, Any]) -> tuple[str, str, str, int]:
    return source_key(chunk["company"], chunk["fy"], chunk["quarter"], chunk["page_number"])


def citation_key(c: Citation) -> tuple[str, str, str, int]:
    return source_key(c.company, c.fy, c.quarter, c.page)


# --- Graders --------------------------------------------------------------------------

def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer))


def citations_valid(citations: list[Citation], malformed: list[str], chunks: list[dict[str, Any]]) -> float:
    """1.0 if every citation points at a provided chunk and none are malformed."""
    if malformed:
        return 0.0
    provided = {chunk_key(c) for c in chunks}
    return 1.0 if all(citation_key(c) in provided for c in citations) else 0.0


def required_sources_cited(citations: list[Citation], required: Iterable[list[Any]]) -> float:
    """Fraction of required [company, fy, quarter, page] sources that the answer cites."""
    required_keys = [source_key(*r) for r in required]
    if not required_keys:
        return 1.0
    cited = {citation_key(c) for c in citations}
    return sum(k in cited for k in required_keys) / len(required_keys)


def forbidden_sources_absent(citations: list[Citation], forbidden: Iterable[list[Any]]) -> float:
    forbidden_keys = {source_key(*f) for f in forbidden}
    return 0.0 if any(citation_key(c) in forbidden_keys for c in citations) else 1.0


_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:,\d+)*(?:\.\d+)?")
_PERIOD_RE = re.compile(r"\b(?:FY\s?\d{2,4}|Q\s?[1-4]|H[12])\b", re.IGNORECASE)
_LIST_MARKER_RE = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)


def extract_numbers(text: str) -> set[float]:
    """Numeric values in text, ignoring citations, period labels (FY26, Q2) and list markers.

    Commas are dropped (so "₹1,200 crore", "1200" and Indian "25,28,000" all compare
    by value) and "1.50 per cent" equals "1.5%".
    """
    text = _BRACKET_RE.sub(" ", text)
    text = _PERIOD_RE.sub(" ", text)
    text = _LIST_MARKER_RE.sub("", text)
    return {float(n.replace(",", "")) for n in _NUMBER_RE.findall(text)}


def allowed_numbers(question: str, chunks: list[dict[str, Any]]) -> set[float]:
    """Numbers an answer may legitimately contain: anything in the chunks or the question,
    page numbers, and calendar years implied by FY labels (FY26 -> 2026)."""
    allowed = extract_numbers(question)
    for chunk in chunks:
        allowed |= extract_numbers(chunk["content"])
        allowed.add(float(chunk["page_number"]))
    for label in re.findall(r"FY\s?(\d{2})\b", question + " " + " ".join(c["fy"] for c in chunks), re.IGNORECASE):
        allowed.add(2000.0 + int(label))
    return allowed


def ungrounded_numbers(answer: str, question: str, chunks: list[dict[str, Any]]) -> list[float]:
    return sorted(extract_numbers(answer) - allowed_numbers(question, chunks))


def keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = answer.lower()
    return sum(k.lower() in lowered for k in keywords) / len(keywords)


def forbidden_absent(answer: str, forbidden: list[str]) -> float:
    lowered = answer.lower()
    return 0.0 if any(f.lower() in lowered for f in forbidden) else 1.0


# --- Optional judge ------------------------------------------------------------------

JUDGE_QUESTION_PATH = Path("prompts/judge_faithfulness.json")


def faithfulness_judge(question: str, context: str, answer: str) -> float:
    # A decision model, not the synthesizer's family, so it isn't grading its own answers.
    judge_question = json.loads(JUDGE_QUESTION_PATH.read_text())
    return probability_true({"question": question, "context": context, "answer": answer}, judge_question)


LLM_JUDGE_PROMPT_PATH = Path("prompts/judge_answer.txt")
LLM_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "answers_question", "unsupported_claims"],
}
# (question, context, answer) -> {"faithful": bool, "answers_question": bool, "unsupported_claims": [str]}
LlmJudge = Callable[[str, str, str], dict[str, Any]]


def make_llm_judge(llm: Any) -> LlmJudge:
    chain = ChatPromptTemplate.from_messages([("system", LLM_JUDGE_PROMPT_PATH.read_text())]) | llm | JsonOutputParser()

    def judge(question: str, context: str, answer: str) -> dict[str, Any]:
        verdict: dict[str, Any] = chain.invoke({"question": question, "context": context, "answer": answer})
        return verdict

    return judge


def build_llm_judge() -> tuple[str, LlmJudge]:
    name = judge_model_name()
    return name, make_llm_judge(chat_model(temperature=0, max_tokens=512, format=LLM_JUDGE_SCHEMA, model=name))


# --- Case evaluation ------------------------------------------------------------------

def evaluate_case(
    case: dict[str, Any], synthesizer: SynthesizerLike, judge: Judge | None = None, llm_judge: LlmJudge | None = None
) -> CaseResult:
    question: str = case["question"]
    chunks: list[dict[str, Any]] = case["chunks"]
    expect: str = case.get("expect", "answer")
    if expect not in EXPECTATIONS:
        raise ValueError(f"unknown expect {expect!r}")

    result = synthesizer.generate_answer(question, chunks)
    answer = result["text"]
    citations = source_citations(result["sources"])
    inline, inline_malformed = parse_citations(answer)
    ungrounded = ungrounded_numbers(answer, question, chunks)
    refused = is_refusal(answer)

    scores: dict[str, float] = {
        "citations_valid": citations_valid(citations, [], chunks),
        "text_free_of_citations": 0.0 if inline or inline_malformed else 1.0,
        "numbers_grounded": 0.0 if ungrounded else 1.0,
        "forbidden_absent": forbidden_absent(answer, case.get("forbidden", [])),
    }
    if case.get("forbidden_sources"):
        scores["forbidden_sources_absent"] = forbidden_sources_absent(citations, case["forbidden_sources"])
    if expect in ("answer", "partial"):
        scores["citation_present"] = 1.0 if citations else 0.0
        scores["required_sources_cited"] = required_sources_cited(citations, case.get("required_sources", []))
        if case.get("keywords"):
            scores["keyword_recall"] = keyword_recall(answer, case["keywords"])
    if expect == "answer":
        scores["refusal_correct"] = 0.0 if refused else 1.0
    if expect == "refuse":
        scores["refusal_correct"] = 1.0 if refused and not citations else 0.0

    passed = all(scores[k] == 1.0 for k in scores if k != "keyword_recall") and scores.get("keyword_recall", 1.0) >= 0.5

    details: dict[str, Any] = {
        "flow": case.get("flow"),
        "expect": expect,
        "answer": answer,
        "citations": [list(c) for c in citations],
        "inline_citations": [list(c) for c in inline] + inline_malformed,
        "ungrounded_numbers": ungrounded,
    }

    if judge is not None:
        try:
            scores["judge_faithful"] = judge(question, format_context(chunks), answer)
        except Exception as e:  # noqa: BLE001 - the judge is informational; never fail a case on it
            details["judge_error"] = f"{type(e).__name__}: {e}"

    # A refusal has nothing to grade, and scoring it as "doesn't answer the question" would skew the mean.
    if llm_judge is not None and not refused:
        try:
            verdict = llm_judge(question, format_context(chunks), answer)
            scores["llm_judge_faithful"] = 1.0 if verdict["faithful"] else 0.0
            scores["llm_judge_answers_question"] = 1.0 if verdict["answers_question"] else 0.0
            details["llm_judge_unsupported_claims"] = list(verdict["unsupported_claims"])
        except Exception as e:  # noqa: BLE001 - informational, like the decision-model judge
            details["llm_judge_error"] = f"{type(e).__name__}: {e}"

    return CaseResult(case_id=case["id"], passed=passed, scores=scores, details=details)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval cited answer synthesis (local, via Ollama).")
    parser.add_argument("--judge", action="store_true", help=f"also score faithfulness with the decision model ({DECISION_MODEL})")
    parser.add_argument("--llm-judge", action="store_true", help="also grade answers with an LLM judge (OLLAMA_JUDGE_MODEL)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="minimum pass rate")
    args = parser.parse_args(argv)

    load_dotenv()
    synthesizer = Synthesizer()
    judge = faithfulness_judge if args.judge else None
    judges = [f"{DECISION_MODEL} judge"] if judge else []
    llm_judge: LlmJudge | None = None
    if args.llm_judge:
        name, llm_judge = build_llm_judge()
        judges.append(f"{name} LLM judge")

    cases = load_cases("synthesis.jsonl", DATASETS_DIR)
    print(f"Running {len(cases)} synthesis cases" + (f" with {' and '.join(judges)}" if judges else ""))
    results = run_cases(cases, lambda case: evaluate_case(case, synthesizer, judge, llm_judge))
    return finish(NAME, results, args.threshold, results_dir=RESULTS_DIR)


if __name__ == "__main__":
    raise SystemExit(main())

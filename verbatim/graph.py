"""The query pipeline as a LangGraph StateGraph.

    START -> extract --(no valid company / quarter without FY)--> END
                  \\-> retrieve --(no candidates)--> END
                             \\-> rerank -> check_answerable -> synthesize -> log -> END
                                                     \\--(below threshold)--> refuse --/

The stage functions are passed in (ChatManager passes its bound methods), so this module
only owns the flow: which stage runs next and where the pipeline stops early. Presentation
(printing the answer) stays with the caller.
"""

import warnings
from collections.abc import Callable
from typing import Any, Literal, TypedDict, cast

# Imported first on purpose: on import, langchain_core installs filters that force its own
# deprecation warnings to show. Our narrower ignore below must be added after those to win.
import langchain_core  # noqa: F401

from verbatim.reranker import RerankerResult
from verbatim.synthesizer import REFUSAL_TEXT, SynthesizedAnswer

with warnings.catch_warnings():
    # langgraph's checkpoint serializer triggers a LangChain pending-deprecation warning on
    # import. We don't use checkpointing, and it would print on every CLI start.
    warnings.filterwarnings("ignore", message=".*allowed_objects.*")
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.state import CompiledStateGraph

StopStage = Literal["extract", "retrieve"]


class Turn(TypedDict):
    """One finished exchange in a conversation, kept so later questions can build on it."""

    question: str
    extracted: dict[str, Any] | None  # None when extraction stopped the run
    answer: str                       # what the user was shown: an answer, a refusal or why the run stopped
    sources: list[dict[str, Any]]     # the chunks the answer used; empty when there was no answer


class PipelineState(TypedDict, total=False):
    question: str  # what the user typed
    # Earlier turns of the conversation, oldest first; empty for the first question.
    history: list[Turn]
    # Its "question" is the user's message as a complete question, resolved against the history.
    extracted: dict[str, Any] | None
    candidates: list[dict[str, Any]]
    rerank: RerankerResult
    # None when the decision model was unavailable; the gate then lets synthesis run.
    answerable_probability: float | None
    answer: str
    # The chunks the answer used; empty for a refusal.
    sources: list[dict[str, Any]]
    # Set when the pipeline ends early; absent on a full run.
    stopped_at: StopStage


ExtractFn = Callable[[str, list[Turn]], dict[str, Any] | None]
RetrieveFn = Callable[[dict[str, Any]], list[dict[str, Any]]]
RerankFn = Callable[[str, list[dict[str, Any]]], RerankerResult]
AnswerableFn = Callable[[str, list[dict[str, Any]]], float | None]
SynthesizeFn = Callable[[str, list[dict[str, Any]]], SynthesizedAnswer]
LogFn = Callable[[str, dict[str, Any], list[dict[str, Any]], list[str], list[str], float, float | None], None]
PipelineGraph = CompiledStateGraph[PipelineState, None, PipelineState, PipelineState]


def gate_passes(probability: float | None, threshold: float) -> bool:
    """Whether the answerability gate lets synthesis run. An unknown probability passes."""
    return probability is None or probability >= threshold


def build_pipeline_graph(
    extract: ExtractFn,
    retrieve: RetrieveFn,
    rerank: RerankFn,
    check_answerable: AnswerableFn,
    synthesize: SynthesizeFn,
    log: LogFn,
    *,
    answerable_threshold: float,
) -> PipelineGraph:
    def extract_node(state: PipelineState) -> PipelineState:
        extracted = extract(state["question"], state["history"])
        if extracted is None:
            return {"extracted": None, "stopped_at": "extract"}
        return {"extracted": extracted}

    def retrieve_node(state: PipelineState) -> PipelineState:
        candidates = retrieve(_extracted(state))
        if not candidates:
            return {"candidates": [], "stopped_at": "retrieve"}
        return {"candidates": candidates}

    def rerank_node(state: PipelineState) -> PipelineState:
        return {"rerank": rerank(_extracted(state)["search_query"], state["candidates"])}

    def check_answerable_node(state: PipelineState) -> PipelineState:
        question = _extracted(state)["question"]
        return {"answerable_probability": check_answerable(question, state["rerank"]["chunks"])}

    def synthesize_node(state: PipelineState) -> PipelineState:
        result = synthesize(_extracted(state)["question"], state["rerank"]["chunks"])
        return {"answer": result["text"], "sources": result["sources"]}

    def refuse_node(state: PipelineState) -> PipelineState:
        return {"answer": REFUSAL_TEXT, "sources": []}

    def log_node(state: PipelineState) -> PipelineState:
        result = state["rerank"]
        log(
            state["question"], _extracted(state), result["chunks"],
            result["pre_ce_ids"], result["post_ce_ids"], result["displacement_score"],
            state["answerable_probability"],
        )
        return {}

    def continue_unless_stopped(next_node: str) -> Callable[[PipelineState], str]:
        return lambda state: END if "stopped_at" in state else next_node

    def synthesize_if_answerable(state: PipelineState) -> str:
        return "synthesize" if gate_passes(state["answerable_probability"], answerable_threshold) else "refuse"

    graph = StateGraph(PipelineState)
    graph.add_node("extract", extract_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("check_answerable", check_answerable_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("log", log_node)

    graph.add_edge(START, "extract")
    graph.add_conditional_edges("extract", continue_unless_stopped("retrieve"), ["retrieve", END])
    graph.add_conditional_edges("retrieve", continue_unless_stopped("rerank"), ["rerank", END])
    graph.add_edge("rerank", "check_answerable")
    graph.add_conditional_edges("check_answerable", synthesize_if_answerable, ["synthesize", "refuse"])
    graph.add_edge("synthesize", "log")
    graph.add_edge("refuse", "log")
    graph.add_edge("log", END)
    return graph.compile()


def run_graph(graph: PipelineGraph, question: str, history: list[Turn]) -> PipelineState:
    """Run the pipeline for one question. Each call starts from a fresh state; only `history` carries over."""
    # invoke() is typed as returning dict[str, Any]; the graph's output schema is PipelineState.
    return cast(PipelineState, graph.invoke({"question": question, "history": history}))


def _extracted(state: PipelineState) -> dict[str, Any]:
    extracted = state.get("extracted")
    assert extracted is not None, "stage ran after extraction stopped the pipeline"
    return extracted

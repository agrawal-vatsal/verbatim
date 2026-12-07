import functools
import time
from collections import deque
from collections.abc import Sequence
from typing import Any, Callable, Dict, List, Optional, TypeVar, cast

from dotenv import load_dotenv

# Project Imports
from verbatim.db import Database
from verbatim.graph import PipelineState, Turn, build_pipeline_graph, run_graph
from verbatim.llm import embed_query
from verbatim.processor import QueryProcessor
from verbatim.reranker import LLMReranker, RerankerResult
from verbatim.synthesizer import SynthesizedAnswer, Synthesizer

# Load DATABASE_URL and OLLAMA_* settings from .env
load_dotenv()

# Type variable for the decorator to preserve function signatures
F = TypeVar('F', bound=Callable[..., Any])


def track_latency(func: F) -> F:
    """Decorator to record method execution time in milliseconds."""

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        start_time = time.time()
        result = func(self, *args, **kwargs)

        # Ensure latencies dict exists on the instance
        if not hasattr(self, 'latencies'):
            self.latencies = {}

        self.latencies[func.__name__] = int((time.time() - start_time) * 1000)
        return result

    return cast(F, wrapper)


def format_sources(chunks: List[Dict[str, Any]]) -> str:
    """One entry per transcript, e.g. "HDFC Bank FY26 Q2 (p. 6, 7)"."""
    pages: Dict[tuple[str, str, str], List[int]] = {}
    for c in chunks:
        pages.setdefault((c["company"], c["fy"], c["quarter"]), []).append(int(c["page_number"]))
    return "; ".join(
        f"{company.replace('_', ' ')} {fy} {quarter} (p. {', '.join(map(str, sorted(set(p))))})"
        for (company, fy, quarter), p in pages.items()
    )


class ChatManager:
    # ---------------------------------------------------------
    # Configuration: The Funnel Strategy
    # ---------------------------------------------------------
    CANDIDATE_POOL: int = 20  # Funnel Phase 1
    FINAL_TOP_K: int = 5  # Funnel Phase 2

    WEIGHT_VEC: float = 1
    WEIGHT_KW: float = 1

    # Below this answerability probability the pipeline refuses instead of synthesizing.
    # On evals/datasets/synthesis.jsonl, unanswerable cases scored <= 0.18, the partial case 0.69 and
    # answerable cases >= 0.90. It sits low in that gap because a wrong refusal hides an answer, while
    # a wrong pass still reaches the synthesis prompt's own refusal rule.
    ANSWERABLE_THRESHOLD: float = 0.3

    # How many earlier turns a question can build on.
    HISTORY_TURNS: int = 5

    # ---------------------------------------------------------

    def __init__(self) -> None:
        self.db: Database = Database()
        self.processor: QueryProcessor = QueryProcessor(self.db)
        self.reranker: LLMReranker = LLMReranker()
        self.synthesizer: Synthesizer = Synthesizer()
        self.latencies: Dict[str, int] = {}
        self.search_stats: Dict[str, int] = {}
        self.history: deque[Turn] = deque(maxlen=self.HISTORY_TURNS)
        # Why the current run stopped early, shown to the user and kept in history; empty otherwise.
        self.stop_reason: str = ""
        self.graph = build_pipeline_graph(
            extract=self._extract,
            retrieve=self._retrieve,
            rerank=self._rerank,
            check_answerable=self._check_answerable,
            synthesize=self._synthesize,
            log=self._log_interaction,
            answerable_threshold=self.ANSWERABLE_THRESHOLD,
        )

    @track_latency
    def _extract(self, user_input: str, history: Sequence[Turn] = ()) -> Optional[Dict[str, Any]]:
        """Phase 1: Metadata extraction and guardrails, reading the message in the light of earlier turns."""
        extracted: Dict[str, Any] = self.processor.process_query(user_input, history)

        company: Optional[str] = extracted.get("company")
        if not company or company == "null":
            valid: str = ", ".join(self.db.get_unique_companies())
            self._stop(f"Specify a company. Options: {valid}")
            return None

        if extracted.get("quarter") and not extracted.get("fy"):
            self._stop("Please provide the Financial Year (FY) for that quarter.")
            return None

        return extracted

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        print(f"❌ Error: {reason}")

    @track_latency
    def _retrieve(self, extracted: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Phase 2: Hybrid Retrieval (The 'Fast' Stage)."""
        search_query: str = cast(str, extracted["search_query"])
        query_vector: List[float] = embed_query(search_query)

        candidates: List[Dict[str, Any]] = self.db.search_hybrid_rrf(
            query_text=search_query,
            query_embedding=query_vector,
            company=cast(str, extracted["company"]),
            fy=extracted.get("fy"),
            quarter=extracted.get("quarter"),
            k_limit=20,
            weight_vec=self.WEIGHT_VEC,
            weight_kw=self.WEIGHT_KW,
            final_limit=self.CANDIDATE_POOL
        )

        if candidates:
            overlap = [c for c in candidates if
                       c.get('found_by_vector') and c.get('found_by_keyword')]
            pure_v = [c for c in candidates if
                      c.get('found_by_vector') and not c.get('found_by_keyword')]
            pure_k = [c for c in candidates if
                      c.get('found_by_keyword') and not c.get('found_by_vector')]

            self.search_stats = {
                "overlap": len(overlap),
                "vector_only": len(pure_v),
                "keyword_only": len(pure_k)
            }

        return candidates

    @track_latency
    def _rerank(self, query: str, candidates: List[Dict[str, Any]]) -> RerankerResult:
        """Phase 3: LLM + Cross-Encoder Reranking (The 'Smart' Stage)."""
        return self.reranker.rerank(query, candidates, top_n=self.FINAL_TOP_K)

    @track_latency
    def _check_answerable(self, user_input: str, chunks: List[Dict[str, Any]]) -> Optional[float]:
        """Phase 4a: Answerability gate. Like the reranker, it never blocks an answer on its own failure."""
        try:
            return self.synthesizer.answerable_probability(user_input, chunks)
        except Exception as e:
            print(f"⚠️ Answerability check unavailable, answering anyway: {e}")
            return None

    @track_latency
    def _synthesize(self, user_input: str, chunks: List[Dict[str, Any]]) -> SynthesizedAnswer:
        """Phase 4: Final Synthesis."""
        return self.synthesizer.generate_answer(user_input, chunks)

    def _log_interaction(
            self,
            question: str,
            extracted: Dict[str, Any],
            chunks: List[Dict[str, Any]],
            pre_ce_ids: List[str],
            post_ce_ids: List[str],
            displacement_score: float,
            answerable_probability: Optional[float],
        ) -> None:
        """Phase 5: Telemetry Persistence."""
        total_time: int = sum(self.latencies.values())

        # Safe extraction of the top score
        top_score: Optional[float] = chunks[0].get('rrf_score') if chunks else None

        telemetry: Dict[str, Any] = {
            "question": question,
            "refined_query": extracted.get("search_query"),
            "company_filter": extracted.get("company"),
            "fy_filter": extracted.get("fy"),
            "quarter_filter": extracted.get("quarter"),
            "top_distance": top_score,
            "processing_time_ms": self.latencies.get('_extract', 0),
            "retrieval_time_ms": self.latencies.get('_retrieve', 0),
            "rerank_time_ms": self.latencies.get('_rerank', 0),
            "answerable_time_ms": self.latencies.get('_check_answerable', 0),
            "synthesis_time_ms": self.latencies.get('_synthesize', 0),
            "response_time_ms": total_time,
            "search_overlap_count": self.search_stats.get("overlap", 0),
            "vector_signal": self.search_stats.get("vector_only", 0),
            "keyword_signal": self.search_stats.get("keyword_only", 0),
            "pre_ce_chunk_ids": pre_ce_ids,
            "post_ce_chunk_ids": post_ce_ids,
            "reranker_displacement": displacement_score,
            "answerable_probability": answerable_probability,
        }
        try:
            self.db.log_query(telemetry)
        except Exception as e:
            print(f"⚠️ Telemetry logging failed: {e}")

    def _display_result(self, answer: str, extracted: Dict[str, Any], sources: List[Dict[str, Any]]) -> None:
        """Phase 5: UI Output."""
        company: str = cast(str, extracted.get('company', 'Unknown'))
        fy: str = cast(str, extracted.get('fy', 'All Time'))

        print(f"\n{'=' * 15} VERBATIM RESPONSE {'=' * 15}")
        print(f"Context: {company} | {fy}")
        print("-" * 50)
        print(answer)
        if sources:
            print(f"\nSources: {format_sources(sources)}")
        print(f"{'=' * 50}\n")

    def run_pipeline(self, user_input: str) -> PipelineState:
        """Main Orchestrator: runs the LangGraph pipeline (verbatim/graph.py) and shows the result."""
        self.latencies = {}
        self.stop_reason = ""

        state = run_graph(self.graph, user_input, list(self.history))

        extracted = state.get("extracted")
        if extracted is not None and extracted["question"].strip() != user_input.strip():
            print(f"🔎 Interpreted as: {extracted['question']}")
        if state.get("stopped_at") == "retrieve":
            self.stop_reason = "No relevant data found."
            print(f"⚠️ {self.stop_reason}")
        if "answer" in state and extracted is not None:
            self._display_result(state["answer"], extracted, state.get("sources", []))

        self.history.append(Turn(
            question=user_input,
            extracted=extracted,
            answer=state.get("answer", self.stop_reason),
            sources=state.get("sources", []),
        ))
        return state

    def reset(self) -> None:
        """Start a new conversation: later questions no longer build on earlier ones."""
        self.history.clear()


if __name__ == "__main__":
    manager = ChatManager()
    while True:
        try:
            prompt: str = input("💬 Question: ").strip()
            if prompt.lower() in ['exit', 'quit']:
                break
            if prompt.lower() == 'reset':
                manager.reset()
                print("🧹 Started a new conversation.")
            elif prompt:
                manager.run_pipeline(prompt)
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            # One failed question (e.g. a malformed model reply) shouldn't end the session.
            print(f"❌ Couldn't answer that: {type(e).__name__}: {e}")
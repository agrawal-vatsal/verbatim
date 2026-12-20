import json
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from verbatim.llm import chat_model, probability_true

# The fallback sentence prompts/synthesis.txt tells the model to use; the answerability gate
# returns it verbatim, so both kinds of refusal read the same and the evals detect both.
REFUSAL_TEXT = "The provided transcripts do not contain sufficient information to answer this question."


class SynthesizedAnswer(TypedDict):
    text: str                       # what people read: no citations in it
    sources: list[dict[str, Any]]   # the chunks the answer used, in the order the model listed them


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Number each chunk; the model cites chunks by these numbers, never by writing out a source."""
    return "\n\n".join(
        f"[{i}] {c['company']} {c['fy']} {c['quarter']}, page {c['page_number']}\n{c['content']}"
        for i, c in enumerate(chunks, 1)
    )


def answer_schema(n_chunks: int) -> dict[str, Any]:
    # The enum lets the model name only chunks it was given, so a citation planted in a chunk can't be echoed.
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "sources": {"type": "array", "items": {"type": "integer", "enum": list(range(1, n_chunks + 1))}},
        },
        "required": ["answer", "sources"],
    }


def resolve_sources(numbers: list[Any], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map the model's 1-based chunk numbers to chunks, dropping repeats and anything out of range."""
    valid = [n for n in numbers if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(chunks)]
    return [chunks[n - 1] for n in dict.fromkeys(valid)]


class Synthesizer:
    def __init__(self) -> None:
        self.llm = chat_model(temperature=0.2, max_tokens=1024)
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", Path("prompts/synthesis.txt").read_text()),
                ("user", "Question: {question}")
            ]
        )
        self.answerability_question = json.loads(Path("prompts/answerability.json").read_text())

    def answerable_probability(self, question: str, chunks: list[dict[str, Any]]) -> float:
        """Probability that the chunks hold enough to answer the question, from the decision model."""
        state = {"question": question, "transcript_chunks": format_context(chunks)}
        return probability_true(state, self.answerability_question)

    def generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> SynthesizedAnswer:
        if not chunks:
            return SynthesizedAnswer(text=REFUSAL_TEXT, sources=[])
        # Binding the schema as Ollama's `format` makes Ollama constrain the reply to it.
        chain = self.prompt_template | self.llm.bind(format=answer_schema(len(chunks))) | JsonOutputParser()
        raw: Any = chain.invoke({"question": question, "context": format_context(chunks)})
        return SynthesizedAnswer(text=str(raw["answer"]).strip(), sources=resolve_sources(raw["sources"], chunks))

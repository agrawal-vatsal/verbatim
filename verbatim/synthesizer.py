import json
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from verbatim.llm import chat_model, probability_true

# The fallback sentence prompts/synthesis.txt tells the model to use; the answerability gate
# returns it verbatim, so both kinds of refusal read the same and the evals detect both.
REFUSAL_TEXT = "The provided transcripts do not contain sufficient information to answer this question."


def format_context(chunks: list[dict[str, Any]]) -> str:
    # Each chunk is labelled with the exact citation the prompt asks for. With a looser label
    # ("FY25 Q3"), gemma4 copied the label instead of the requested "[Company, FY, Quarter, Page]".
    return "\n\n".join(
        f"Source: [{c['company']}, {c['fy']}, {c['quarter']}, Page {c['page_number']}]\nContent: {c['content']}"
        for c in chunks
    )


class Synthesizer:
    def __init__(self) -> None:
        self.llm = chat_model(temperature=0.2, max_tokens=1024)

        prompt_path = Path("prompts/synthesis.txt")
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", prompt_path.read_text()),
                ("user", "Question: {question}")
            ]
        )

        self.chain = self.prompt_template | self.llm | StrOutputParser()
        self.answerability_question = json.loads(Path("prompts/answerability.json").read_text())

    def answerable_probability(self, question: str, chunks: list[dict[str, Any]]) -> float:
        """Probability that the chunks hold enough to answer the question, from the decision model."""
        state = {"question": question, "transcript_chunks": format_context(chunks)}
        return probability_true(state, self.answerability_question)

    def generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> str:
        return self.chain.invoke(
            {
                "question": question,
                "context": format_context(chunks)
            }
        )
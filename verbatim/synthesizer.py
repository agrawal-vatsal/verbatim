from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from verbatim.llm import chat_model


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

    def generate_answer(self, question: str, chunks: list[dict[str, Any]]) -> str:
        return self.chain.invoke(
            {
                "question": question,
                "context": format_context(chunks)
            }
        )
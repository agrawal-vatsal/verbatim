from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from verbatim.llm import chat_model

if TYPE_CHECKING:
    from verbatim.db import Database
    from verbatim.graph import Turn


def format_conversation(history: Sequence["Turn"]) -> str:
    """Earlier turns as the extraction prompt shows them: what was asked, its scope, what the user was told."""
    if not history:
        return "(none)"
    blocks = []
    for i, turn in enumerate(history, 1):
        extracted = turn["extracted"]
        if extracted is None:
            asked, scope = turn["question"], "not answered"
        else:
            asked = extracted.get("question") or turn["question"]
            scope = ", ".join(f"{k}={extracted.get(k) or 'null'}" for k in ("company", "fy", "quarter"))
        blocks.append(f"[{i}] User: {asked}\nScope: {scope}\nAssistant: {turn['answer']}")
    return "\n\n".join(blocks)


class QueryProcessor:
    def __init__(self, db: "Database") -> None:
        self.db = db
        self.llm = chat_model(temperature=0, max_tokens=512, format="json")

        # Load prompt from file
        prompt_path = Path("prompts/extraction.txt")
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", prompt_path.read_text()),
                ("user", "{user_input}")
            ]
        )

        # Define the chain
        self.chain = self.prompt_template | self.llm | JsonOutputParser()

    def process_query(self, user_input: str, history: Sequence["Turn"] = ()) -> dict[str, Any]:
        """Scope and search query for the user's message, plus the message as a complete question.

        The first question of a conversation is kept exactly as typed, so a single question behaves
        as it did before conversations existed.
        """
        valid_companies = ", ".join(self.db.get_unique_companies())

        extracted = cast(dict[str, Any], self.chain.invoke(
            {
                "valid_companies": valid_companies,
                "conversation": format_conversation(history),
                "user_input": user_input
            }
        ))
        question = extracted.get("question")
        if not history or not isinstance(question, str) or not question.strip():
            extracted["question"] = user_input
        return extracted
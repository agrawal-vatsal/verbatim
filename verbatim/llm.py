"""Every model Verbatim uses runs in Ollama (OLLAMA_BASE_URL, local by default); this module is the only place they are built."""

import os
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlparse

import ollama
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import SystemOneContent, SystemOneNoulAnswer

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_CHAT_MODEL = "gemma4:12b"
DEFAULT_NUM_CTX = 8192

# Its 1024-dim output must match transcript_chunks.embedding (migrations/0008);
# switching models needs a new migration and a full re-ingest.
EMBED_MODEL = "qwen3-embedding:0.6b"
# Qwen3-Embedding is asymmetric: queries carry a task instruction, documents are embedded as-is.
QUERY_INSTRUCTION = "Given a question about a company's earnings call, retrieve transcript passages that answer it"

# A System One decision model: it answers yes/no questions with a probability instead of text.
DECISION_MODEL = "autotrust-jev:9b"

OutputFormat = Literal["json"] | dict[str, Any] | None


def base_url() -> str:
    """The Ollama server every model runs on: any server you run, never Ollama's hosted service."""
    url = os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"OLLAMA_BASE_URL must be a URL like {DEFAULT_BASE_URL}, got {url!r}")
    if parsed.hostname == "ollama.com" or parsed.hostname.endswith(".ollama.com"):
        raise ValueError(f"OLLAMA_BASE_URL {url!r} is Ollama's hosted service; point it at an Ollama server you run")
    return url


def local_model(name: str) -> str:
    # Ollama's "*-cloud" / ":cloud" tags run on ollama.com, not on the Ollama server Verbatim is configured with.
    if name.partition(":")[2].endswith("cloud"):
        raise ValueError(f"{name!r} is an Ollama cloud model; only models that run locally are allowed")
    return name


def chat_model(*, temperature: float, max_tokens: int, format: OutputFormat = None) -> ChatOllama:
    # Thinking models (gemma4, qwen3) think by default, and thinking tokens count against max_tokens:
    # gemma4 spent all 512 thinking and returned an empty answer. Unbounded, it ran for minutes.
    return ChatOllama(
        model=local_model(os.getenv("OLLAMA_MODEL") or DEFAULT_CHAT_MODEL),
        base_url=base_url(),
        temperature=temperature,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_NUM_CTX))),
        num_predict=max_tokens,
        reasoning=False,
        format=format,
    )


def _embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=local_model(EMBED_MODEL), base_url=base_url())


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embedder().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return _embedder().embed_query(f"Instruct: {QUERY_INSTRUCTION}\nQuery: {text}")


def probability_true(state: SystemOneContent, question: Mapping[str, Any]) -> float:
    """Probability, from the decision model, that a yes/no ("noul") question is true of `state`."""
    response = ollama.Client(host=base_url()).systemone(
        model=local_model(DECISION_MODEL), state=state, questions={"q": question}
    )
    answer = response.answers["q"]
    if not isinstance(answer, SystemOneNoulAnswer):
        raise TypeError(f"expected a yes/no (noul) answer from {DECISION_MODEL}, got {answer.type!r}")
    return answer.noul

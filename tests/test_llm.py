"""verbatim.llm: the only place models are built, and the guard against Ollama cloud models."""

from typing import Any

import pytest

from tests.conftest import FakeDecisionModel
from verbatim import llm


class FakeEmbeddings:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.documents: list[list[str]] = []
        self.queries: list[str] = []
        created.append(self)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.append(texts)
        return [[float(len(t))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.5]


created: list[FakeEmbeddings] = []


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> list[FakeEmbeddings]:
    created.clear()
    monkeypatch.setattr(llm, "OllamaEmbeddings", FakeEmbeddings)
    return created


def test_chat_model_reads_overrides_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:9999")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")

    model = llm.chat_model(temperature=0.3, max_tokens=256)

    assert (model.model, model.base_url, model.num_ctx, model.temperature, model.num_predict) == (
        "llama3.1:8b", "http://localhost:9999", 16384, 0.3, 256
    )
    assert model.reasoning is False  # thinking would spend the max_tokens budget before the answer


@pytest.mark.parametrize("url", [
    "http://localhost:11434", "http://0.0.0.0:11434", "http://host.docker.internal:11434",
    "https://ollama.example.com", "https://notollama.com",
])
def test_uses_the_configured_ollama_url(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    assert llm.chat_model(temperature=0, max_tokens=64).base_url == url


@pytest.mark.parametrize("url", ["localhost:11434", "127.0.0.1:11434", "ftp://127.0.0.1:11434", "http://:11434"])
def test_rejects_an_ollama_url_without_scheme_or_host(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    with pytest.raises(ValueError, match="must be a URL like http://127.0.0.1:11434"):
        llm.base_url()


@pytest.mark.parametrize("url", ["https://ollama.com", "http://OLLAMA.com:11434", "https://api.ollama.com/v1"])
def test_rejects_ollamas_hosted_service(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    with pytest.raises(ValueError, match="Ollama's hosted service"):
        llm.chat_model(temperature=0, max_tokens=64)


@pytest.mark.parametrize("name", ["gpt-oss:120b-cloud", "kimi-k2:1t-cloud", "deepseek-v3.1:cloud"])
def test_rejects_ollama_cloud_models(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", name)
    with pytest.raises(ValueError, match="cloud model"):
        llm.chat_model(temperature=0, max_tokens=64)


def test_embed_documents_sends_text_unchanged(fake_embeddings: list[FakeEmbeddings]) -> None:
    assert llm.embed_documents(["abc", "de"]) == [[3.0], [2.0]]
    (embedder,) = fake_embeddings
    assert embedder.kwargs == {"model": "qwen3-embedding:0.6b", "base_url": llm.DEFAULT_BASE_URL}
    assert embedder.documents == [["abc", "de"]]


def test_embed_query_adds_the_task_instruction(fake_embeddings: list[FakeEmbeddings]) -> None:
    assert llm.embed_query("NIM outlook?") == [0.5]
    assert fake_embeddings[0].queries == [f"Instruct: {llm.QUERY_INSTRUCTION}\nQuery: NIM outlook?"]


NOUL_QUESTION = {"type": "noul", "instructions": "Is it a greeting?", "criteria": {"true": "yes", "false": "no"}}


def test_probability_true_asks_the_local_decision_model(decision_model: FakeDecisionModel) -> None:
    decision_model.probability = 0.83

    assert llm.probability_true("Hello World", NOUL_QUESTION) == 0.83
    assert decision_model.hosts == [llm.DEFAULT_BASE_URL]
    assert decision_model.requests == [
        {"model": llm.DECISION_MODEL, "state": "Hello World", "questions": {"q": NOUL_QUESTION}}
    ]


def test_probability_true_rejects_an_answer_that_is_not_yes_no(decision_model: FakeDecisionModel) -> None:
    decision_model.answer_type = "choice"
    with pytest.raises(TypeError, match="expected a yes/no \\(noul\\) answer"):
        llm.probability_true("x", NOUL_QUESTION)

# CLAUDE.md

Verbatim is a RAG CLI that answers questions about earnings-call transcripts: PDF → pgvector → hybrid search → LLM rerank → cited answer. README.md has the user-facing setup.

## Commands

Run everything from the repo root. Prompts, `manifest.json` and `migrations/` are opened with relative paths, so running from another directory breaks.

Use the Makefile; `make` on its own lists every target.

- `make check`: lint + typecheck + tests. Run it before saying a change is done. A PreToolUse hook also runs it before any `git commit` and blocks the commit if it fails. Fix the reported errors; don't work around the hook. After a `git push` to a branch with an open PR, a PostToolUse hook asks Claude to update that PR's description to cover every commit in it.
- `make test` (offline: no network, DB or Ollama needed). For a subset: `uv run pytest tests/test_reranker.py -k fallback`
- `make typecheck`: mypy strict. A PostToolUse hook in `.claude/settings.json` also runs it after every `.py` edit and reports errors back.

`.claude/settings.json` (tracked) holds only the shared hooks. Permission rules are personal: keep them in `.claude/settings.local.json`, which git ignores.
- `make lint` / `make fix`: ruff, with rules configured in `pyproject.toml`. The code isn't ruff-formatted, so don't run `make format` unless asked; it rewrites most files.
- `make setup`: everything from a fresh clone (deps, Postgres, Ollama + models, download, ingest); safe to re-run. `make models` alone installs/starts Ollama natively and pulls every model `verbatim/llm.py` uses (`scripts/setup_ollama.py`). With a remote `OLLAMA_BASE_URL` (one whose host is not an address of this machine) it installs nothing and pulls the missing models on that server, and fails if the server is unreachable. Ollama stays out of Docker: Docker on a Mac can't use the Apple GPU.
- `make install` (first time, locked deps + `.env` from the template) / `make sync` (after editing dependencies)
- `make db-up` (pgvector on host port **5433**), `make db-init` (pgvector extension + migrations), `make db-check`, `make stats`
- `make chat`, `make download`, `make ingest`: see "Cost and side effects" below
- `make image`: builds the runtime image `verbatim:latest` (`Dockerfile`) and fails if `tests/`, `evals/`, `.env` or pytest got into it. `.dockerignore` is an allowlist: a new runtime folder must be added there and to the `Dockerfile`.

Without make, run scripts as modules (`uv run python -m scripts.x`), not as file paths, because they import `verbatim.*` and each other.

## Tests and evals

Two separate layers:

- **`tests/` (pytest, offline, part of `make check`)**: every module in `verbatim/` and `scripts/`, including each script's `__main__` block, plus the eval graders and datasets. `make test` fails if coverage of `verbatim/` and `scripts/` drops below 90%; `make coverage` writes an HTML report. Shared fakes live in `tests/conftest.py`:
  - `fake_db`: replaces `psycopg.connect`, records SQL and parameters, replays queued `fetchone`/`fetchall` results
  - `RecordingChatModel`: a LangChain fake chat model that records the messages it receives. Patch it over `verbatim.llm.ChatOllama` so the real `chat_model`, prompt files and output parsers still run.
  - `run_main("scripts.x")`: runs a module as `__main__` in-process. Patch dependencies at their source module (`verbatim.db.Database`, not `scripts.x.Database`), because the script re-imports them.
  - `in_tmp_dir`: chdir into a temp dir, for scripts that use relative paths
  - conftest also replaces `load_dotenv` with a no-op, sets a placeholder `DATABASE_URL` and clears `OLLAMA_*`, so tests never read your real `.env` or shell settings
  - For HTTP, use `httpx.MockTransport` (see `tests/test_download.py`)

  Never make real network, DB or LLM calls in `tests/`.
- **`tests/test_db_integration.py` (real Postgres + pgvector)**: runs the real migrations (twice, to prove they're re-runnable) and the `Database` queries against a real DB. Skipped unless `TEST_DATABASE_URL` is set; run with `make test-integration`. It writes rows, so only point it at a throwaway DB, never the dev DB on 5433. CI runs it against a fresh service container.
- **`evals/` (real local LLM calls via Ollama, never in `make check`)**: measure the quality of each LLM step (`make eval-extraction`, `eval-reranking`, `eval-synthesis`) and the whole pipeline against the real DB (`make eval-pipeline`). Datasets are JSONL files in `evals/datasets/`; JSON reports go to `evals/results/` (gitignored). Each module exposes `evaluate_case(case, component)` with the component injected, so its graders and datasets are unit-tested offline in `tests/test_eval_*.py`; the runners (`main`, reports) are not tested and not in the coverage floor. Shared plumbing is in `evals/harness.py`. Ask before running any eval: each one loads models and runs for minutes.

## CI (GitHub Actions)

Both workflows run on every push to any branch; neither needs secrets.
- `.github/workflows/ci.yml`: `make lint`, `make typecheck` and the tests with the 90% coverage floor, as three parallel jobs. The HTML coverage report is uploaded as an artifact.
- `.github/workflows/build.yml`: `uv lock --check`, `uv build`, `docker compose config`, then a pgvector service container for `make db-init`, a second migrate run, and `make test-integration`.

When you add a dependency, commit `uv.lock` too, or the lockfile check fails. Evals are deliberately not in CI: they need Ollama and the models.

## Cost and side effects

By default every model runs in Ollama on this machine, so nothing costs money, but these write to the DB, reach the internet, or run models for a long time. Ask before running them:
- `scripts.chat` (`make chat`): each query embeds with qwen3-embedding, makes three gemma4 calls, and inserts a row into `query_logs`.
- `scripts.ingest_all` (`make ingest`): embeds whole PDFs and inserts into `transcript_chunks`
- `scripts.download_data` (`make download`): downloads from third-party sites (the only network call in the code)
- `make db-init` / `scripts.migrate`: re-applies every migration to the DB. Migration 0008 empties `transcript_chunks` when the embedding column is not yet 1024-dim.
- `make eval*` / `python -m evals.*`: one or more local LLM calls per eval case

**Ollama only.** `verbatim/llm.py` builds every model: chat via `chat_model()`, embeddings via `embed_documents()` / `embed_query()`, all from the Ollama at `OLLAMA_BASE_URL` (localhost by default; any server you run is allowed). `base_url()` requires an `http(s)://` URL and refuses `ollama.com`, Ollama's hosted service, and `local_model()` refuses Ollama `-cloud` models. `make models` installs Ollama only on this machine; for a remote URL it only pulls models on that server. Ruff's `banned-api` rule (TID251, in `pyproject.toml`) rejects imports of cloud model SDKs (`openai`, `langchain_openai`, `google.genai`, ...).

## Architecture

The query pipeline is a LangGraph `StateGraph` built in `verbatim/graph.py` by `build_pipeline_graph(extract, retrieve, rerank, synthesize, log)`. The graph owns only the flow (node order, plus conditional edges that end the run after extract or retrieve, recorded as `stopped_at` in `PipelineState`). The stage functions are passed in: `ChatManager` passes its bound `_extract`/`_retrieve`/... methods, so `@track_latency` and telemetry are unchanged. Call the graph with `run_graph(graph, question, history)`, which returns a typed `PipelineState`, rather than `graph.invoke()`. `history` is the conversation so far as a list of `Turn`s (question, extracted scope, the answer or stop reason shown, sources). `ChatManager.run_pipeline` runs it with the last `HISTORY_TURNS` (5) turns, prints the result, appends the new turn and returns the final state; `reset` (also a CLI command) clears the history, which lives only in memory. LLM calls inside the stages still use LangChain. `evals/pipeline.py` calls the stage methods directly (skipping `log`), so keep those method names stable. The stages:

1. **Extract** (`verbatim/processor.py`): gemma4:12b in Ollama JSON mode with `prompts/extraction.txt` returns JSON `{question, company, fy, quarter, search_query}`. It sees the conversation so far (`format_conversation`), so a follow-up like "And deposits?" inherits company, FY and quarter, and `question` is the message rewritten as a complete standalone question. On the first turn `question` is always the message as typed. The answerability gate and synthesis get `extracted["question"]`; `query_logs.question` keeps what the user typed. The list of valid companies comes from the DB. The pipeline stops if the company is missing, or if a quarter is given without an FY.
2. **Retrieve** (`Database.search_hybrid_rrf` in `verbatim/db.py`): one SQL query with a vector CTE (pgvector `<=>`) and a keyword CTE (Postgres FTS on the generated `fts_tokens` column), fused by weighted RRF (k=60). Returns `CANDIDATE_POOL` (20) chunks.
3. **Rerank** (`verbatim/reranker.py`): gemma4:12b, RankGPT-style, with `prompts/reranking.txt`; Ollama constrains the output to a JSON array of indices (`RANKING_SCHEMA`). Keeps the top `FINAL_TOP_K` (5) and falls back to RRF order on any error. `_weighted_displacement` measures how far the reranker moved chunks (0 = RRF order kept, 1 = maximum reorder).
4. **Synthesize** (`verbatim/synthesizer.py`): gemma4:12b with `prompts/synthesis.txt` returns JSON `{answer, sources}` via Ollama structured output (`answer_schema`). `answer` is plain conversational text with no citations; `sources` are the numbers of the chunks it used, and the schema's enum only allows numbers of chunks it was given. `generate_answer` returns a `SynthesizedAnswer` (`text`, `sources` as chunk dicts); the CLI prints the sources on their own line (`format_sources`).
5. **Log** (`Database.log_query`): writes to `query_logs` the per-stage latencies (from `@track_latency`, keyed by method name), the retrieval-signal counts, the chunk IDs before and after reranking, and the displacement score. `scripts/stats.py` reads them back.

Ingestion (`scripts/ingest_data.py`, `scripts/ingest_all.py`): pdfplumber reads each page → `RecursiveCharacterTextSplitter(800, 100)` → `qwen3-embedding:0.6b` (1024-dim, documents embedded as-is; queries get an instruction prefix in `embed_query`) → `COPY` into `transcript_chunks`. Changing the embedding model needs a new migration for the column size and a full re-ingest. Company, FY and quarter come only from the filename `Company_FYXX_QX.pdf`, and the company part may contain underscores. Ingestion skips any (company, fy, quarter) already in the DB.

## Conventions

- mypy runs in `strict` mode, so every function needs full type hints. Add untyped third-party modules to `[[tool.mypy.overrides]]` in `pyproject.toml`.
- Config comes from `.env` via python-dotenv (`DATABASE_URL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`). Never read or print `.env`.
- Prompt text lives in `prompts/*.txt`, not in Python. LangChain templates and the reranker's `str.format` both treat `{name}` as a placeholder, so literal braces must be doubled (`{{ }}`).
- DB access is raw SQL through psycopg 3 with `%s` parameters, and each `Database` method opens its own connection.

## Migrations

- To change the schema, add `migrations/000N_description.sql`. Never edit a migration that has already been applied; add a fix-up migration instead (as 0006 does).
- `scripts/migrate.py` has no tracking table. It re-runs **every** migration on each run, in a single transaction, so every migration must be safe to re-run (`IF NOT EXISTS` and similar).
- When the schema changes, update the column lists in `Database.log_query` and `Database.get_system_stats` to match.

## Known quirks (ask before "fixing")

- The `pre_ce_*` / `post_ce_*` names refer to a cross-encoder, but the reranker is an LLM. The names stay for schema compatibility.
- `query_logs.top_distance` actually stores the top chunk's `rrf_score` (higher is better), but `scripts/stats.py` displays it as a distance (lower is better).
- The README says weights are 70/30 vector/keyword. The code uses `WEIGHT_VEC = WEIGHT_KW = 1`.

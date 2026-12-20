---
name: verbatim-artifacts
description: Create shareable artifacts about the Verbatim RAG system - architecture and pipeline diagrams, the database schema, eval reports and observability dashboards - grounded in this repo's code and data, then publish them as claude.ai Artifacts. Use when the user asks to diagram, visualize, map, explain or report on Verbatim (its architecture, LangGraph pipeline, ingestion, schema, a query's path, eval results or stats), or to turn any of those into a page, artifact or something to share.
---

# Verbatim artifacts

Turn this repository into artifacts people can open and share. Every fact in an artifact comes from the code, the migrations, `evals/results/` or the database; never invent components, numbers or results.

## 1. Pick the artifact

| Request | Artifact | How to build it |
|---|---|---|
| System or component map | Architecture diagram | Archify `architecture` (section 2) |
| How one question flows through the pipeline | Pipeline diagram | Archify `workflow` from `verbatim/graph.py`; `sequence` for one request across components |
| Ingestion (PDF to vectors) | Data-flow diagram | Archify `dataflow` from `scripts/ingest_data.py` and `scripts/ingest_all.py` |
| Database tables | ERD | Archify `erd` from `migrations/*.sql` (apply them in order; later files alter earlier tables) |
| Eval results | Report page | Hand-built page (section 3) |
| Latency, retrieval-signal and reranker stats | Dashboard page | Hand-built page (section 3) |
| A question answered as a page | Explainer | Archify `explainer` |

If the request fits none of these, build a page as in section 3.

## 2. Diagrams: use Archify when it's installed

Check whether Archify is available: the `archify` skill appears in your skill list, or `~/.claude/skills/archify/bin/archify.mjs` exists and `node` is on the PATH.

**Archify available.** Invoke the `archify` skill and follow its instructions exactly. It owns authoring, validation and delivery, and it writes to `.archify/` (gitignored). Give it:
- the diagram type from the table above
- repository evidence: the source files to trace, and `--repo-root` set to this repo so nodes link to code
- the facts below, so the diagram uses this project's real names

Facts to trace in the code (re-read the code first; it is the source of truth, not this list):
- Query pipeline: a LangGraph `StateGraph` in `verbatim/graph.py`: extract → retrieve → rerank → check_answerable → synthesize or refuse → log. Conditional edges end the run after extract (no valid company, or a quarter without an FY) and after retrieve (no candidates); neither early stop is logged. `ChatManager` in `scripts/chat.py` supplies the stage functions and prints the answer.
- Models: every model runs in Ollama on this machine and is built in `verbatim/llm.py`. Take the model names (chat, embedding, decision, eval judge) from its constants. `OLLAMA_MODEL` can override the chat model, so label it as the default.
- Extract: `verbatim/processor.py`, chat model, `prompts/extraction.txt`
- Retrieve: `Database.search_hybrid_rrf` in `verbatim/db.py`, embeds the search query, then runs one SQL query fusing pgvector cosine search and Postgres full-text search with weighted RRF
- Rerank: `verbatim/reranker.py`, chat model, `prompts/reranking.txt`; falls back to RRF order on any error
- Answerability gate: `Synthesizer.answerable_probability` in `verbatim/synthesizer.py`, decision model, `prompts/answerability.json`. Below `ChatManager.ANSWERABLE_THRESHOLD` the `refuse` node returns a fixed refusal and synthesis is skipped. If the decision model is unavailable, synthesis runs ungated.
- Synthesize: `verbatim/synthesizer.py`, chat model, `prompts/synthesis.txt`; returns the answer text and, separately, the chunks it used as sources
- Log: `Database.log_query` writes per-stage latencies, reranker displacement and the answerability probability to `query_logs`; `scripts/stats.py` reads them back
- Storage: Postgres 16 + pgvector (`docker-compose.yaml`, port 5433), tables `transcript_chunks` and `query_logs`
- External services: none when answering questions. `scripts/download_data.py` fetches the PDFs listed in `manifest.json` from third-party sites, and setup pulls the models (`scripts/setup_ollama.py`).

Before sharing an Archify diagram, look at it: run `node ~/.claude/skills/archify/bin/archify.mjs visual-check <html> --summary --require-provenance --out-dir <folder>/visual-check` and read one screenshot. Passing gates prove the layout is valid, not that it reads well. Node `tag`s are easy to miss at desktop zoom, so put behavior-changing conditions (early stops, fallbacks) in a card as well.

Report what the diagram leaves out (for example evals, CI or the CLI scripts) when a reader might expect it.

**Archify not available.** Load the `artifact-diagramming` skill, or the artifact server's `guide` (topic `diagrams`), whichever this session has, and draw the diagram as inline SVG in a page built as in section 3. Say in your reply that Archify wasn't used. Don't install Archify or Node yourself; offer it instead (`npx skills add https://archify.si --skill archify --agent claude-code --global --copy` needs Node).

## 3. Pages: eval reports and dashboards

Load the `artifact-design` skill, or the artifact server's `guide` (topics `pages` and `design`), before writing the page, and `dataviz` before any chart. Write the HTML to `.artifacts/<slug>.html` (gitignored).

- **Eval report.** Read the newest file per eval in `evals/results/` (`<timestamp>_<eval>.json`: `summary` plus per-case `results` with `scores`, `details`, `error`). Show the pass rate against `summary.threshold`, each score, and the failing cases with their reason. Separate quality failures from infrastructure errors: if Ollama wasn't running, a model wasn't pulled, or the database was unreachable, the case never ran, so label it not evaluated rather than failed. Look in `error`, and for reranking in `details.model_calls[].error`, because the reranker catches its own errors. An output-parsing error is a real failure: the model ran and returned bad output. A run stops after three identical errors in a row, so compare `summary.cases` with the dataset in `evals/datasets/` and report skipped cases. Judge scores (`judge_*`, `llm_judge_*`) are informational and never decide a pass. No results file means no report; say which `make eval-*` to run (it loads local models and runs for minutes, so don't run it unasked).
- **Observability dashboard.** The data comes from `Database.get_system_stats()` (what `make stats` prints, last 24 hours); it needs the database (`make db-up`). `top_distance` actually stores the top RRF score (higher is better) even though `scripts/stats.py` labels it a distance; label it correctly. `query_logs.question` holds users' questions: ask before putting raw questions in an artifact; aggregates are fine.

## 4. Publish

Use the Artifact tool, or the artifact server's `publish_files`, when one is available:
- An Archify diagram is already a finished standalone page. Read the whole generated HTML before publishing it, then publish that file with `icon` `diagram` and, if the tool takes one, a short `description`. Don't rewrite Archify's HTML. These pages are large (about 0.9 MB, mostly Archify's inline viewer script), so the read is costly: first give the user the local file, then ask whether to publish. Before reading, confirm the page is self-contained (no `<script src>`, no `fetch`/XHR/WebSocket) and that every embedded `data:` URI is a font.
- A page from section 3: publish `.artifacts/<slug>.html` with an `icon` such as `chart` or `report`.
- To update an artifact made earlier in the conversation, republish it (the same file path, or the same `slug`) so it keeps its URL.

Without either, give the absolute path to the local HTML file instead.

Never put secrets in an artifact: no `.env` values, API keys or connection strings with passwords (the docker-compose default is fine to name, never to embed as a working credential).

## 5. Reply

Lead with the link and a descriptive title. Add one or two sentences on the key takeaway when the user wants to understand the system, and state the abstraction level or anything deliberately left out. Don't recap commands or validation steps; if asked, say in one line what was checked (for example "Archify's automated checks passed; not visually reviewed").

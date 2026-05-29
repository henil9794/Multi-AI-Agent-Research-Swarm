# Multi-Agent Research Swarm

A production-ready **multi AI-agent research system** built with **LangGraph** and
**LangChain**. Four specialized agents autonomously retrieve, store, synthesize,
and verify academic research from live web sources and a local ChromaDB vector
store. All LLM calls route through **OpenRouter**; live web search uses **Tavily**.

---

## Why it's interesting

- **3-tier cascading retrieval** that never hard-fails: ChromaDB → live web
  (Tavily + arXiv + Semantic Scholar) → LLM knowledge fallback.
- **Self-auditing**: a dedicated Auditor agent fact-checks every claim against
  its sources, flags hallucinations, and produces per-claim trust scores.
- **Self-improving memory**: the Archivist embeds every newly retrieved document
  into ChromaDB, so repeated/related queries increasingly hit the fast Tier 1.
- **Graceful degradation**: PostgreSQL and Redis are optional — if they're down,
  the pipeline logs a warning and still produces a report.

---

## Architecture

```
                         ┌─────────────────────────────────────────┐
                         │            LangGraph StateGraph           │
                         │                                           │
   query ──▶  Scout ──▶ Archivist ──▶ Synthesizer ──▶ Auditor ──▶ END
                │            │              │             │
                │            │              │             └─ verifies claims,
                │            │              │                scores citations,
                │            │              │                builds final report
                │            │              └─ LLM summary + key findings
                │            └─ embeds new docs into ChromaDB
                └─ 3-tier cascading retrieval
                     Tier 1: ChromaDB vector search
                     Tier 2: Tavily + arXiv + Semantic Scholar
                     Tier 3: LLM knowledge fallback
```

### The four agents

| Agent | Role | Output |
|-------|------|--------|
| **Scout** | Retrieval via the 3-tier cascade | `retrieved_documents`, `retrieval_tiers_used` |
| **Archivist** | Embeds & stores docs in ChromaDB | `embedded_doc_ids` |
| **Synthesizer** | LLM summary + key findings | `draft_summary`, `key_findings` |
| **Auditor** | Verifies claims, flags hallucinations | `audit_result`, `final_report` |

---

## Project layout

```
research_swarm/
├── main.py                  # CLI entrypoint (+ --preload)
├── api.py                   # Optional FastAPI server
├── config/settings.py       # Env-driven configuration
├── agents/                  # Scout, Archivist, Synthesizer, Auditor
├── graph/                   # ResearchState, nodes, StateGraph workflow
├── retrieval/               # tier1_chromadb, tier2_web, tier3_llm, cascade
├── database/                # chromadb_client, postgres, redis_client, migrations
├── models/schemas.py        # Pydantic data models
├── utils/                   # llm_client, embeddings, logger, json_utils, preload
└── tests/                   # retrieval, agents, workflow
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY and TAVILY_API_KEY

# 3. (Optional) Start PostgreSQL and Redis via Docker
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=password postgres:16
docker run -d -p 6379:6379 redis:7

# 4. (Optional) Apply the SQL schema
psql "$DATABASE_URL" -f database/migrations/init.sql
#   ...or let the ORM create tables on first run via database.postgres.init_db()

# 5. Run the swarm
python main.py "transformer architectures in natural language processing"
```

### Seeding the vector store (cold start)

Preload arXiv papers into ChromaDB so the first queries can hit Tier 1:

```bash
python main.py --preload                       # ~500 papers
python main.py --preload-limit 200 "my query"  # seed 200, then run a query
```

### Running the API

```bash
uvicorn api:app --port 8000
# Swagger UI:  http://127.0.0.1:8000/docs
```

Canonical, versioned, CORS-enabled API (the same contract a future React
dashboard would use):

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/health` | liveness |
| `POST` | `/api/v1/chat` | run a chat turn, **streamed as SSE** |
| `GET`  | `/api/v1/conversations` | list recent conversations |
| `GET`  | `/api/v1/conversations/{id}` | full transcript |
| `GET`  | `/api/v1/sessions/{id}` | stored research report |
| `POST` | `/api/v1/research` | one-shot, non-streaming run |

### Chat interface (Chainlit)

The chat UI is a thin client of the API above — it streams the swarm's
agent-by-agent progress, then shows the answer with an audit scorecard and
citations. Start **both** processes:

```bash
# terminal 1 — the API
uvicorn api:app --port 8000

# terminal 2 — the chat UI
chainlit run chat_app.py --port 8001
```

Then open **http://localhost:8001** in your browser.

The UI talks to the API at `http://localhost:8000` by default; override with the
`API_BASE_URL` env var. An intent router keeps chat cheap: greetings get a quick
reply, follow-ups ("make it shorter", "what were the sources?") are answered
from the last report, and only genuine research questions run the full swarm.

### Running tests

```bash
pytest -q
```

The tests fully mock the network, LLM, Redis, and PostgreSQL, so they run
offline and deterministically.

---

## API keys

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENROUTER_API_KEY` | ✅ | LLM calls (chat + embeddings) via OpenRouter |
| `TAVILY_API_KEY` | ✅ | Live web search (Tier 2) |
| `DATABASE_URL` | optional | PostgreSQL persistence (defaults to localhost) |
| `REDIS_URL` | optional | Redis state caching (defaults to localhost) |

Get keys at:
- OpenRouter — https://openrouter.ai/keys
- Tavily — https://app.tavily.com

> **Note on embeddings:** OpenRouter does **not** serve a general embeddings
> endpoint, so Tier-1 vector search uses a pluggable local embedder instead.
> The default (`embedding_provider = "chromadb"`) is ChromaDB's built-in ONNX
> `all-MiniLM-L6-v2` model (384-dim, no API key, runs offline; the ~80MB model
> downloads on first use). Alternatives selectable in `config/settings.py`:
> `"openai"` (needs `OPENAI_API_KEY`), `"sentence_transformers"` (needs torch),
> or `"openrouter"`. If the chosen provider errors, a deterministic local
> hashing fallback keeps the pipeline running (disable via
> `embedding_use_local_fallback = False`).
>
> **Important:** the embedding dimension is fixed per ChromaDB collection. If you
> switch providers (different dim), delete `./chroma_store` first to avoid a
> dimension-mismatch error, then re-archive/`--preload`.

---

## Configuration

All settings live in `config/settings.py` and can be overridden via environment
variables / `.env`. Notable knobs:

- `openrouter_model` — primary LLM (default `anthropic/claude-sonnet-4.5`)
- `chromadb_similarity_threshold` — Tier 1 cutoff (default `0.72`)
- `tavily_max_results`, `max_docs_per_query` — retrieval breadth
- `redis_ttl_seconds` — cached-state lifetime
- `audit_confidence_threshold` — auditor strictness

---

## Example output

```
╭───────────────── Research Query ─────────────────╮
│ transformer architectures in NLP                  │
╰───────────────────────────────────────────────────╯
╭──────────────────── Summary ─────────────────────╮
│ The Transformer architecture, introduced in 2017, │
│ replaced recurrence with self-attention ...        │
╰───────────────────────────────────────────────────╯
              Key Findings
┏━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ #  ┃ Finding                                     ┃
┡━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ 1  │ Self-attention enables parallel computation │
│ 2  │ Positional encodings inject sequence order  │
└────┴─────────────────────────────────────────────┘
╭──────────────────── Audit Results ───────────────────╮
│ Trust score: 92%  |  Verified: 6  |  Hallucinated: 0  │
│ Tiers used: [1, 2]                                     │
╰────────────────────────────────────────────────────────╯
```

## Future enhancements

- Auditor-driven retry loop
- Query decomposition
- Reranking + full-text citations
- Evaluation harness & tracing
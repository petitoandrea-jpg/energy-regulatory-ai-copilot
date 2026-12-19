# Energy & Regulatory AI Copilot

[![CI Pipeline](https://github.com/petitoandrea-jpg/energy-regulatory-ai-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/petitoandrea-jpg/energy-regulatory-ai-copilot/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL%2016-pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**RAG + agentic microservice** for the **Italian electricity market and regulatory domain** (ARERA, GME, Terna, EU REMIT II), built as a **portfolio project**. It is the AI layer complementing my upstream Data & Analytics Engineering platform ([`italy-energy-analytics-platform`](https://github.com/petitoandrea-jpg/italy-energy-analytics-platform)).

> **Status and scope (read first):** the default mode is **deterministic and needs no API keys**: answers are *extractive* (sentences copied from retrieved text, with citations), and the "dense" vectors come from a *hashed lexical embedder*, not a learned model. A real LLM and real embeddings can be plugged in (see below). The benchmark is small and written by the author, so its numbers are indicative, not production evidence. The corpus consists of short summaries, not official texts (see [`docs/SOURCES.md`](docs/SOURCES.md)). This is not regulatory or legal advice.

> **Live Evaluation Dashboard & Interactive OpenAPI / Swagger Portal:** [Explore the live AI Evaluation & API Portal](https://petitoandrea-jpg.github.io/energy-regulatory-ai-copilot/)

---

## Business Problem & System Capabilities

Energy pricing analysts, risk managers, and regulatory compliance teams in Italy operate across dense rules (ARERA F1/F2/F3 time bands, 2025 PUN-to-zonal pricing reform, Terna TIDE imbalance settlement, Capacity Market Reliability Options, and REMIT II obligations) while simultaneously running quantitative margin simulations. Generic LLM wrappers fail because they hallucinate legal thresholds, miscalculate weighted margins, and lack measurable quality gates.

This project addresses those gaps with four design pillars:

1. **Hybrid Retrieval on PostgreSQL 16 + `pgvector`:** Combines dense cosine similarity (**HNSW index**) with lexical full-text search (**GIN `tsvector`** / BM25) via **Reciprocal Rank Fusion (RRF)** so exact regulatory acronyms (`F1`, `MGP`, `DE-LU`, `TIDE`, `UMM`) and semantic queries both rank accurately.
2. **Stateful Multi-Step Agentic Workflow (`Plan → Tool Calls → Verify → Synthesize`):** Delegates arithmetic and calendar logic to deterministic Python tools (`calculate_retailer_margin` and `classify_arera_band` with Italian public holidays), so arithmetic and calendar logic never depend on an LLM.
3. **Hallucination Guardrails & Abstention Gate:** Enforces a heuristic retrieval confidence gate (hand-tuned weights, not statistically calibrated), verifies every inline `[doc_id#cXX]` citation and every number in the answer against the retrieved chunks, abstains when the question mentions names, acronyms or years absent from the evidence, and blocks credential/SCADA extraction prompts with a keyword list.
4. **Statistical Evaluation Harness & CI Quality Gate:** Benchmarks **Hybrid vs Dense vs Lexical** retrieval across 16 curated cases (12 regulatory + 4 adversarial), plus two harder informational sets, with Recall@5, MRR, NDCG@5, Grounded Rate, Citation Validity, Abstention Accuracy, and paired Bootstrap 95% CI inside **GitHub Actions** against a live `pgvector/pgvector:pg16` container.

---

## Architecture

```mermaid
flowchart LR
    A[Curated Regulatory Corpus<br/>ARERA · GME · Terna · REMIT] --> B[Structure-Aware Chunker<br/>SHA-256 Idempotent Upsert]
    B --> C[(PostgreSQL 16 + pgvector<br/>HNSW Vector + GIN tsvector)]
    U[Client / Analyst] --> D[FastAPI Microservice<br/>Pydantic v2 · Request Tracing]
    D --> E[Hybrid Retriever<br/>Dense + Lexical RRF]
    C <--> E
    E --> F[Hallucination Guardrail<br/>Confidence Gate & Abstention]
    F --> G[Grounded Synthesizer<br/>Local Deterministic / OpenAI API]
    D --> H[EnergyCopilotAgent<br/>Plan → Tools → Verify → Synthesize]
    H --> I[Deterministic Tools<br/>Margin Simulator · ARERA Band]
    G --> J[LLMOps Telemetry<br/>p50/p95 Latency · Token Cost]
    C --> K[GitHub Actions CI/CD<br/>pytest · pgvector · Eval Quality Gate]
    K --> L[GitHub Pages<br/>Live Eval Dashboard & Swagger UI]
```

---

## Benchmark results

**Main set (16 cases, gates the CI).** Default deterministic mode.

| Retrieval Strategy | Recall@5 | MRR | NDCG@5 | Grounded Rate | Citation Validity | Fact Coverage | Adversarial Abstention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid RRF (Vector + Lexical)** | **100.0%** | **1.000** | **1.000** | **100.0%** | **100.0%** | **85.4%** | **100.0%** |
| Dense Only (hashed-lexical 384-d) | 100.0% | 1.000 | 1.000 | 91.7% | 100.0% | 77.1% | 100.0% |
| Lexical Only (BM25 / GIN FTS) | 100.0% | 1.000 | 1.000 | 100.0% | 100.0% | 80.8% | 100.0% |

**Harder sets (hybrid mode, informational, not gating).**

| Set | Cases | Recall@5 | MRR | Fact Coverage | Abstention Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `golden_qa_hard.json` | 12 | 100.0% | 1.000 | 76.0% | 100.0% (25.0% before the entity rule) |
| `golden_qa_holdout.json` | 10 | 80.0% | 0.800 | 80.0% | 80.0% (40.0% before the entity rule) |

**How to read these numbers**
- The corpus has 10 documents, so retrieval saturates: Recall@5 and MRR hit 100% for every strategy and do not discriminate between them.
- With the default extractive generator, *grounded rate* and *citation validity* are high largely by construction (the answer is copied from the evidence). They do not show how a real LLM would behave.
- `hard` was used while developing the abstention rule, so it is no longer held-out. `holdout` was written before the rule and measured before and after: abstention rose from 40% to 80%.
- On the `hard` set the *dense-only* strategy is much weaker than hybrid (fact coverage about 29% against 76%): another sign that the default dense vectors are lexical, not semantic.
- Fact coverage moved slightly after the corpus fact-check (see `docs/SOURCES.md`), because the corpus text changed.
- Known failures on `holdout`: a question about a *live* value ("current PUN Index GME") is answered instead of refused, and an Italian question against the English corpus fails retrieval with the default lexical embedder.

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness probe with `X-Request-ID` and `X-Process-Time-Ms` middleware headers |
| `GET` | `/ready` | Readiness probe reporting vector backend (`pgvector` or `in-memory`) and indexed corpus stats |
| `POST` | `/api/v1/documents/ingest` | Idempotent document chunking, embedding, and `SHA-256` upsert |
| `POST` | `/api/v1/query` | Hybrid / Dense / Lexical RAG with inline citations, confidence report, and abstention guardrail |
| `POST` | `/api/v1/agent/ask` | Multi-step agent combining regulatory RAG with deterministic ARERA & retailer margin calculators |
| `GET` | `/api/v1/metrics/telemetry` | Aggregated LLMOps telemetry (p50/p95 latency, grounding ratio, token spend) |

---

## Quickstart

### 1. Run with Docker Compose (FastAPI + PostgreSQL 16 `pgvector`)
```bash
cp .env.example .env
docker compose up --build
```
Open Swagger UI at `http://localhost:8000/docs`.

### 2. Run Locally (Zero-Key Deterministic Mode)
```bash
pip install -e ".[dev]"
uvicorn copilot.api.main:app --reload
```

### 3. Run Quality Checks, Evaluation Gate & Static Portal
```bash
ruff check src tests
pytest -v
python -m copilot.evaluation.run_eval --strict --output artifacts/eval_report.json
python -m copilot.docs_portal.build_portal --output site
```

### 4. Optional: real embeddings (multilingual, 384-d)
```bash
pip install -e ".[st]"
EMBEDDING_PROVIDER=sentence-transformers uvicorn copilot.api.main:app
```
The optional provider is not exercised in CI, so run the evaluation yourself before trusting it.

---

## Plugging In Any OpenAI-Compatible LLM (Optional)

The platform runs **100% deterministically with zero API keys** for reproducible testing and CI. To switch to **OpenAI, Azure OpenAI, Groq, or Ollama**, configure `.env`. The real-LLM path is not covered by the CI evaluation, so measure it before relying on it:
```env
EMBEDDING_PROVIDER=openai
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key_here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

---

## Repository Structure

```text
energy-regulatory-ai-copilot/
├── .github/workflows/
│   ├── ci.yml                     # Ruff + pytest + live pgvector:pg16 + Strict Eval Gate
│   └── pages.yml                  # Auto-builds & deploys Live Eval Dashboard + OpenAPI Portal
├── data/
│   ├── corpus/                    # 10 curated Italian energy market & ARERA regulatory docs
│   └── eval/                      # golden_qa.json (16, gating) + golden_qa_hard / _holdout (informational)
├── sql/
│   └── 001_init_pgvector.sql      # PostgreSQL 16 + pgvector HNSW, GIN tsvector, telemetry DDL
├── src/copilot/
│   ├── api/                       # FastAPI app factory, middleware, dependency container
│   ├── agent/                     # Stateful agent workflow & deterministic Python tools
│   ├── docs_portal/               # Static GitHub Pages benchmark + Swagger UI generator
│   ├── evaluation/                # IR metrics, paired bootstrap CI, strict quality gate CLI
│   ├── generation/                # Grounded synthesizer, OpenAI client, hallucination guardrails
│   ├── ingestion/                 # Structure-aware chunker & Markdown frontmatter loader
│   ├── observability/             # Structured JSON logging & p50/p95 token telemetry tracker
│   └── retrieval/                 # Embeddings, BM25, RRF fusion, InMemory & pgvector stores
├── tests/                         # Unit, RAG guardrail, agent, FastAPI, & live pgvector tests
├── docs/SOURCES.md                # corpus provenance (to be completed with official URLs)
├── CHANGELOG.md
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Known limitations

- **Corpus:** 10 short documents written for this project, possibly simplified; sources still to be linked.
- **Embeddings (default):** hashed lexical features with a hand-written synonym map, not semantic. Cross-language (Italian) retrieval is weak in this mode.
- **Generation (default):** extractive, no LLM; fact coverage is limited by which sentences are picked.
- **Confidence:** heuristic weights and a threshold (0.36) tuned on a small set. Live-value questions ("current price") are not detected as out of scope.
- **Security:** the blocklist is a keyword list; `/api/v1/documents/ingest` is open unless `INGEST_API_KEY` is set; CORS is `*` unless `CORS_ALLOW_ORIGINS` is set. Demo settings, not a hardened deployment.
- **Band weights:** `DEFAULT_PORTFOLIO_WEIGHTS` (36/28/36) is an assumed consumption profile, not an official ARERA value.

---

## Portfolio Ecosystem

* **Upstream Data & Analytics Platform:** [`italy-energy-analytics-platform`](https://github.com/petitoandrea-jpg/italy-energy-analytics-platform) — Python ingestion, PostgreSQL 16, dbt Core Star Schema, ARERA F1/F2/F3, 30-day Z-score anomalies, and [Live dbt Docs](https://petitoandrea-jpg.github.io/italy-energy-analytics-platform/).
* **AI & Regulatory Copilot (this repo):** [`energy-regulatory-ai-copilot`](https://github.com/petitoandrea-jpg/energy-regulatory-ai-copilot) — FastAPI, PostgreSQL 16 + `pgvector` Hybrid RAG, Agentic tools, and [Live Eval & API Portal](https://petitoandrea-jpg.github.io/energy-regulatory-ai-copilot/).

# AgentFlow-LangGraph

A production-structured, JWT-authenticated **Agentic Hybrid-RAG & Multi-Step Research Assistant** built with **LangGraph**, **FastAPI**, **Two-Stage Hybrid Retrieval (FAISS + BM25 + RRF + ONNX Cross-Encoder)**, **Groq-to-Gemini LLM failover**, **XML/PII Guardrails**, and a **decoupled thin Streamlit client**.

## Live Deployment

- **Web App (Streamlit UI):** [[https://agentflow-langgraph.streamlit.app](https://agentflow-hitl-k6z3a9ec4h8xx6xr2jutph.streamlit.app/)](https://agentflow-langgraph.streamlit.app/) *(Demo login: `demo` / `agentflow123`)*
- **API Docs (FastAPI Swagger):** https://agentflow-langgraph-api.onrender.com/docs
- **Health Check:** https://agentflow-langgraph-api.onrender.com/health

> **Note:** The FastAPI backend runs on Render's free tier (512 MB RAM) using quantized **ONNX Runtime** (`FastEmbed` + `FlashRank`) instead of PyTorch to stay within memory limits while preserving full two-stage Hybrid RAG + Cross-Encoder reranking. The first request after 15 minutes of inactivity takes ~50 seconds for a cold start.

## Architecture

```mermaid
flowchart TD
    UI[Thin Streamlit Client<br/>streamlit_app.py] -->|HTTP + Bearer JWT| AUTH[FastAPI Auth & PII Guardrail]
    AUTH -->|user::thread_id| ROUTER[LangGraph Router Node<br/>Pydantic RouteDecision]
    ROUTER -->|rag| RAG[Hybrid Retriever<br/>FAISS + BM25 -> RRF -> ONNX Cross-Encoder]
    ROUTER -->|web_search| WEB[Web Search Node<br/>DuckDuckGo Metasearch]
    ROUTER -->|direct| DIRECT[Direct Node]
    RAG -->|low confidence & retries < 1| WEB
    RAG -->|XML-isolated context| GEN[Generate Node<br/>Grounded Citations + Abstention]
    WEB --> GEN
    DIRECT --> GEN
    GEN --> MEM[(SQLite Checkpointer<br/>Per-User Isolated Memory)]
    GEN --> OUT[QueryResponse JSON<br/>answer, route, citations, retrieval_ms, latency_ms]
```

## Key Engineering Features

- **Decoupled FastAPI Backend + Thin Streamlit UI (`app/api.py`, `streamlit_app.py`):** All agent state, retrieval, guardrails, and auth live strictly inside FastAPI. Streamlit acts purely as a thin HTTP client over REST (`/auth/*`, `/query`, `/threads`, `/history`, `/upload`), so any frontend (React/Next.js) can swap in without changing backend code.
- **JWT Authentication & Per-User Memory Isolation (`app/auth.py`, `app/api.py`):** Stateless HS256 JWT tokens (`PyJWT`) with PBKDF2-HMAC-SHA256 salted password hashing. Every SQLite checkpoint is namespaced as `username::thread_id` so users can only access or delete their own sessions.
- **Low-RAM Two-Stage Hybrid Retrieval (`app/retriever.py`):**
  - *Stage 1 (Recall):* Dense semantic retrieval (`FAISS` + ONNX `FastEmbed` `BAAI/bge-small-en-v1.5`) merged with sparse lexical search (`BM25Okapi`) via **Reciprocal Rank Fusion (`k=60`)**.
  - *Stage 2 (Precision):* Local ONNX `FlashRank` (`ms-marco-TinyBERT-L-2-v2`) cross-encoder re-ranks top candidates before generation, cutting memory usage from PyTorch's ~800 MB+ footprint to run cleanly inside 512 MB RAM.
  - *Incremental Indexing:* Live PDF upload (`POST /upload`) appends only the new document's embeddings (`add_pdf`) without re-embedding existing files.
- **Guardrails & Prompt-Injection Defense (`app/guardrails.py`, `app/graph.py`):** Regex PII/secret redaction on incoming prompts (`api_key`, `email`, `card_number`), `<untrusted_context>` XML delimiters around retrieved chunks, strict source citation grounding, and explicit abstention when evidence is missing.
- **Resilient Multi-Provider Failover & Optional Langfuse Tracing (`app/llm.py`, `app/observability.py`):** Groq primary inference with automatic Gemini failover via `.with_fallbacks()`, plus drop-in Langfuse distributed tracing when keys are configured in `.env`.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
cp .env.example .env  # Add your GROQ_API_KEY and GOOGLE_API_KEY
```

### 2. Run Backend (Terminal 1)
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Wait for `Application startup complete.` (Swagger UI is live at `http://127.0.0.1:8000/docs`).

### 3. Run Thin Streamlit Client (Terminal 2)
```bash
streamlit run streamlit_app.py
```
Sign in with the seeded demo account (`demo` / `agentflow123`) or create a new account.

### 4. Run Unit Tests & Benchmarks
```bash
# Offline unit tests (JWT, PII guardrails, RRF merge, schemas)
pytest -v

# Fast local retrieval benchmark (20 queries: FAISS-only vs Hybrid+Cross-Encoder Hit@1/3/5 & MRR@5)
python eval.py --retrieval-only

# Full end-to-end benchmark (Retrieval + Routing + Faithfulness + Abstention + Latency)
python eval.py
```

### 5. Docker
```bash
docker build -t agentflow-langgraph .
docker run -p 8000:8000 --env-file .env agentflow-langgraph
```

# Hybrid RAG · Document Intelligence Engine

A session-scoped, citation-grounded Retrieval-Augmented Generation (RAG) engine built with **FastAPI**, **PostgreSQL (`pgvector` + `tsvector`)**, **Gemini**, and **Cohere Rerank**. Engineered for verifiable PDF Q&A with a two-stage hybrid retrieval pipeline, multi-layer hallucination guardrails, and an editorial split-pane web interface running under **~80 MB RAM**.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Ingestion["1. Document Ingestion Pipeline (POST /upload)"]
        direction LR
        PDF["PDF Upload<br/>(≤ 10 MB Guard)"] --> Parse["pypdf Extraction<br/>& Normalization"]
        Parse --> Chunk["Sentence Chunking<br/>(280w, 2-sent overlap)"]
        Chunk --> EmbDoc["gemini-embedding-2<br/>(384d, L2-Normalized)"]
        EmbDoc --> DB[("Supabase PostgreSQL<br/>pgvector HNSW + tsvector GIN")]
    end

    subgraph Retrieval["2. Two-Stage Retrieval & Grounded Generation (POST /query)"]
        direction LR
        Query["User Query<br/>& Filler Cleanup"] --> Router{"Intent Router"}
        Router -- "Overview / Summary" --> SeqFetch["Sequential Opening<br/>Pages Fetch"]
        Router -- "Specific Factual" --> EmbQ["gemini-embedding-2<br/>(RETRIEVAL_QUERY)"]

        EmbQ --> Vec["Stage 1A: Dense Search<br/>(pgvector HNSW, Top 20)"]
        EmbQ --> BM25["Stage 1B: Lexical Search<br/>(ts_rank_cd GIN, Top 20)"]

        Vec --> RRF["Reciprocal Rank Fusion<br/>SQL FULL OUTER JOIN (k=60)"]
        BM25 --> RRF

        RRF --> Rerank["Stage 2: Cohere rerank-v3.5<br/>Cross-Encoder (Top K)"]
        Rerank --> Gate{"Relevance Score<br/>≥ 0.04?"}

        Gate -- "No" --> Reject["Short-Circuit:<br/>Unanswerable Refusal"]
        Gate -- "Yes" --> LLM["Stage 3: gemini-3.5-flash-lite<br/>(temp=0.0, Structured JSON)"]
        SeqFetch --> LLM

        LLM --> Audit["Pydantic Cited-ID<br/>Verification Audit"]
        Audit --> Out["Verified Answer +<br/>Inline Citations [1][2]"]
    end

    classDef ingest fill:#e0f2fe,stroke:#0284c7,stroke-width:1.5px,color:#0f172a;
    classDef db fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,color:#0f172a;
    classDef stage1 fill:#ccfbf1,stroke:#0d9488,stroke-width:1.5px,color:#0f172a;
    classDef stage2 fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#0f172a;
    classDef gen fill:#f3e8ff,stroke:#9333ea,stroke-width:1.5px,color:#0f172a;
    classDef gate fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#0f172a;
    classDef reject fill:#fee2e2,stroke:#dc2626,stroke-width:1.5px,color:#0f172a;

    class PDF,Parse,Chunk,EmbDoc ingest;
    class DB db;
    class Query,SeqFetch,EmbQ,Vec,BM25,RRF stage1;
    class Rerank stage2;
    class LLM,Audit,Out gen;
    class Router,Gate gate;
    class Reject reject;
```

---

## Core Architectural Components

### 1. Ingestion & Matryoshka Vector Indexing
* **Memory-Safe Streaming Upload:** `POST /upload` reads up to `MAX_FILE_SIZE + 1` bytes (`10 MB`) before parsing, rejecting oversized files immediately with `HTTP 413` to prevent out-of-memory crashes on constrained containers.
* **Sentence-Aware Chunking:** Extracted text is cleaned of line-break hyphenations and standalone page numbers, then segmented along sentence boundaries into overlapping windows (`280` words max, `2`-sentence overlap) so definitions and formulas are never split mid-clause.
* **Asymmetric 384-Dim Embeddings:** Uses `gemini-embedding-2` with task-specific prefixes (`RETRIEVAL_DOCUMENT` at ingestion, `RETRIEVAL_QUERY` at search), truncated via Matryoshka Representation Learning to `384` dimensions and L2-normalized (`v / ||v||_2`) for compact `pgvector` HNSW indexing.

### 2. Stage 1: PostgreSQL Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
Single-stage vector search captures paraphrases well but can blur exact identifiers, formulas, and acronyms; pure keyword search matches exact terms but misses synonyms. Both run inside a single PostgreSQL CTE:
* **`semantic_search`:** Ranks the top 20 chunks by cosine distance (`embedding <=> q_emb`).
* **`keyword_search`:** Ranks the top 20 chunks using `websearch_to_tsquery('english', ...)` and `ts_rank_cd`.
* **Rank-Position Fusion:** A `FULL OUTER JOIN` merges both candidate sets without fragile score-scale calibration using Reciprocal Rank Fusion:
  $$\text{RRF}(d) = \frac{1}{60 + r_{\text{semantic}}(d)} + \frac{1}{60 + r_{\text{keyword}}(d)}$$

### 3. Stage 2: Cross-Encoder Reranking & Confidence Gate
* Up to 20 fused RRF candidates are passed to **Cohere `rerank-v3.5`**, which concatenates `[query, chunk]` and computes full token-level cross-attention across both simultaneously.
* Any chunk scoring below **`0.04`** relevance is discarded. If zero chunks clear the threshold, the pipeline short-circuits and returns a grounded refusal without invoking the generator LLM.

### 4. Stage 3: Deterministic Generation & Citation Audit
* **Intent Routing:** Broad overview requests (*"summarize this document"*, *"key takeaways"*) bypass similarity search and retrieve opening document pages in sequential order.
* **Pydantic Structured Output:** `gemini-3.5-flash-lite` runs at `temperature=0.0` constrained to a `RAGResponse` schema (`answer`, `cited_ids`, `is_answerable`).
* **Post-Generation Verification:** The backend intersects the model's `cited_ids` with the actual retrieved source chunk IDs (`valid_ids`). If the model fails to ground its claims in a verified chunk ID, the response is suppressed.

### 5. Session-Scoped Data Separation & Sub-80 MB Runtime Footprint
* **Session-Scoped Workspaces:** Document and chunk queries are scoped by `X-Session-ID`; the browser creates a random local session ID. This is request scoping, not user authentication or an authorization boundary. Do not rely on it alone to protect sensitive documents in a shared production deployment. Cascading deletes remove a document's chunks (`ON DELETE CASCADE`).
* **API-Offloaded Inference & Pooling:** Offloading embeddings and reranking to GPU-backed APIs alongside `psycopg_pool` connection pooling keeps backend memory usage at **~80 MB RAM**, fitting well inside Render's 512 MB free tier.

---

## Retrieval & Guardrail Evaluation

A small, project-specific evaluation in `eval.py` uses a 60-page, 77-chunk indexed slice of *Fundamentals of Data Visualization* across **20 heavily paraphrased answerable queries** and **8 in-domain hard-negative queries** sampled from unindexed chapters (`Top-5`):

| Pipeline Mode | In-Domain Hard-Neg Blocked | Avg Top-1 Rerank Score (Pos vs. Hard-Neg) | Avg Retrieval Latency |
| :--- | :---: | :---: | :---: |
| Vector-Only (`gemini-embedding-2`) | 0.0% | — | 716 ms |
| Hybrid RRF (Vector + BM25) | 0.0% | — | 715 ms |
| **Hybrid RRF + Cohere Rerank (`0.04` Gate)** | **75.0%** | **`0.266` vs. `0.064` (4.1×)** | **1468 ms** |

* **Why Stage 2 Reranking Matters:** Dense Vector and Hybrid RRF retrieval retrieve candidates in **~715 ms** but lack a calibrated confidence boundary, passing through **100%** of unanswerable queries. Adding Stage-2 cross-encoder reranking establishes a **4.1× relevance score separation** (`0.266` average on paraphrased answerable queries vs. `0.064` on in-domain distractors), blocking **75.0%** of in-domain hard negatives and **100%** of out-of-domain queries at **1.47s** end-to-end latency.

---

## Tech Stack

* **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, `pypdf`
* **Database & Search:** PostgreSQL (Supabase), `pgvector` (HNSW), PostgreSQL Full-Text Search (`tsvector` + GIN), `psycopg` + `psycopg_pool`
* **AI & Reranking:** Google GenAI SDK (`gemini-embedding-2` at 384 dims, `gemini-3.5-flash-lite`), Cohere Rerank (`rerank-v3.5`)
* **Frontend:** Vanilla JavaScript (ES6+), HTML5, CSS3, `marked.js`, `DOMPurify`, Lucide Icons
* **Deployment:** Render (FastAPI backend) + Vercel (static frontend)

---

## Project Structure

```text
├── backend/
│   ├── main.py          # FastAPI endpoints, CORS, X-Session-ID dependency, 10 MB upload guard
│   └── rag_engine.py    # Chunking, pgvector/tsvector RRF SQL, Cohere reranking, & Gemini generation
├── frontend/
│   ├── index.html       # Split-pane editorial workspace & slide-over source inspection drawer
│   ├── style.css        # Dark/light theme tokens, citation pills, & responsive layout
│   └── app.js           # Guest session manager, per-document chat threads, & API client
├── eval.py              # Reproducible ablation benchmark (paraphrased queries + hard negatives)
└── requirements.txt     # Python dependencies
```

---

## API Reference

All document and query routes require the `X-Session-ID` request header.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check returning `{ "status": "ok" }` |
| `POST` | `/upload` | Multipart PDF upload (`<= 10 MB`); chunks, embeds, and indexes into PostgreSQL |
| `GET` | `/documents` | Lists all indexed PDFs for the active `X-Session-ID` workspace |
| `DELETE` | `/documents/{doc_id}` | Deletes a document and cascades deletion to all associated vector chunks |
| `POST` | `/query` | Executes Hybrid RRF + Cohere Rerank + grounded generation with verified citations |

---

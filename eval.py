import random
import sys
import time
from pathlib import Path
from google.genai import types
from pydantic import BaseModel
from backend.rag_engine import HybridRAGEngine

EVAL_SESSION = "eval_large_benchmark_temp"
NUM_ANSWERABLE = 15
COHERE_MIN_SCORE = 0.04

UNANSWERABLE_QUESTIONS = [
    "What is the learning rate schedule used in BERT pretraining?",
    "How does Kubernetes handle horizontal pod autoscaling?",
    "What is the capital city of Australia?",
    "Explain the Suzuki-Kasami mutual exclusion algorithm.",
    "What are the side effects of taking creatine monohydrate?",
]


class BatchQuestions(BaseModel):
    questions: list[str]


def generate_questions_batch(engine: HybridRAGEngine, sampled_chunks: list[tuple]) -> list[str]:
    excerpts = "\n\n".join(
        f"[Passage {i}]\n{content[:1200]}"
        for i, (_, _, content) in enumerate(sampled_chunks, start=1)
    )
    prompt = (
        f"Read the {len(sampled_chunks)} passages below from a technical book. "
        f"For EACH passage, write ONE specific, self-contained factual question that can be answered directly from that passage. "
        f"Never mention the words 'Passage' or 'Excerpt'. "
        f"Return exactly {len(sampled_chunks)} questions in the exact same order.\n\n"
        f"{excerpts}"
    )
    resp = engine.client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchQuestions,
            temperature=0.2,
        ),
    )
    return BatchQuestions.model_validate_json(resp.text).questions


def embed_with_timing(engine: HybridRAGEngine, question: str) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    emb = engine._embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    return emb, (time.perf_counter() - t0) * 1000


def retrieve_vector_only(conn, q_emb: list[float], doc_id: int, top_k: int = 5):
    sql = """
    SELECT c.id, c.page, c.content
    FROM chunks c
    WHERE c.session_id = %s AND c.doc_id = %s
    ORDER BY c.embedding <=> %s::vector
    LIMIT %s;
    """
    with conn.cursor() as cur:
        cur.execute(sql, (EVAL_SESSION, doc_id, q_emb, top_k))
        return cur.fetchall()


def retrieve_hybrid_rrf(conn, question: str, q_emb: list[float], doc_id: int, limit: int = 20):
    sql = """
    WITH semantic_search AS (
        SELECT id, RANK() OVER (ORDER BY embedding <=> %s::vector) AS rank
        FROM chunks
        WHERE session_id = %s AND doc_id = %s
        ORDER BY embedding <=> %s::vector
        LIMIT 20
    ),
    keyword_search AS (
        SELECT id, RANK() OVER (ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) DESC) AS rank
        FROM chunks
        WHERE session_id = %s AND doc_id = %s
          AND tsv @@ websearch_to_tsquery('english', %s)
        LIMIT 20
    ),
    rrf AS (
        SELECT
            COALESCE(s.id, k.id) AS id,
            COALESCE(1.0 / (60 + s.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0) AS rrf_score
        FROM semantic_search s
        FULL OUTER JOIN keyword_search k ON s.id = k.id
    )
    SELECT c.id, c.page, c.content
    FROM rrf
    JOIN chunks c ON c.id = rrf.id
    ORDER BY rrf.rrf_score DESC
    LIMIT %s;
    """
    with conn.cursor() as cur:
        cur.execute(
            sql,
            (q_emb, EVAL_SESSION, doc_id, q_emb, question, EVAL_SESSION, doc_id, question, limit),
        )
        return cur.fetchall()


def retrieve_hybrid_rerank(
    conn,
    engine: HybridRAGEngine,
    question: str,
    q_emb: list[float],
    doc_id: int,
    top_k: int = 5,
    min_score: float = COHERE_MIN_SCORE,
):
    candidates = retrieve_hybrid_rrf(conn, question, q_emb, doc_id, limit=20)
    if not candidates:
        return []
    rerank_resp = engine.cohere.rerank(
        model=engine.rerank_model,
        query=question,
        documents=[row[2] for row in candidates],
        top_n=top_k,
    )
    return [
        candidates[item.index]
        for item in rerank_resp.results
        if float(item.relevance_score) >= min_score
    ]


def evaluate_mode(
    name: str,
    retriever_fn,
    test_cases: list[tuple[str, int]],
    emb_cache: dict[str, tuple[list[float], float]],
    throttle_sec: float = 0.0,
):
    hits = 0
    mrr_total = 0.0
    latencies = []

    for q, target_chunk_id in test_cases:
        q_emb, emb_ms = emb_cache[q]
        t0 = time.perf_counter()
        rows = retriever_fn(q, q_emb)
        db_and_rerank_ms = (time.perf_counter() - t0) * 1000
        latencies.append(emb_ms + db_and_rerank_ms)

        for rank, row in enumerate(rows, start=1):
            if row[0] == target_chunk_id:
                hits += 1
                mrr_total += 1.0 / rank
                break

        if throttle_sec > 0:
            time.sleep(throttle_sec)

    blocked = 0
    for q in UNANSWERABLE_QUESTIONS:
        q_emb, _ = emb_cache[q]
        if len(retriever_fn(q, q_emb)) == 0:
            blocked += 1
        if throttle_sec > 0:
            time.sleep(throttle_sec)

    print(f"  ✓ Finished {name}")
    return {
        "mode": name,
        "hit_rate": (hits / len(test_cases)) * 100,
        "mrr": mrr_total / len(test_cases),
        "rejection_rate": (blocked / len(UNANSWERABLE_QUESTIONS)) * 100,
        "avg_ms": sum(latencies) / len(latencies),
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval_large.py <path_to_large.pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    engine = HybridRAGEngine()
    print(f"Ingesting {pdf_path.name} into temporary session '{EVAL_SESSION}'...")
    doc_id, chunk_count = engine.ingest_pdf(pdf_path.name, pdf_path.read_bytes(), EVAL_SESSION)
    print(f"Indexed {chunk_count} chunks (doc_id={doc_id}).")

    try:
        with engine._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, page, content FROM chunks WHERE session_id = %s AND doc_id = %s ORDER BY id ASC",
                    (EVAL_SESSION, doc_id),
                )
                all_chunks = cur.fetchall()

            random.seed(42)
            sample_size = min(NUM_ANSWERABLE, len(all_chunks))
            sampled = random.sample(all_chunks, sample_size)

            print(f"Generating {sample_size} synthetic ground-truth questions in 1 batched Gemini call...")
            questions = generate_questions_batch(engine, sampled)
            test_cases = []
            for idx, ((chunk_id, page, _), q) in enumerate(zip(sampled, questions), start=1):
                test_cases.append((q, chunk_id))
                print(f"  [{idx}/{sample_size}] (p.{page}) {q}")

            print("\nEmbedding benchmark queries via Gemini...")
            emb_cache = {}
            for q in [q for q, _ in test_cases] + UNANSWERABLE_QUESTIONS:
                emb_cache[q] = embed_with_timing(engine, q)

            print("Running retrieval benchmark (pooled DB connection + Cohere Rerank)...")
            results = [
                evaluate_mode(
                    "Vector-Only (gemini-embedding-001)",
                    lambda q, emb: retrieve_vector_only(conn, emb, doc_id, top_k=5),
                    test_cases,
                    emb_cache,
                ),
                evaluate_mode(
                    "Hybrid RRF (Vector + BM25)",
                    lambda q, emb: retrieve_hybrid_rrf(conn, q, emb, doc_id, limit=5),
                    test_cases,
                    emb_cache,
                ),
                evaluate_mode(
                    f"Hybrid RRF + Cohere Rerank ({COHERE_MIN_SCORE} Gate)",
                    lambda q, emb: retrieve_hybrid_rerank(conn, engine, q, emb, doc_id, top_k=5),
                    test_cases,
                    emb_cache,
                    throttle_sec=0.5,  # keeps Cohere Trial key well under RPM limit
                ),
            ]

            print(f"\n### Retrieval Benchmark on {pdf_path.name} ({chunk_count} chunks, Top-5)\n")
            print("| Pipeline Mode | Hit Rate@5 | MRR@5 | Unanswerable Blocked | Avg Latency |")
            print("| :--- | :---: | :---: | :---: | :---: |")
            for r in results:
                print(
                    f"| {r['mode']} | {r['hit_rate']:.1f}% | {r['mrr']:.3f} | "
                    f"{r['rejection_rate']:.1f}% | {r['avg_ms']:.0f} ms |"
                )
    finally:
        engine.delete_document(doc_id, EVAL_SESSION)
        engine.close()
        print(f"\nCleaned up temporary evaluation document (doc_id={doc_id}).")


if __name__ == "__main__":
    main()
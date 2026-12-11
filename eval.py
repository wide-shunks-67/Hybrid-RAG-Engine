import io
import random
import sys
import time
from pathlib import Path
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader, PdfWriter
from backend.rag_engine import HybridRAGEngine

EVAL_SESSION = "eval_large_benchmark_temp"
MAX_PAGES = 60              # Indexed slice (~75-120 chunks; fits in 2 ingestion calls)
NUM_ANSWERABLE = 20         # Paraphrased in-corpus questions
NUM_HARD_NEGATIVES = 8      # Domain-matched questions from unindexed chapters
COHERE_MIN_SCORE = 0.04

FALLBACK_HARD_NEGATIVES = [
    "When should a violin plot be preferred over a standard boxplot for multimodal distributions?",
    "How do color-vision deficiency simulations help validate diverging color palettes?",
    "Why can dual-axis line charts mislead readers comparing trends with different units?",
    "What perceptual issues arise when encoding quantitative values with 3D pie chart angles?",
    "How does Cleveland dot plot sorting improve readability over grouped bar charts?",
    "When is logarithmic axis scaling inappropriate for datasets containing zero or negative values?",
    "How do small multiples reduce overplotting compared to overlapping spaghetti line plots?",
    "What visual artifacts occur when applying rainbow colormaps to continuous sequential data?",
]


class BatchQuestions(BaseModel):
    questions: list[str]


def with_retry(fn, *args, **kwargs):
    for attempt in range(1, 5):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            lower = msg.lower()
            if "429" in lower or "resource_exhausted" in lower or "too many requests" in lower or "rate" in lower:
                if "perday" in lower or "per_day" in lower or "daily" in lower:
                    raise RuntimeError(f"Daily Gemini API quota exhausted: {msg[:200]}") from e
                wait_s = 62
                print(f"  [Rate limit] Waiting {wait_s}s before retry ({attempt}/4)...")
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError("Exceeded max retries due to API rate limits.")


def slice_pdf_bytes(pdf_path: Path, max_pages: int) -> tuple[bytes, int, list[tuple[int, str]]]:
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    indexed_count = min(total_pages, max_pages)

    writer = PdfWriter()
    for i in range(indexed_count):
        writer.add_page(reader.pages[i])
    buf = io.BytesIO()
    writer.write(buf)

    # Extract unindexed later pages (skipping the final 10 pages of index/references)
    unindexed_pages: list[tuple[int, str]] = []
    if total_pages > max_pages + 20:
        for p_idx in range(max_pages + 10, total_pages - 10):
            txt = (reader.pages[p_idx].extract_text() or "").strip()
            if len(txt) >= 500:
                unindexed_pages.append((p_idx + 1, txt))

    return buf.getvalue(), indexed_count, unindexed_pages


def generate_paraphrased_questions(
    engine: HybridRAGEngine, sampled_chunks: list[tuple]
) -> list[tuple[str, int]]:
    test_cases: list[tuple[str, int]] = []
    batch_size = 5

    for start in range(0, len(sampled_chunks), batch_size):
        batch = sampled_chunks[start : start + batch_size]
        excerpts = "\n\n".join(
            f"### Passage {i}\n{content[:1100]}"
            for i, (_, _, content) in enumerate(batch, start=1)
        )
        prompt = (
            f"Below are {len(batch)} numbered passages from a technical book on data visualization. "
            f"For EACH passage (1 through {len(batch)}), write ONE realistic user question whose answer is "
            f"contained in that passage, following these strict rules:\n"
            f"1. HEAVILY PARAPHRASE: Do NOT copy distinctive phrases, exact terminology, or sentence structures "
            f"from the passage. Express the underlying concept in fresh, natural words.\n"
            f"2. Ask conceptual 'why', 'when', or 'how' questions rather than trivial fill-in-the-blank lookups.\n"
            f"3. Never mention 'Passage', 'Excerpt', or 'text'.\n"
            f"Return a JSON object with a 'questions' list of exactly {len(batch)} strings in order.\n\n"
            f"{excerpts}"
        )
        resp = with_retry(
            engine.client.models.generate_content,
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BatchQuestions,
                temperature=0.4,
            ),
        )
        qs = BatchQuestions.model_validate_json(resp.text).questions
        for (chunk_id, page, _), q in zip(batch, qs):
            test_cases.append((q, chunk_id))
            print(f"  [Pos {len(test_cases)}/{len(sampled_chunks)}] (p.{page}) {q}")

        if start + batch_size < len(sampled_chunks):
            time.sleep(2.5)

    return test_cases


def generate_hard_negatives(
    engine: HybridRAGEngine, unindexed_pages: list[tuple[int, str]], count: int
) -> list[str]:
    if len(unindexed_pages) < count:
        return FALLBACK_HARD_NEGATIVES[:count]

    sampled_pages = random.sample(unindexed_pages, count)
    excerpts = "\n\n".join(
        f"### Later Chapter {i}\n{txt[:1100]}"
        for i, (_, txt) in enumerate(sampled_pages, start=1)
    )
    prompt = (
        f"Below are {count} excerpts from later chapters of the same data visualization textbook. "
        f"Write {count} specific, self-contained questions—one per excerpt—about the chart types, "
        f"techniques, or rules discussed in those excerpts. Never mention 'Chapter' or 'Excerpt'. "
        f"Return a JSON object with a 'questions' list of exactly {count} strings.\n\n"
        f"{excerpts}"
    )
    time.sleep(2.5)
    resp = with_retry(
        engine.client.models.generate_content,
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchQuestions,
            temperature=0.3,
        ),
    )
    qs = BatchQuestions.model_validate_json(resp.text).questions[:count]
    for idx, ((page, _), q) in enumerate(zip(sampled_pages, qs), start=1):
        print(f"  [Hard-Neg {idx}/{count}] (unindexed p.{page}) {q}")
    return qs if len(qs) == count else FALLBACK_HARD_NEGATIVES[:count]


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
        return cur.fetchall(), None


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
        return cur.fetchall(), None


def retrieve_hybrid_rerank(
    conn,
    engine: HybridRAGEngine,
    question: str,
    q_emb: list[float],
    doc_id: int,
    top_k: int = 5,
    min_score: float = COHERE_MIN_SCORE,
):
    candidates, _ = retrieve_hybrid_rrf(conn, question, q_emb, doc_id, limit=20)
    if not candidates:
        return [], 0.0
    rerank_resp = with_retry(
        engine.cohere.rerank,
        model=engine.rerank_model,
        query=question,
        documents=[row[2] for row in candidates],
        top_n=top_k,
    )
    top_score = float(rerank_resp.results[0].relevance_score) if rerank_resp.results else 0.0
    filtered = [
        candidates[item.index]
        for item in rerank_resp.results
        if float(item.relevance_score) >= min_score
    ]
    return filtered, top_score


def evaluate_mode(
    name: str,
    retriever_fn,
    test_cases: list[tuple[str, int]],
    hard_negatives: list[str],
    emb_cache: dict[str, tuple[list[float], float]],
    throttle_sec: float = 0.0,
):
    hits_at_3 = 0
    hits_at_5 = 0
    mrr_total = 0.0
    latencies = []
    pos_top_scores = []
    neg_top_scores = []

    for q, target_chunk_id in test_cases:
        q_emb, emb_ms = emb_cache[q]
        t0 = time.perf_counter()
        rows, top_score = retriever_fn(q, q_emb)
        db_and_rerank_ms = (time.perf_counter() - t0) * 1000
        latencies.append(emb_ms + db_and_rerank_ms)
        if top_score is not None:
            pos_top_scores.append(top_score)

        for rank, row in enumerate(rows[:5], start=1):
            if row[0] == target_chunk_id:
                if rank <= 3:
                    hits_at_3 += 1
                hits_at_5 += 1
                mrr_total += 1.0 / rank
                break

        if throttle_sec > 0:
            time.sleep(throttle_sec)

    blocked = 0
    for q in hard_negatives:
        q_emb, _ = emb_cache[q]
        rows, top_score = retriever_fn(q, q_emb)
        if top_score is not None:
            neg_top_scores.append(top_score)
        if len(rows) == 0:
            blocked += 1
        if throttle_sec > 0:
            time.sleep(throttle_sec)

    print(f"  ✓ Finished {name}")
    return {
        "mode": name,
        "hit_3": (hits_at_3 / len(test_cases)) * 100,
        "hit_5": (hits_at_5 / len(test_cases)) * 100,
        "mrr": mrr_total / len(test_cases),
        "rejection_rate": (blocked / len(hard_negatives)) * 100,
        "avg_ms": sum(latencies) / len(latencies),
        "pos_score": (sum(pos_top_scores) / len(pos_top_scores)) if pos_top_scores else None,
        "neg_score": (sum(neg_top_scores) / len(neg_top_scores)) if neg_top_scores else None,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval.py <path_to_large.pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    random.seed(42)
    sliced_bytes, pages_used, unindexed_pages = slice_pdf_bytes(pdf_path, MAX_PAGES)
    engine = HybridRAGEngine()

    print(f"Ingesting first {pages_used} pages of {pdf_path.name}...")
    doc_id, chunk_count = engine.ingest_pdf(pdf_path.name, sliced_bytes, EVAL_SESSION)
    print(f"Indexed {chunk_count} chunks (doc_id={doc_id}).")

    try:
        with engine._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, page, content FROM chunks WHERE session_id = %s AND doc_id = %s ORDER BY id ASC",
                    (EVAL_SESSION, doc_id),
                )
                all_chunks = cur.fetchall()

            sample_size = min(NUM_ANSWERABLE, len(all_chunks))
            sampled = random.sample(all_chunks, sample_size)

            time.sleep(2.5)
            print(f"\nGenerating {sample_size} heavily paraphrased positive questions...")
            test_cases = generate_paraphrased_questions(engine, sampled)

            print(f"\nGenerating {NUM_HARD_NEGATIVES} in-domain hard-negative questions from unindexed chapters...")
            hard_negatives = generate_hard_negatives(engine, unindexed_pages, NUM_HARD_NEGATIVES)

            all_queries = [q for q, _ in test_cases] + hard_negatives
            print(f"\nEmbedding {len(all_queries)} benchmark queries...")

            emb_cache: dict[str, tuple[list[float], float]] = {}
            for q in all_queries:
                time.sleep(1.5)
                t0 = time.perf_counter()
                vec = with_retry(engine._embed_texts, [q], task_type="RETRIEVAL_QUERY")[0]
                emb_ms = (time.perf_counter() - t0) * 1000
                emb_cache[q] = (vec, emb_ms)

            print("\nRunning realistic retrieval benchmark...")
            results = [
                evaluate_mode(
                    "Vector-Only (gemini-embedding-001)",
                    lambda q, emb: retrieve_vector_only(conn, emb, doc_id, top_k=5),
                    test_cases,
                    hard_negatives,
                    emb_cache,
                ),
                evaluate_mode(
                    "Hybrid RRF (Vector + BM25)",
                    lambda q, emb: retrieve_hybrid_rrf(conn, q, emb, doc_id, limit=5),
                    test_cases,
                    hard_negatives,
                    emb_cache,
                ),
                evaluate_mode(
                    f"Hybrid RRF + Cohere Rerank ({COHERE_MIN_SCORE} Gate)",
                    lambda q, emb: retrieve_hybrid_rerank(conn, engine, q, emb, doc_id, top_k=5),
                    test_cases,
                    hard_negatives,
                    emb_cache,
                    throttle_sec=6.5,
                ),
            ]

            print(
                f"\n### Realistic Retrieval Benchmark on {pdf_path.name} "
                f"({pages_used} pages indexed, {chunk_count} chunks, Paraphrased + In-Domain Hard Negatives)\n"
            )
            print("| Pipeline Mode | Hit Rate@3 | Hit Rate@5 | MRR@5 | Hard-Neg Blocked | Avg Latency |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for r in results:
                print(
                    f"| {r['mode']} | {r['hit_3']:.1f}% | {r['hit_5']:.1f}% | {r['mrr']:.3f} | "
                    f"{r['rejection_rate']:.1f}% | {r['avg_ms']:.0f} ms |"
                )

            rerank_res = results[-1]
            if rerank_res["pos_score"] is not None and rerank_res["neg_score"] is not None:
                print(
                    f"\n**Cohere Top-1 Relevance Separation:** "
                    f"Answerable Avg = `{rerank_res['pos_score']:.3f}` vs. "
                    f"In-Domain Hard-Negative Avg = `{rerank_res['neg_score']:.3f}`"
                )
    finally:
        engine.delete_document(doc_id, EVAL_SESSION)
        engine.close()
        print(f"\nCleaned up temporary evaluation document (doc_id={doc_id}).")


if __name__ == "__main__":
    main()
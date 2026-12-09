import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

# 1. Load & chunk the document (one paragraph per chunk)
with open("sample_doc.txt", "r") as f:
    chunks = [p.strip() for p in f.read().split("\n\n") if p.strip()]

# 2. Load local models (downloads once, ~150MB total)
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 3. Build both indexes in memory
chunk_embeddings = embedder.encode(chunks, normalize_embeddings=True)
bm25 = BM25Okapi([c.lower().split() for c in chunks])


def hybrid_search_and_rerank(query: str, top_k: int = 2, min_score: float = 0.0):
    # --- A. Vector Search (meaning) ---
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    vec_scores = chunk_embeddings @ q_emb  # cosine similarity
    vec_ranks = np.argsort(-vec_scores)

    # --- B. Keyword Search (exact terms) ---
    bm25_scores = bm25.get_scores(query.lower().split())
    kw_ranks = np.argsort(-bm25_scores)

    # --- C. Reciprocal Rank Fusion (RRF) ---
    k = 60
    rrf_scores = {}
    for rank, idx in enumerate(vec_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(kw_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)

    fused_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    # --- D. Cross-Encoder Reranking ---
    pairs = [[query, chunks[i]] for i in fused_indices]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(fused_indices, rerank_scores), key=lambda x: x[1], reverse=True
    )

    # --- E. Pre-LLM Hallucination Gate (filter ALL chunks) ---
    filtered = [
        (chunks[idx], float(score))
        for idx, score in ranked[:top_k]
        if score >= min_score
    ]

    best_score = float(ranked[0][1])
    if not filtered:
        return None, best_score

    return filtered, best_score


if __name__ == "__main__":
    test_queries = [
        "What error code do I use for VPN-402?",       # Keyword-heavy
        "How many vacation days carry over?",          # Meaning-heavy
        "What is the work-from-home internet stipend?" # Unanswerable
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        results, best_score = hybrid_search_and_rerank(q, top_k=2, min_score=-4.0)
        if not results:
            print(f"  [BLOCKED | score={best_score:.2f}] -> I cannot find the answer in the uploaded documents.")
        else:
            for i, (text, score) in enumerate(results, 1):
                print(f"  [{i}] (score={score:.2f}) {text}")
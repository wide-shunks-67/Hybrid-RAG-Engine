import io
import math
import os
import re

import cohere
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector.psycopg import register_vector
import psycopg
from psycopg_pool import ConnectionPool
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

SYSTEM_PROMPT = """
You are a strict, precise document assistant. Answer the user's question using ONLY the provided context blocks.

Grounding Rules:
1. Every factual claim MUST include an inline citation like [1] or [2] matching the context block.
2. NEVER fill in missing steps, names, or definitions from outside knowledge—even if you recognize the topic. Only state what is explicitly written in the context.
3. If the context does not contain enough information, set is_answerable to false, cited_ids to [], and answer to "I cannot find the answer in the uploaded documents."

Formatting Rules (for the `answer` field):
1. Format your answer in clean Markdown using short paragraphs, **bold key terms**, and bullet points (`- `) or numbered lists (`1. `) whenever listing multiple points or steps.
2. Never output a single wall of text. Use newline characters (`\\n`) between paragraphs and list items.
3. Keep the answer concise, structured, and directly focused on the question.
"""


class SourceChunk(BaseModel):
    id: int
    source: str
    page: int
    score: float
    text: str


class DocumentInfo(BaseModel):
    id: int
    filename: str
    chunk_count: int

class QueryResult(BaseModel):
    answer: str
    is_answerable: bool
    sources: list[SourceChunk]


class RAGResponse(BaseModel):
    answer: str
    cited_ids: list[int]
    is_answerable: bool


class HybridRAGEngine:
    def __init__(self):
        self.db_url = os.getenv("DATABASE_URL")
        if not self.db_url:
            raise ValueError("DATABASE_URL is missing in environment variables.")

        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY is missing in environment variables.")

        cohere_key = os.getenv("COHERE_API_KEY")
        if not cohere_key:
            raise ValueError("COHERE_API_KEY is missing in environment variables.")

        self.pool = ConnectionPool(
            conninfo=self.db_url,
            min_size=1,
            max_size=5,
            configure=register_vector,
            kwargs={"prepare_threshold": None},
            open=True,
        )

        self.client = genai.Client(api_key=gemini_key)
        self.cohere = cohere.ClientV2(api_key=cohere_key)
        self.embed_model = "gemini-embedding-2"
        self.rerank_model = "rerank-v3.5"
        self.embed_dim = 384

    def _get_conn(self):
        return self.pool.connection()

    def close(self):
        self.pool.close()

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]

    def _embed_texts(self, texts: list[str], task_type: str) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            res = self.client.models.embed_content(
                model=self.embed_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.embed_dim,
                ),
            )
            for emb in res.embeddings:
                all_embeddings.append(self._l2_normalize(list(emb.values)))

        return all_embeddings

    def _clean_text(self, text: str) -> str:
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.fullmatch(r"(page\s*)?\d+", stripped, flags=re.IGNORECASE):
                continue
            lines.append(stripped)

        text = " ".join(lines)
        text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _chunk_text(
        self, text: str, max_words: int = 280, overlap_sentences: int = 2
    ) -> list[str]:
        cleaned = self._clean_text(text)
        if not cleaned:
            return []

        raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        sentences = []
        for s in raw_sentences:
            words = s.split()
            if len(words) <= max_words:
                sentences.append(s)
            else:
                for i in range(0, len(words), max_words):
                    sentences.append(" ".join(words[i : i + max_words]))

        chunks = []
        current_chunk = []
        current_words = 0

        for sentence in sentences:
            word_count = len(sentence.split())
            if current_words + word_count > max_words and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = current_chunk[-overlap_sentences:]
                current_words = sum(len(s.split()) for s in current_chunk)

            current_chunk.append(sentence)
            current_words += word_count

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def get_total_chunks(self) -> int:
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM chunks;")
                return cur.fetchone()[0]

    def list_documents(self, session_id: str) -> list[dict]:
        sql = """
        SELECT id, filename, chunk_count
        FROM documents
        WHERE session_id = %s
        ORDER BY created_at DESC, id DESC;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (session_id,))
                rows = cur.fetchall()
        return [
            {"id": row[0], "filename": row[1], "chunk_count": row[2]} for row in rows
        ]

    def delete_document(self, doc_id: int, session_id: str) -> bool:
        sql = "DELETE FROM documents WHERE id = %s AND session_id = %s RETURNING id;"
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id, session_id))
                deleted = cur.fetchone()
            conn.commit()
        return deleted is not None

    def ingest_pdf(
        self, filename: str, file_bytes: bytes, session_id: str
    ) -> tuple[int, int]:
        reader = PdfReader(io.BytesIO(file_bytes))
        raw_chunks = []

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue

            for piece in self._chunk_text(text):
                if len(piece.split()) < 15:
                    continue
                raw_chunks.append((page_num, piece))

        if not raw_chunks:
            return 0, 0

        texts = [c[1] for c in raw_chunks]
        embeddings = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO documents (filename, chunk_count, session_id) VALUES (%s, %s, %s) RETURNING id",
                    (filename, len(raw_chunks), session_id),
                )
                doc_id = cur.fetchone()[0]

                rows = [
                    (doc_id, session_id, page_num, text, emb)
                    for (page_num, text), emb in zip(raw_chunks, embeddings)
                ]
                cur.executemany(
                    "INSERT INTO chunks (doc_id, session_id, page, content, embedding) VALUES (%s, %s, %s, %s, %s)",
                    rows,
                )
            conn.commit()

        return doc_id, len(raw_chunks)

    def _is_broad_query(self, question: str) -> bool:
        patterns = [
            r"\bsummar(y|ize|ise)\b",
            r"\boverview\b",
            r"\bkey (findings|points|takeaways|concepts)\b",
            r"\bmain (idea|ideas|topic|topics|points)\b",
            r"\bwhat is this (document|pdf|book|file|paper) about\b",
            r"\bexplain this (document|pdf|book|file|paper)\b",
            r"\b(all chapters|syllabus|exam|study guide|prepare)\b",
        ]
        q = question.lower()
        return any(re.search(p, q) for p in patterns)

    def _fetch_overview_chunks(
        self, session_id: str, doc_id: int | None, limit: int = 8
    ) -> list[tuple]:
        sql = """
        SELECT c.id, d.filename, c.page, c.content
        FROM chunks c
        JOIN documents d ON d.id = c.doc_id
        WHERE c.session_id = %s
          AND (%s::bigint IS NULL OR c.doc_id = %s::bigint)
        ORDER BY c.doc_id ASC, c.page ASC, c.id ASC
        LIMIT %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (session_id, doc_id, doc_id, limit))
                return cur.fetchall()

    def query(
        self,
        question: str,
        session_id: str,
        top_k: int = 5,
        min_score: float = 0.15,
        doc_id: int | None = None,
    ) -> QueryResult:
        # Map legacy logit threshold (-4.0) to Cohere's [0.0, 1.0] probability scale
        effective_min_score = 0.15 if min_score < 0 else min_score

        # Route 1: Broad / Summarization queries -> fetch chunks in page order
        if self._is_broad_query(question):
            overview_rows = self._fetch_overview_chunks(
                session_id=session_id, doc_id=doc_id, limit=max(top_k, 8)
            )
            if not overview_rows:
                return QueryResult(
                    answer="No documents have been uploaded yet.",
                    is_answerable=False,
                    sources=[],
                )
            filtered = [(row, 1.0) for row in overview_rows]

        # Route 2: Specific factual queries -> Hybrid RRF + Cohere Rerank + Guardrail
        else:
            q_emb = self._embed_texts([question], task_type="RETRIEVAL_QUERY")[0]

            sql = """
            WITH semantic_search AS (
                SELECT id, RANK() OVER (ORDER BY embedding <=> %s::vector) AS rank
                FROM chunks
                WHERE session_id = %s
                  AND (%s::bigint IS NULL OR doc_id = %s::bigint)
                ORDER BY embedding <=> %s::vector
                LIMIT 20
            ),
            keyword_search AS (
                SELECT id, RANK() OVER (ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) DESC) AS rank
                FROM chunks
                WHERE session_id = %s
                  AND tsv @@ websearch_to_tsquery('english', %s)
                  AND (%s::bigint IS NULL OR doc_id = %s::bigint)
                LIMIT 20
            ),
            rrf AS (
                SELECT
                    COALESCE(s.id, k.id) AS id,
                    COALESCE(1.0 / (60 + s.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0) AS rrf_score
                FROM semantic_search s
                FULL OUTER JOIN keyword_search k ON s.id = k.id
            )
            SELECT c.id, d.filename, c.page, c.content
            FROM rrf
            JOIN chunks c ON c.id = rrf.id
            JOIN documents d ON d.id = c.doc_id
            ORDER BY rrf.rrf_score DESC
            LIMIT 20;
            """

            with self._get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (
                            q_emb,
                            session_id,
                            doc_id,
                            doc_id,
                            q_emb,
                            question,
                            session_id,
                            question,
                            doc_id,
                            doc_id,
                        ),
                    )
                    candidates = cur.fetchall()

            if not candidates:
                return QueryResult(
                    answer="I cannot find the answer in the uploaded documents.",
                    is_answerable=False,
                    sources=[],
                )

            rerank_resp = self.cohere.rerank(
                model=self.rerank_model,
                query=question,
                documents=[row[3] for row in candidates],
                top_n=top_k,
            )

            filtered = [
                (candidates[item.index], float(item.relevance_score))
                for item in rerank_resp.results
                if float(item.relevance_score) >= effective_min_score
            ]

            if not filtered:
                return QueryResult(
                    answer="I cannot find the answer in the uploaded documents.",
                    is_answerable=False,
                    sources=[],
                )

        # Shared Generation + Strict Citation Verification
        sources = [
            SourceChunk(
                id=i,
                source=row[1],
                page=row[2],
                score=round(score, 2),
                text=row[3],
            )
            for i, (row, score) in enumerate(filtered, start=1)
        ]

        context_blocks = "\n\n".join(
            f"[{s.id}] (Source: {s.source}, Page {s.page})\n{s.text}" for s in sources
        )

        response = self.client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"Context:\n{context_blocks}\n\nQuestion: {question}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=RAGResponse,
                temperature=0.0,
            ),
        )

        parsed = RAGResponse.model_validate_json(response.text)
        valid_ids = {s.id for s in sources}
        verified_ids = [cid for cid in parsed.cited_ids if cid in valid_ids]

        if not parsed.is_answerable or not verified_ids:
            return QueryResult(
                answer="I cannot find the answer in the uploaded documents.",
                is_answerable=False,
                sources=[],
            )

        cited_sources = [s for s in sources if s.id in verified_ids]
        return QueryResult(
            answer=parsed.answer,
            is_answerable=True,
            sources=cited_sources,
        )
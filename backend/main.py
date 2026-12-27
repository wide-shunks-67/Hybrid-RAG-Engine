from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.rag_engine import HybridRAGEngine, QueryResult, DocumentInfo
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="Hybrid RAG Engine API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = HybridRAGEngine()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    doc_id: int | None = None


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": engine.get_total_chunks()}


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents(x_session_id: str = Header(..., alias="X-Session-ID")):
    return engine.list_documents(session_id=x_session_id)


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int, x_session_id: str = Header(..., alias="X-Session-ID")):
    if not engine.delete_document(doc_id, session_id=x_session_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    x_session_id: str = Header(..., alias="X-Session-ID"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read(MAX_FILE_SIZE + 1)
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum allowed size is 10 MB.",
        )

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    try:
        doc_id, chunks_added = engine.ingest_pdf(file.filename, file_bytes, x_session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")

    if chunks_added == 0:
        raise HTTPException(
            status_code=422,
            detail="Could not extract readable text from this PDF.",
        )

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_added": chunks_added,
    }

@app.post("/query", response_model=QueryResult)
def ask_question(
    req: QueryRequest,
    x_session_id: str = Header(..., alias="X-Session-ID"),
):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    doc_id = req.doc_id if req.doc_id and req.doc_id > 0 else None
    return engine.query(
        req.question.strip(),
        session_id=x_session_id,
        top_k=req.top_k,
        doc_id=doc_id,
    )
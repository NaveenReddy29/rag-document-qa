from __future__ import annotations

import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure the project root is on sys.path when running directly
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.chain import clear_session, get_chain
from src.config import get_settings
from src.ingest import SUPPORTED_EXTENSIONS, delete_document, ingest_file, list_documents

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG Document Q&A API",
    description="Upload documents and query them using Retrieval-Augmented Generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class IngestResponse(BaseModel):
    doc_id: str
    file_name: str
    num_pages: int
    num_chunks: int
    message: str = "Document ingested successfully."


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to answer.")
    session_id: str = Field(default="default", description="Conversation session identifier.")
    use_reranker: bool = Field(default=False, description="Enable Cohere re-ranking.")


class SourceDocument(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    doc_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[SourceDocument]


class DocumentInfo(BaseModel):
    doc_id: str
    file_name: str
    num_chunks: int


class DeleteResponse(BaseModel):
    doc_id: str
    chunks_deleted: int
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _doc_to_source(doc) -> SourceDocument:
    meta = doc.metadata or {}
    return SourceDocument(
        content=doc.page_content,
        source=meta.get("source", meta.get("file_path", "unknown")),
        page=meta.get("page"),
        doc_id=meta.get("doc_id"),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok", version="1.0.0")


@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """
    Upload a PDF, DOCX, or TXT file and add it to the vector index.
    """
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: {suffix!r}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    doc_id = str(uuid.uuid4())

    # Write upload to a temp file so LangChain loaders can read it from disk
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = ingest_file(tmp_path, doc_id=doc_id)
        # Overwrite file_name with the original upload name
        result["file_name"] = file.filename or result["file_name"]
    except Exception as exc:
        logger.exception("Ingestion failed for %s", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        ) from exc
    finally:
        os.unlink(tmp_path)

    return IngestResponse(**result)


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_documents(request: QueryRequest) -> QueryResponse:
    """
    Ask a question over the ingested documents.

    Pass the same ``session_id`` across requests to maintain conversation history.
    """
    try:
        chain = get_chain(
            session_id=request.session_id,
            use_reranker=request.use_reranker,
        )
        result = chain.query(request.question)
    except Exception as exc:
        logger.exception("Query failed: %s", request.question)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {exc}",
        ) from exc

    sources = [_doc_to_source(doc) for doc in result.get("source_documents", [])]
    return QueryResponse(
        answer=result["answer"],
        session_id=result["session_id"],
        sources=sources,
    )


@app.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_indexed_documents() -> List[DocumentInfo]:
    """Return a list of all documents currently indexed in ChromaDB."""
    try:
        docs = list_documents()
    except Exception as exc:
        logger.exception("Failed to list documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not list documents: {exc}",
        ) from exc
    return [DocumentInfo(**d) for d in docs]


@app.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    tags=["Documents"],
)
async def delete_indexed_document(doc_id: str) -> DeleteResponse:
    """Remove all chunks associated with the given document ID from the index."""
    try:
        chunks_deleted = delete_document(doc_id)
    except Exception as exc:
        logger.exception("Failed to delete document %s", doc_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Deletion failed: {exc}",
        ) from exc

    if chunks_deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document found with doc_id={doc_id!r}",
        )

    return DeleteResponse(
        doc_id=doc_id,
        chunks_deleted=chunks_deleted,
        message=f"Successfully deleted {chunks_deleted} chunk(s).",
    )


@app.delete("/sessions/{session_id}", tags=["Sessions"])
async def delete_session(session_id: str) -> Dict[str, Any]:
    """Clear the conversation memory for a given session."""
    clear_session(session_id)
    return {"session_id": session_id, "message": "Session cleared."}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

from src.config import get_settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _get_loader(file_path: str):
    """Return the appropriate LangChain document loader for the given file."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    if ext == ".docx":
        return Docx2txtLoader(file_path)
    if ext == ".txt":
        return TextLoader(file_path, encoding="utf-8")
    raise ValueError(f"Unsupported file extension: {ext!r}. Supported: {SUPPORTED_EXTENSIONS}")


def load_document(file_path: str) -> List[Document]:
    """Load a single document from disk and return raw LangChain Document objects."""
    logger.info("Loading document: %s", file_path)
    loader = _get_loader(file_path)
    docs = loader.load()
    # Attach the source filename as metadata so we can track it later
    file_name = Path(file_path).name
    for doc in docs:
        doc.metadata.setdefault("source", file_name)
        doc.metadata.setdefault("file_path", file_path)
    logger.info("Loaded %d page(s) from %s", len(docs), file_name)
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks", len(chunks))
    return chunks


def get_embeddings() -> OpenAIEmbeddings:
    """Return an OpenAIEmbeddings instance using the configured API key."""
    settings = get_settings()
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=settings.openai_api_key,
    )


def get_vectorstore() -> Chroma:
    """Return (or create) the persistent ChromaDB vectorstore."""
    settings = get_settings()
    persist_dir = settings.chroma_persist_dir
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(
        collection_name="rag_documents",
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def ingest_file(file_path: str, doc_id: Optional[str] = None) -> dict:
    """
    Full ingestion pipeline for a single file.

    1. Load the file.
    2. Split into chunks.
    3. Embed and store in ChromaDB.

    Returns a dict with ingestion metadata.
    """
    if doc_id is None:
        doc_id = str(uuid.uuid4())

    docs = load_document(file_path)
    chunks = split_documents(docs)

    # Tag every chunk with the doc_id so we can delete by document later
    for chunk in chunks:
        chunk.metadata["doc_id"] = doc_id

    vectorstore = get_vectorstore()
    ids = vectorstore.add_documents(chunks)

    result = {
        "doc_id": doc_id,
        "file_name": Path(file_path).name,
        "num_pages": len(docs),
        "num_chunks": len(chunks),
        "chunk_ids": ids,
    }
    logger.info("Ingested document %s: %d chunks stored", doc_id, len(chunks))
    return result


def delete_document(doc_id: str) -> int:
    """
    Remove all chunks associated with doc_id from ChromaDB.

    Returns the number of chunks deleted.
    """
    vectorstore = get_vectorstore()
    collection = vectorstore._collection  # Access underlying chromadb collection
    results = collection.get(where={"doc_id": {"$eq": doc_id}})
    ids_to_delete = results.get("ids", [])
    if ids_to_delete:
        collection.delete(ids=ids_to_delete)
        logger.info("Deleted %d chunks for doc_id=%s", len(ids_to_delete), doc_id)
    return len(ids_to_delete)


def list_documents() -> List[dict]:
    """
    Return a list of unique documents stored in ChromaDB.

    Each entry contains: doc_id, file_name, num_chunks.
    """
    vectorstore = get_vectorstore()
    collection = vectorstore._collection
    results = collection.get(include=["metadatas"])
    metadatas = results.get("metadatas") or []

    seen: dict[str, dict] = {}
    for meta in metadatas:
        doc_id = meta.get("doc_id", "unknown")
        if doc_id not in seen:
            seen[doc_id] = {
                "doc_id": doc_id,
                "file_name": meta.get("source", "unknown"),
                "num_chunks": 0,
            }
        seen[doc_id]["num_chunks"] += 1

    return list(seen.values())

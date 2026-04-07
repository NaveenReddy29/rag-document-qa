from __future__ import annotations

import logging
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from pydantic import Field

from src.config import get_settings
from src.ingest import get_embeddings, get_vectorstore

logger = logging.getLogger(__name__)


class HybridRetriever(BaseRetriever):
    """
    Combines ChromaDB dense retrieval with BM25 sparse retrieval.

    Optionally re-ranks the merged candidate list with Cohere Rerank.
    """

    vectorstore: Chroma = Field(default=None)
    bm25_retriever: Optional[BM25Retriever] = Field(default=None)
    top_k: int = Field(default=5)
    use_reranker: bool = Field(default=False)
    _cohere_client: Optional[object] = None  # lazily initialised

    class Config:
        arbitrary_types_allowed = True

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_vectorstore(
        cls,
        vectorstore: Optional[Chroma] = None,
        top_k: Optional[int] = None,
        use_reranker: bool = False,
    ) -> "HybridRetriever":
        settings = get_settings()
        if vectorstore is None:
            vectorstore = get_vectorstore()
        if top_k is None:
            top_k = settings.top_k

        # Build an in-memory BM25 index from all documents in the vectorstore
        bm25 = cls._build_bm25(vectorstore, top_k)

        instance = cls(
            vectorstore=vectorstore,
            bm25_retriever=bm25,
            top_k=top_k,
            use_reranker=use_reranker and bool(settings.cohere_api_key),
        )
        return instance

    @staticmethod
    def _build_bm25(vectorstore: Chroma, k: int) -> Optional[BM25Retriever]:
        """Build a BM25Retriever from all documents currently in the vectorstore."""
        try:
            collection = vectorstore._collection
            results = collection.get(include=["documents", "metadatas"])
            documents_text = results.get("documents") or []
            metadatas = results.get("metadatas") or []

            if not documents_text:
                logger.warning("No documents found in vectorstore — BM25 index is empty.")
                return None

            docs = [
                Document(page_content=text, metadata=meta or {})
                for text, meta in zip(documents_text, metadatas)
            ]
            bm25 = BM25Retriever.from_documents(docs)
            bm25.k = k
            logger.info("BM25 index built with %d documents", len(docs))
            return bm25
        except Exception as exc:
            logger.warning("Could not build BM25 index: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Core retrieval
    # ------------------------------------------------------------------

    def _get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve and merge results from dense + sparse search, then optionally re-rank."""
        settings = get_settings()
        candidate_pool = self.top_k * 3  # fetch more candidates before deduplication

        # --- Dense retrieval (ChromaDB) ---
        dense_docs: List[Document] = []
        try:
            dense_docs = self.vectorstore.similarity_search(query, k=candidate_pool)
        except Exception as exc:
            logger.error("Dense retrieval failed: %s", exc)

        # --- Sparse retrieval (BM25) ---
        sparse_docs: List[Document] = []
        if self.bm25_retriever is not None:
            try:
                self.bm25_retriever.k = candidate_pool
                sparse_docs = self.bm25_retriever.get_relevant_documents(query)
            except Exception as exc:
                logger.error("BM25 retrieval failed: %s", exc)

        # --- Merge and deduplicate by content hash ---
        seen_content: set[str] = set()
        merged: List[Document] = []
        for doc in dense_docs + sparse_docs:
            content_key = doc.page_content.strip()[:200]
            if content_key not in seen_content:
                seen_content.add(content_key)
                merged.append(doc)

        if not merged:
            return []

        # --- Optional Cohere re-ranking ---
        if self.use_reranker:
            merged = self._rerank(query, merged)

        return merged[: self.top_k]

    def _rerank(self, query: str, docs: List[Document]) -> List[Document]:
        """Re-rank documents using Cohere Rerank API."""
        settings = get_settings()
        if not settings.cohere_api_key:
            return docs
        try:
            import cohere  # type: ignore

            if self._cohere_client is None:
                # Use object.__setattr__ to bypass Pydantic's field validation
                object.__setattr__(
                    self, "_cohere_client", cohere.Client(settings.cohere_api_key)
                )

            passages = [doc.page_content for doc in docs]
            response = self._cohere_client.rerank(
                query=query,
                documents=passages,
                model="rerank-english-v3.0",
                top_n=self.top_k,
            )
            reranked = [docs[result.index] for result in response.results]
            logger.debug("Cohere re-ranking applied, top-%d returned", len(reranked))
            return reranked
        except Exception as exc:
            logger.warning("Cohere re-ranking failed, falling back to unranked: %s", exc)
            return docs

    # ------------------------------------------------------------------
    # Async passthrough (delegates to sync version)
    # ------------------------------------------------------------------

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def refresh_bm25(self) -> None:
        """Rebuild the BM25 index (call after new documents are ingested)."""
        bm25 = self._build_bm25(self.vectorstore, self.top_k)
        object.__setattr__(self, "bm25_retriever", bm25)
        logger.info("BM25 index refreshed")

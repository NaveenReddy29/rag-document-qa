from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from src.config import get_settings
from src.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt customisation
# ---------------------------------------------------------------------------

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

_CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    """Given the following conversation history and a follow-up question, rephrase the
follow-up question to be a standalone question that captures all necessary context.

Chat History:
{chat_history}

Follow-Up Question: {question}

Standalone Question:"""
)

_QA_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly
on the provided document context. Follow these rules:
- Answer only from the context below.
- If the answer is not found in the context, say "I don't have enough information in the
  provided documents to answer that question."
- Cite the source document name when you reference specific information.
- Be concise but thorough.

Context:
{context}"""

_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _QA_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


# ---------------------------------------------------------------------------
# RAGChain
# ---------------------------------------------------------------------------


class RAGChain:
    """
    Wraps a ConversationalRetrievalChain with a sliding-window memory buffer.

    Usage::

        chain = RAGChain()
        result = chain.query("What is the main topic of the document?")
        print(result["answer"])
        print(result["source_documents"])
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        use_reranker: bool = False,
        session_id: str = "default",
    ) -> None:
        self._settings = get_settings()
        self._session_id = session_id

        if retriever is None:
            retriever = HybridRetriever.from_vectorstore(use_reranker=use_reranker)
        self._retriever = retriever

        self._llm = ChatOpenAI(
            model=self._settings.openai_model,
            temperature=self._settings.temperature,
            openai_api_key=self._settings.openai_api_key,
        )

        self._memory = ConversationBufferWindowMemory(
            k=self._settings.memory_window,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

        self._chain = self._build_chain()

    # ------------------------------------------------------------------

    def _build_chain(self) -> ConversationalRetrievalChain:
        return ConversationalRetrievalChain.from_llm(
            llm=self._llm,
            retriever=self._retriever,
            memory=self._memory,
            condense_question_prompt=_CONDENSE_QUESTION_PROMPT,
            combine_docs_chain_kwargs={"prompt": _QA_PROMPT},
            return_source_documents=True,
            verbose=False,
        )

    # ------------------------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a question through the RAG chain.

        Returns a dict with keys:
        - ``answer``         (str)
        - ``source_documents`` (list[Document])
        - ``session_id``     (str)
        """
        logger.info("[%s] Query: %s", self._session_id, question)
        result = self._chain.invoke({"question": question})
        answer: str = result.get("answer", "")
        source_docs: List[Document] = result.get("source_documents", [])

        logger.info(
            "[%s] Answer length: %d chars, sources: %d",
            self._session_id,
            len(answer),
            len(source_docs),
        )

        return {
            "answer": answer,
            "source_documents": source_docs,
            "session_id": self._session_id,
        }

    def clear_memory(self) -> None:
        """Reset conversation history for this session."""
        self._memory.clear()
        logger.info("[%s] Memory cleared", self._session_id)

    @property
    def chat_history(self) -> List[Tuple[str, str]]:
        """Return the raw chat history as a list of (human, ai) tuples."""
        messages = self._memory.chat_memory.messages
        pairs: List[Tuple[str, str]] = []
        for i in range(0, len(messages) - 1, 2):
            human = getattr(messages[i], "content", "")
            ai = getattr(messages[i + 1], "content", "") if i + 1 < len(messages) else ""
            pairs.append((human, ai))
        return pairs


# ---------------------------------------------------------------------------
# Session registry (simple in-process store; replace with Redis for prod)
# ---------------------------------------------------------------------------

_session_registry: Dict[str, RAGChain] = {}


def get_chain(session_id: str = "default", use_reranker: bool = False) -> RAGChain:
    """Return an existing RAGChain for the session or create a new one."""
    if session_id not in _session_registry:
        _session_registry[session_id] = RAGChain(
            use_reranker=use_reranker,
            session_id=session_id,
        )
    return _session_registry[session_id]


def clear_session(session_id: str) -> None:
    """Remove a session from the registry."""
    if session_id in _session_registry:
        _session_registry[session_id].clear_memory()
        del _session_registry[session_id]

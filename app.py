"""
Streamlit Chat UI for RAG Document Q&A.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📄 RAG Document Q&A")
st.caption("Upload documents and ask questions about their content.")

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, Any]] = []

if "documents" not in st.session_state:
    st.session_state.documents: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def api_post(path: str, **kwargs) -> Optional[Dict]:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", timeout=120, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API server. Is it running?")
    except requests.exceptions.HTTPError as exc:
        detail = exc.response.json().get("detail", str(exc)) if exc.response else str(exc)
        st.error(f"API error: {detail}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def api_get(path: str) -> Optional[Any]:
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API server. Is it running?")
    except requests.exceptions.HTTPError as exc:
        detail = exc.response.json().get("detail", str(exc)) if exc.response else str(exc)
        st.error(f"API error: {detail}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def api_delete(path: str) -> Optional[Dict]:
    try:
        resp = requests.delete(f"{API_BASE_URL}{path}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API server. Is it running?")
    except requests.exceptions.HTTPError as exc:
        detail = exc.response.json().get("detail", str(exc)) if exc.response else str(exc)
        st.error(f"API error: {detail}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def refresh_documents() -> None:
    docs = api_get("/documents")
    if docs is not None:
        st.session_state.documents = docs


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    use_reranker = st.toggle(
        "Enable Cohere Re-ranking",
        value=False,
        help="Re-rank retrieved chunks with Cohere Rerank (requires COHERE_API_KEY).",
    )

    st.divider()

    # --- Session management ---
    st.subheader("Session")
    st.code(st.session_state.session_id, language=None)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("New Session", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.success("New session started.")
    with col2:
        if st.button("Clear Chat", use_container_width=True):
            api_delete(f"/sessions/{st.session_state.session_id}")
            st.session_state.messages = []
            st.success("Chat cleared.")

    st.divider()

    # --- Document upload ---
    st.subheader("📤 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF, DOCX, or TXT file",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        if st.button("Ingest Document", type="primary", use_container_width=True):
            with st.spinner(f"Ingesting {uploaded_file.name}…"):
                result = api_post(
                    "/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                )
            if result:
                st.success(
                    f"✅ **{result['file_name']}** ingested!\n\n"
                    f"Pages: {result['num_pages']} | Chunks: {result['num_chunks']}"
                )
                refresh_documents()

    st.divider()

    # --- Document list ---
    st.subheader("📚 Indexed Documents")
    if st.button("Refresh List", use_container_width=True):
        refresh_documents()

    if st.session_state.documents:
        for doc in st.session_state.documents:
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"**{doc['file_name']}**  \n`{doc['num_chunks']} chunks`")
            with col_b:
                if st.button("🗑️", key=f"del_{doc['doc_id']}", help="Delete this document"):
                    with st.spinner("Deleting…"):
                        res = api_delete(f"/documents/{doc['doc_id']}")
                    if res:
                        st.success(res["message"])
                        refresh_documents()
    else:
        st.info("No documents indexed yet.")
        # Auto-refresh on first load
        refresh_documents()

# ---------------------------------------------------------------------------
# Chat history display
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"], 1):
                    page_info = f" — page {src['page']}" if src.get("page") is not None else ""
                    st.markdown(f"**[{i}] {src['source']}{page_info}**")
                    st.markdown(
                        f"> {src['content'][:500]}{'…' if len(src['content']) > 500 else ''}"
                    )
                    if i < len(msg["sources"]):
                        st.divider()

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask a question about your documents…"):
    # Display user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Query the API
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = api_post(
                "/query",
                json={
                    "question": prompt,
                    "session_id": st.session_state.session_id,
                    "use_reranker": use_reranker,
                },
            )

        if result:
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])

            st.markdown(answer)

            if sources:
                with st.expander(f"📎 Sources ({len(sources)})"):
                    for i, src in enumerate(sources, 1):
                        page_info = f" — page {src.get('page')}" if src.get("page") is not None else ""
                        st.markdown(f"**[{i}] {src.get('source', 'unknown')}{page_info}**")
                        content = src.get("content", "")
                        st.markdown(
                            f"> {content[:500]}{'…' if len(content) > 500 else ''}"
                        )
                        if i < len(sources):
                            st.divider()

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        else:
            fallback = "Sorry, I could not get an answer. Please check the API server."
            st.markdown(fallback)
            st.session_state.messages.append(
                {"role": "assistant", "content": fallback, "sources": []}
            )

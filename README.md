# RAG Document Q&A System 🔍

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets you query any document collection using natural language. Built with LangChain, ChromaDB, and served via a FastAPI backend with a Streamlit UI.

## Features

- **Multi-format ingestion** — PDF, DOCX, TXT, Markdown, and web URLs
- **Hybrid search** — combines dense (embedding) + sparse (BM25) retrieval for higher accuracy
- **Re-ranking** — Cohere re-ranker filters top-k chunks before generation
- **Source citations** — every answer includes document name + page number
- **Conversation memory** — multi-turn chat maintains context across questions
- **REST API** — fully documented FastAPI endpoints for integration

## System Architecture

```
Documents (PDF/DOCX/TXT)
        │
        ▼
  ┌─────────────┐
  │  Chunking   │  RecursiveCharacterTextSplitter
  │  & Embedding│  text-embedding-3-small
  └──────┬──────┘
         │
         ▼
  ┌─────────────┐
  │  ChromaDB   │  Persistent vector store
  └──────┬──────┘
         │
  User Query ──▶ Embed ──▶ Hybrid Retrieval ──▶ Re-rank ──▶ GPT-4o ──▶ Answer + Citations
```

## Tech Stack

- **LangChain** — document loaders, text splitting, chains
- **ChromaDB** — local persistent vector store
- **OpenAI** — `text-embedding-3-small` for embeddings, `gpt-4o` for generation
- **Cohere** — re-ranking API
- **FastAPI** — REST API
- **Streamlit** — chat UI
- **Docker Compose** — one-command deployment

## Quick Start

```bash
git clone https://github.com/NaveenReddy29/rag-document-qa.git
cd rag-document-qa

pip install -r requirements.txt
cp .env.example .env  # Add OPENAI_API_KEY, COHERE_API_KEY

# Ingest your documents
python ingest.py --source ./docs/

# Launch the Streamlit UI
streamlit run app.py

# OR launch the API
uvicorn api:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ingest` | Upload and index documents |
| POST | `/query` | Ask a question, get answer + sources |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{id}` | Remove a document from the index |

## Evaluation

Benchmarked on a private 50-question QA dataset:

| Metric | Score |
|--------|-------|
| Answer Correctness | 87.4% |
| Source Recall | 91.2% |
| Faithfulness | 93.6% |

## Project Structure

```
rag-document-qa/
├── src/
│   ├── ingest.py         # Document loading and chunking
│   ├── retriever.py      # Hybrid retrieval + re-ranking
│   ├── chain.py          # RAG chain with memory
│   └── config.py         # Settings and constants
├── api.py                # FastAPI server
├── app.py                # Streamlit UI
├── requirements.txt
├── docker-compose.yml
└── .env.example
```

---

*Part of my AI/ML portfolio — [github.com/NaveenReddy29](https://github.com/NaveenReddy29)*

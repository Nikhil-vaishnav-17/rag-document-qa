# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) application that lets you upload any PDF and ask questions about it. Answers are grounded in the document — not hallucinated.

🔗 **Live Demo:** [HuggingFace Spaces](https://huggingface.co/spaces/Nikhil-Vaishnav-17/rag-document-qa)

---

## How It Works

```
PDF Upload → Chunking → Embedding → ChromaDB Storage
                                          ↓
User Query → Similarity Search → Prompt + Context → Groq LLM → Answer
```

## Tech Stack

| Component | Tool |
|---|---|
| Orchestration | LangChain |
| Vector Store | ChromaDB |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| LLM | Llama 3.3 70B via Groq API |
| UI | Gradio |
| Deployment | HuggingFace Spaces |

## Chunking Strategy

Chunk size of 500 characters with 50 character overlap was chosen after experimenting with smaller (200) and larger (1000) values. Smaller chunks increased vector count and retrieval latency while reducing per-chunk context. Larger chunks risked including irrelevant information in retrieved results. 500/50 gave the best balance of context richness, retrieval precision, and performance.

## Run Locally

```bash
git clone https://github.com/Nikhil-vaishnav-17/rag-document-qa
cd rag-document-qa
uv venv
source .venv/bin/activate
uv add -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

Then run:
```bash
uv run app.py
```

## Project Structure

```
rag-document-qa/
├── app.py                 # Main application entry point
├── pyproject.toml         # Project configuration (dependencies, metadata)
├── requirements.txt       # Python dependencies list
├── README.md              # Project documentation
├── .env                   # Environment variables (not tracked in git)
├── .gitignore             # Git ignore rules
├── .python-version        # Python version specification
├── uv.lock                # Dependency lock file (for uv package manager)
│
├── src/                   # Source code directory
│   ├── ingest.py          # PDF loading, chunking, embedding, storage
│   ├── pipeline.py        # LangChain RAG chain
│   └── retriever.py       # Vector similarity search
│
└── data/                  # Data directory (not tracked in git)
    └── your_document.pdf  # Place your PDF here for local testing
```
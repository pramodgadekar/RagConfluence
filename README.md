# Confluence RAG — Document Search

A local RAG (Retrieval-Augmented Generation) pipeline that turns your
Confluence HTML/PDF exports into a searchable knowledge base powered by
Claude.

## Architecture

```
Ingestion  →  HTML/PDF → parse → chunk → embed → ChromaDB
Query      →  question → embed → retrieve → prompt → Claude → answer
```

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (runs locally, free)
- **Vector store**: ChromaDB (local, persisted to `./chroma_db`)
- **LLM**: Claude Sonnet via the Anthropic API

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Requires Python 3.9+. The first run downloads the ~80 MB embedding model.

### 2. Set your Anthropic API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Usage

### Step 1 — Export from Confluence

In Confluence Cloud:
1. Open the Space you want to export
2. **Space Settings → Export Space**
3. Choose **HTML** (recommended) or **PDF**
4. Download and unzip into a folder, e.g. `./confluence_export/`

### Step 2 — Ingest documents

```bash
python ingest.py --docs ./confluence_export --collection confluence_docs
```

Options:
| Flag | Default | Description |
|---|---|---|
| `--docs` | `./confluence_export` | Folder with HTML/PDF files |
| `--collection` | `confluence_docs` | ChromaDB collection name |
| `--reset` | off | Delete & rebuild the collection |

Re-run with `--reset` whenever you have a fresh Confluence export.

### Step 3 — Search

**Single question:**
```bash
python query.py "How do I request access to the production database?"
```

**Interactive mode:**
```bash
python query.py
> How do I set up a local dev environment?
> What is our incident response process?
> Ctrl+C to quit
```

**Programmatic use:**
```python
from query import ConfluenceRAG

rag = ConfluenceRAG()
result = rag.search("What is our deploy process?")

print(result.answer)
for source in result.sources:
    print(source.title, source.filename)
```

---

## Tuning

### Chunk size (`ingest.py`)
```python
CHUNK_SIZE    = 500   # ~500 tokens per chunk. Increase for more context per
                      # result; decrease for more precise retrieval.
CHUNK_OVERLAP = 50    # Overlap prevents cutting sentences at boundaries.
```

### Number of results (`query.py`)
```python
TOP_K = 5   # Chunks passed to Claude as context. 3–8 is a good range.
```

### Swap the embedding model
Any sentence-transformers model works. Larger = better quality, slower:
```python
EMBED_MODEL = "all-mpnet-base-v2"          # better quality, ~400 MB
EMBED_MODEL = "multi-qa-MiniLM-L6-cos-v1"  # optimised for Q&A
```
> **Important**: if you change the model after ingesting, delete `./chroma_db`
> and re-run ingest — embeddings must come from the same model.

### Scale up (when ready)
| Need | Swap to |
|---|---|
| Hosted vector DB | Pinecone, Weaviate, Qdrant |
| Faster embeddings | OpenAI `text-embedding-3-small` |
| Confluence Cloud API | Pull pages live instead of exporting |

---

## File structure

```
confluence_rag/
├── ingest.py          # Parse → chunk → embed → store
├── query.py           # Embed query → retrieve → generate answer
├── requirements.txt   # Dependencies
└── README.md

chroma_db/             # Created on first ingest (gitignore this)
confluence_export/     # Your Confluence HTML/PDF exports go here
```

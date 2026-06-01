"""
ingest.py — Parse Confluence HTML/PDF exports, chunk text, embed with
sentence-transformers, and store in a local ChromaDB collection.

Usage:
    python ingest.py --docs ./confluence_export --collection confluence_docs
"""

import os
import re
import hashlib
import argparse
from pathlib import Path

from tqdm import tqdm
from bs4 import BeautifulSoup
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ─── Config ──────────────────────────────────────────────────────────────────

EMBED_MODEL = "all-MiniLM-L6-v2"   # fast, good quality, ~80 MB
CHUNK_SIZE  = 500                   # target tokens per chunk (≈ 4 chars/token)
CHUNK_OVERLAP = 50                  # overlap in tokens to preserve context
CHROMA_PATH = "./chroma_db"         # local persistence directory


# ─── Text extraction ─────────────────────────────────────────────────────────

def extract_from_html(path: Path) -> tuple[str, dict]:
    """Extract clean text + metadata from a Confluence HTML export page."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")

    # Confluence exports wrap content in <div id="main-content"> or similar
    main = (
        soup.find("div", id="main-content")
        or soup.find("div", class_="wiki-content")
        or soup.find("article")
        or soup.body
        or soup
    )

    # Remove nav, headers, footers, scripts, styles
    for tag in main.find_all(["nav", "header", "footer", "script", "style",
                               "aside", "div.breadcrumb-section",
                               "div#breadcrumb-section"]):
        tag.decompose()

    # Page title
    title = ""
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True)

    text = main.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse blank lines

    metadata = {
        "source": str(path),
        "filename": path.name,
        "title": title or path.stem,
        "filetype": "html",
    }
    return text, metadata


def extract_from_pdf(path: Path) -> tuple[str, dict]:
    """Extract text from a PDF using pdfminer."""
    from pdfminer.high_level import extract_text as pdf_extract
    try:
        text = pdf_extract(str(path))
        text = re.sub(r"\n{3,}", "\n\n", text or "")
    except Exception as e:
        print(f"  [warn] PDF extraction failed for {path.name}: {e}")
        text = ""

    metadata = {
        "source": str(path),
        "filename": path.name,
        "title": path.stem,
        "filetype": "pdf",
    }
    return text, metadata


def extract_document(path: Path) -> tuple[str, dict]:
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        return extract_from_html(path)
    elif suffix == ".pdf":
        return extract_from_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


# ─── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks by approximate token count.
    Uses a simple whitespace tokeniser — good enough for retrieval.
    """
    # Estimate tokens as words (4 chars avg)
    chars_per_chunk = chunk_size * 4
    chars_overlap   = overlap   * 4

    chunks = []
    start = 0
    while start < len(text):
        end = start + chars_per_chunk
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chars_per_chunk - chars_overlap

    return chunks


# ─── Ingestion pipeline ───────────────────────────────────────────────────────

def ingest_directory(docs_dir: str, collection_name: str,
                     reset: bool = False) -> None:
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Directory not found: {docs_dir}")

    # Collect supported files
    files = [
        f for f in docs_path.rglob("*")
        if f.suffix.lower() in (".html", ".htm", ".pdf") and f.is_file()
    ]
    if not files:
        print("No HTML or PDF files found in", docs_dir)
        return

    print(f"Found {len(files)} document(s)")

    # Set up ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if reset and collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
        print(f"Deleted existing collection '{collection_name}'")

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Load embedding model
    print(f"Loading embedding model: {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)

    # Process files
    total_chunks = 0
    for file in tqdm(files, desc="Ingesting files"):
        try:
            text, meta = extract_document(file)
        except Exception as e:
            print(f"\n  [skip] {file.name}: {e}")
            continue

        if not text.strip():
            continue

        chunks = chunk_text(text)

        # Build stable IDs: hash(source + chunk_index)
        ids, docs, metas = [], [], []
        for i, chunk in enumerate(chunks):
            uid = hashlib.md5(f"{meta['source']}::{i}".encode()).hexdigest()
            ids.append(uid)
            docs.append(chunk)
            metas.append({**meta, "chunk_index": i, "total_chunks": len(chunks)})

        # Embed and upsert in batches of 64
        batch_size = 64
        for b in range(0, len(ids), batch_size):
            batch_ids   = ids[b : b + batch_size]
            batch_docs  = docs[b : b + batch_size]
            batch_metas = metas[b : b + batch_size]

            embeddings = embedder.encode(batch_docs, show_progress_bar=False).tolist()
            collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=batch_metas,
            )
        total_chunks += len(chunks)

    print(f"\nDone. {total_chunks} chunk(s) stored in collection '{collection_name}'.")
    print(f"Vector DB persisted at: {CHROMA_PATH}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Confluence HTML/PDF exports into ChromaDB")
    parser.add_argument("--docs",       default="./confluence_export",
                        help="Path to folder containing exported HTML/PDF files")
    parser.add_argument("--collection", default="confluence_docs",
                        help="ChromaDB collection name")
    parser.add_argument("--reset",      action="store_true",
                        help="Delete and recreate the collection before ingesting")
    args = parser.parse_args()

    ingest_directory(args.docs, args.collection, reset=args.reset)

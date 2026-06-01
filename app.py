"""
app.py — Streamlit UI for the Confluence RAG system.

Run with:
    streamlit run app.py
"""

import os
import tempfile
import traceback
from pathlib import Path

import streamlit as st

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Confluence RAG",
    page_icon="📚",
    layout="wide",
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")

    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at console.groq.com",
    )

    collection_name = st.text_input(
        "Collection Name",
        value="confluence_docs",
        help="ChromaDB collection to query / ingest into",
    )

    top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=5)

    st.divider()
    st.caption("Model: llama-3.3-70b-versatile (Groq)")
    st.caption("Embedder: all-MiniLM-L6-v2")
    st.caption("Vector DB: ChromaDB (local)")

# ─── Tabs ────────────────────────────────────────────────────────────────────

tab_query, tab_ingest = st.tabs(["💬 Ask a Question", "📥 Ingest Documents"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Query
# ═══════════════════════════════════════════════════════════════════════════════

with tab_query:
    st.header("Ask your Confluence docs")

    # Keep chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Sources", expanded=False):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['title']}** — `{src['filename']}`  "
                            f"(chunk {src['chunk_index']}, distance {src['distance']})"
                        )
                        st.caption(src["text"][:300] + ("…" if len(src["text"]) > 300 else ""))
                        st.divider()

    # Chat input
    question = st.chat_input("Ask something about your Confluence docs…")

    if question:
        if not api_key:
            st.error("Set your Groq API Key in the sidebar before querying.")
        else:
            # Show user message immediately
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching and generating answer…"):
                    try:
                        from query import ConfluenceRAG
                        rag = ConfluenceRAG(
                            collection_name=collection_name,
                            top_k=top_k,
                            api_key=api_key,
                        )
                        result = rag.search(question)

                        st.markdown(result.answer)

                        sources = [
                            {
                                "title": c.title,
                                "filename": c.filename,
                                "chunk_index": c.chunk_index,
                                "distance": c.distance,
                                "text": c.text,
                            }
                            for c in result.sources
                        ]

                        with st.expander("Sources", expanded=False):
                            for src in sources:
                                st.markdown(
                                    f"**{src['title']}** — `{src['filename']}`  "
                                    f"(chunk {src['chunk_index']}, distance {src['distance']})"
                                )
                                st.caption(src["text"][:300] + ("…" if len(src["text"]) > 300 else ""))
                                st.divider()

                        st.session_state.messages.append(
                            {"role": "assistant", "content": result.answer, "sources": sources}
                        )

                    except Exception as e:
                        err = f"Error: {e}\n\n```\n{traceback.format_exc()}\n```"
                        st.error(err)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err, "sources": []}
                        )

    if st.session_state.messages:
        if st.button("Clear chat", key="clear_chat"):
            st.session_state.messages = []
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Ingest
# ═══════════════════════════════════════════════════════════════════════════════

with tab_ingest:
    st.header("Ingest Confluence documents")
    st.write(
        "Upload HTML or PDF files exported from Confluence. "
        "They will be chunked, embedded, and stored in ChromaDB."
    )

    uploaded_files = st.file_uploader(
        "Upload HTML / PDF files",
        type=["html", "htm", "pdf"],
        accept_multiple_files=True,
    )

    reset_collection = st.checkbox(
        "Reset collection before ingesting",
        value=False,
        help="Deletes the existing collection and recreates it from scratch.",
    )

    ingest_btn = st.button("Ingest", type="primary", disabled=not uploaded_files)

    if ingest_btn and uploaded_files:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # Save uploaded files to temp dir
            for uf in uploaded_files:
                dest = tmp_path / uf.name
                dest.write_bytes(uf.read())

            progress = st.progress(0, text="Starting ingestion…")
            log_area = st.empty()
            log_lines: list[str] = []

            def log(msg: str) -> None:
                log_lines.append(msg)
                log_area.code("\n".join(log_lines[-30:]))

            try:
                from ingest import ingest_directory, EMBED_MODEL, chunk_text, extract_document
                import chromadb
                from sentence_transformers import SentenceTransformer
                import hashlib

                files = [
                    f for f in tmp_path.rglob("*")
                    if f.suffix.lower() in (".html", ".htm", ".pdf") and f.is_file()
                ]

                log(f"Found {len(files)} file(s) to ingest…")
                progress.progress(5, text="Setting up ChromaDB…")

                client = chromadb.PersistentClient(path="./chroma_db")
                if reset_collection:
                    existing = [c.name for c in client.list_collections()]
                    if collection_name in existing:
                        client.delete_collection(collection_name)
                        log(f"Deleted existing collection '{collection_name}'")

                collection = client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                )

                log(f"Loading embedding model: {EMBED_MODEL}")
                progress.progress(15, text="Loading embedding model…")
                embedder = SentenceTransformer(EMBED_MODEL)

                total_chunks = 0
                for idx, file in enumerate(files):
                    pct = 15 + int(80 * (idx / len(files)))
                    progress.progress(pct, text=f"Processing {file.name}…")
                    log(f"  [{idx+1}/{len(files)}] {file.name}")

                    try:
                        text, meta = extract_document(file)
                    except Exception as e:
                        log(f"    [skip] {e}")
                        continue

                    if not text.strip():
                        log("    [skip] empty document")
                        continue

                    chunks = chunk_text(text)
                    ids, docs, metas = [], [], []
                    for i, chunk in enumerate(chunks):
                        uid = hashlib.md5(f"{meta['source']}::{i}".encode()).hexdigest()
                        ids.append(uid)
                        docs.append(chunk)
                        metas.append({**meta, "chunk_index": i, "total_chunks": len(chunks)})

                    batch_size = 64
                    for b in range(0, len(ids), batch_size):
                        embeddings = embedder.encode(
                            docs[b: b + batch_size], show_progress_bar=False
                        ).tolist()
                        collection.upsert(
                            ids=ids[b: b + batch_size],
                            documents=docs[b: b + batch_size],
                            embeddings=embeddings,
                            metadatas=metas[b: b + batch_size],
                        )

                    total_chunks += len(chunks)
                    log(f"    → {len(chunks)} chunks stored")

                progress.progress(100, text="Done!")
                st.success(
                    f"Ingested {len(files)} file(s) → {total_chunks} chunks "
                    f"into collection **'{collection_name}'**."
                )

            except Exception as e:
                progress.progress(0, text="Failed")
                st.error(f"Ingestion failed: {e}")
                st.code(traceback.format_exc())

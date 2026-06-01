"""
query.py — Embed a user question, retrieve relevant Confluence chunks from
ChromaDB, build a prompt, and generate an answer via Groq.

Usage (programmatic):
    from query import ConfluenceRAG
    rag = ConfluenceRAG()
    result = rag.search("How do I set up a local dev environment?")
    print(result["answer"])

Usage (CLI):
    python query.py "How do I request access to the prod database?"
"""

import os
import argparse
from dataclasses import dataclass

from groq import Groq
import chromadb
from sentence_transformers import SentenceTransformer


# ─── Config ──────────────────────────────────────────────────────────────────

EMBED_MODEL     = "all-MiniLM-L6-v2"
CHROMA_PATH     = "./chroma_db"
COLLECTION_NAME = "confluence_docs"
TOP_K           = 5
GROQ_MODEL      = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about
internal documentation. Use only the provided context excerpts to answer.
If the context does not contain enough information to answer, say so clearly.
Always cite the source page titles at the end of your answer."""


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    text:        str
    source:      str
    title:       str
    filename:    str
    chunk_index: int
    distance:    float


@dataclass
class RAGResult:
    question: str
    answer:   str
    sources:  list[RetrievedChunk]


# ─── RAG engine ──────────────────────────────────────────────────────────────

class ConfluenceRAG:
    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        chroma_path:     str = CHROMA_PATH,
        top_k:           int = TOP_K,
        embed_model:     str = EMBED_MODEL,
        api_key:         str | None = None,
    ):
        self.top_k = top_k

        self.embedder = SentenceTransformer(embed_model)

        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_collection(collection_name)

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        self._llm = Groq(api_key=key)

    # ── Retrieval ──────────────────────────────────────────────────────────

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        query_vector = self.embedder.encode(question).tolist()

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(RetrievedChunk(
                text=doc,
                source=meta.get("source", ""),
                title=meta.get("title", "Unknown"),
                filename=meta.get("filename", ""),
                chunk_index=meta.get("chunk_index", 0),
                distance=round(dist, 4),
            ))

        return chunks

    # ── Prompt construction ────────────────────────────────────────────────

    def build_prompt(self, question: str, chunks: list[RetrievedChunk]) -> str:
        context_blocks = []
        for i, c in enumerate(chunks, 1):
            context_blocks.append(
                f"[{i}] Source: {c.title} ({c.filename})\n{c.text}"
            )

        context = "\n\n---\n\n".join(context_blocks)
        return (
            f"Use the following excerpts from Confluence to answer the question.\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"Question: {question}"
        )

    # ── Generation ─────────────────────────────────────────────────────────

    def generate(self, prompt: str) -> str:
        response = self._llm.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
        )
        return response.choices[0].message.content

    # ── Full pipeline ──────────────────────────────────────────────────────

    def search(self, question: str) -> RAGResult:
        chunks = self.retrieve(question)
        prompt = self.build_prompt(question, chunks)
        answer = self.generate(prompt)
        return RAGResult(question=question, answer=answer, sources=chunks)


# ─── Pretty printer ───────────────────────────────────────────────────────────

def print_result(result: RAGResult) -> None:
    print("\n" + "=" * 60)
    print(f"Question: {result.question}")
    print("=" * 60)
    print(f"\n{result.answer}\n")
    print("─" * 60)
    print("Sources retrieved:")
    seen = set()
    for c in result.sources:
        key = c.filename
        if key not in seen:
            seen.add(key)
            print(f"  • {c.title}  ({c.filename})  [distance: {c.distance}]")
    print()


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query your Confluence RAG system")
    parser.add_argument("question", nargs="?",
                        help="Question to ask (omit for interactive mode)")
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--top-k",      default=TOP_K, type=int)
    parser.add_argument("--api-key",    default=None,
                        help="Groq API key (falls back to GROQ_API_KEY env var)")
    args = parser.parse_args()

    rag = ConfluenceRAG(
        collection_name=args.collection,
        top_k=args.top_k,
        api_key=args.api_key,
    )

    if args.question:
        result = rag.search(args.question)
        print_result(result)
    else:
        print("Confluence RAG — interactive mode  (Ctrl+C to quit)")
        while True:
            try:
                q = input("\n> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                continue
            result = rag.search(q)
            print_result(result)

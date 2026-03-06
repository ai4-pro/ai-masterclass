"""
rag_pipeline.py — Pipeline RAG con ChromaDB / RAG Pipeline with ChromaDB
=========================================================================
Supporta embeddings locali (sentence-transformers) o via API (OpenAI/Azure).
Supports local embeddings (sentence-transformers) or via API (OpenAI/Azure).

Uso / Usage:
    from src.rag_pipeline import RAGPipeline

    rag = RAGPipeline(embedding_backend="local")
    rag.index_text("Il machine learning...", source="appunti")
    print(rag.query("Cos'e' il ML?"))
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class RAGPipeline:
    """
    Pipeline RAG: indicizza documenti, recupera chunk rilevanti, genera risposte.
    RAG Pipeline: index documents, retrieve relevant chunks, generate answers.

    Architettura / Architecture:
        Offline: Documents -> Chunking -> Embeddings -> ChromaDB
        Online:  Query -> Embedding -> Nearest Neighbour -> Top-K -> LLM -> Answer
    """

    def __init__(
        self,
        embedding_backend: str = "local",
        collection_name: str = "default",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        """
        Args:
            embedding_backend: "local" (sentence-transformers), "openai", o "azure"
            collection_name: nome della collection ChromaDB
            chunk_size: dimensione dei chunk in caratteri / chunk size in characters
            chunk_overlap: sovrapposizione tra chunk / overlap between chunks
        """
        self.embedding_backend = embedding_backend
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        import chromadb
        self._chroma_client = chromadb.Client()

        if embedding_backend == "local":
            self._embedding_fn = self._get_local_embedding_fn()
            self.collection = self._chroma_client.get_or_create_collection(
                name=collection_name,
                embedding_function=self._embedding_fn,
            )
        else:
            # Per OpenAI/Azure, usiamo l'API direttamente
            # For OpenAI/Azure, we use the API directly
            self._embedding_fn = None
            self.collection = self._chroma_client.get_or_create_collection(
                name=collection_name,
                embedding_function=self._get_api_embedding_fn(),
            )

        # Per le query con LLM / For LLM queries
        from config import get_client, get_model
        self._llm_client = get_client()
        self._llm_model = get_model()

    @staticmethod
    def _get_local_embedding_fn():
        """Crea embedding function locale con sentence-transformers.
        Creates local embedding function with sentence-transformers."""
        from chromadb.utils import embedding_functions
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

    @staticmethod
    def _get_api_embedding_fn():
        """Crea embedding function via OpenAI/Azure API.
        Creates embedding function via OpenAI/Azure API."""
        from config import get_client, get_embedding_model
        client = get_client()
        model = get_embedding_model()

        class APIEmbeddingFunction:
            def __call__(self, input: list[str]) -> list[list[float]]:
                response = client.embeddings.create(model=model, input=input)
                return [item.embedding for item in response.data]

        return APIEmbeddingFunction()

    def _chunk_text(self, text: str) -> list[str]:
        """Divide il testo in chunk con sovrapposizione.
        Splits text into chunks with overlap."""
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        return [c for c in chunks if c]

    def index_text(self, text: str, source: str = "unknown") -> int:
        """
        Indicizza un testo nella knowledge base.
        Index a text into the knowledge base.

        Returns: numero di chunk indicizzati / number of chunks indexed.
        """
        chunks = self._chunk_text(text)
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            doc_id = hashlib.md5(f"{source}_{i}_{chunk[:50]}".encode()).hexdigest()
            ids.append(doc_id)
            documents.append(chunk)
            metadatas.append({"source": source, "chunk_index": i})

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(chunks)

    def index_file(self, file_path: str) -> int:
        """
        Indicizza un file (TXT, MD, o PDF semplice).
        Index a file (TXT, MD, or simple PDF).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File non trovato / File not found: {file_path}")

        if path.suffix.lower() == ".pdf":
            text = self._read_pdf(path)
        else:
            text = path.read_text(encoding="utf-8")

        return self.index_text(text, source=path.name)

    @staticmethod
    def _read_pdf(path: Path) -> str:
        """Legge testo da PDF (best-effort). / Reads text from PDF (best-effort)."""
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError(
                "Per leggere PDF installa pypdf: pip install pypdf / "
                "To read PDFs install pypdf: pip install pypdf"
            )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Recupera i chunk piu' rilevanti per la query.
        Retrieve the most relevant chunks for the query.

        Returns: lista di dict con 'text', 'source', 'similarity'.
        """
        results = self.collection.query(query_texts=[query], n_results=top_k)

        docs = []
        for i in range(len(results["documents"][0])):
            distance = results["distances"][0][i] if results.get("distances") else 0
            similarity = 1 - distance  # ChromaDB usa distanza, non similarita'
            docs.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", "unknown"),
                "similarity": round(similarity, 3),
            })
        return docs

    def query(self, question: str, top_k: int = 3) -> str:
        """
        Pipeline RAG completa: recupera contesto + genera risposta LLM.
        Full RAG pipeline: retrieve context + generate LLM answer.
        """
        docs = self.retrieve(question, top_k=top_k)

        if not docs:
            return "Nessun documento trovato nella knowledge base. / No documents found in the knowledge base."

        # Costruisci il contesto dai documenti recuperati
        # Build context from retrieved documents
        context_parts = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"[Documento/Document {i} — {doc['source']}]\n{doc['text']}")
        context = "\n\n".join(context_parts)

        # Genera risposta con il contesto / Generate answer with context
        response = self._llm_client.chat.completions.create(
            model=self._llm_model,
            messages=[
                {"role": "system", "content": (
                    "Sei un assistente che risponde basandosi SOLO sui documenti forniti. "
                    "Se l'informazione non e' nei documenti, dillo esplicitamente. "
                    "Cita la fonte quando possibile.\n"
                    "You are an assistant that answers based ONLY on the provided documents. "
                    "If the information is not in the documents, say so explicitly. "
                    "Cite the source when possible."
                )},
                {"role": "user", "content": (
                    f"Documenti di contesto / Context documents:\n\n{context}\n\n"
                    f"Domanda / Question: {question}"
                )},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content or ""

    def stats(self) -> dict:
        """Statistiche sulla knowledge base. / Knowledge base statistics."""
        count = self.collection.count()
        return {
            "collection": self.collection.name,
            "documents": count,
            "embedding_backend": self.embedding_backend,
            "chunk_size": self.chunk_size,
        }

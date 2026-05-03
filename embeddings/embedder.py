from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import logging
import json
from config.settings import settings

logger = logging.getLogger(__name__)


class Embedder:
    """
    Embedder using BAAI/bge-base-en-v1.5 — a retrieval-optimised model that
    significantly outperforms all-MiniLM-L6-v2 on domain Q&A benchmarks.

    Index: FAISS IndexFlatIP (inner-product / cosine similarity after L2-norm).
    Cosine similarity is better than L2 for semantic similarity tasks.
    """

    # BGE models expect a query prefix for retrieval tasks
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self):
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _normalise(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalise rows so IndexFlatIP computes cosine similarity."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)  # avoid division by zero
        return vectors / norms

    # ── Public API ─────────────────────────────────────────────────────────────

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embed a user query.
        BGE models use a special prefix for queries (not for documents).
        Returns a normalised (1, D) float32 array ready for FAISS search.
        """
        prefixed = self.QUERY_PREFIX + text
        vector = self.model.encode(
            [prefixed],
            normalize_embeddings=False,
            show_progress_bar=False,
        ).astype(np.float32)
        return self._normalise(vector)

    def embed_text(self, text: str) -> np.ndarray:
        """Alias kept for backward-compat with Retriever; delegates to embed_query."""
        return self.embed_query(text)

    def embed_chunks(self, chunks: list[str]) -> np.ndarray:
        """
        Embed document chunks in batches.
        No prefix for document-side embeddings (BGE convention).
        Returns a normalised (N, D) float32 array.
        """
        logger.info(f"Embedding {len(chunks)} chunks...")
        vectors = self.model.encode(
            chunks,
            batch_size=32,
            normalize_embeddings=False,
            show_progress_bar=True,
        ).astype(np.float32)
        return self._normalise(vectors)

    def create_index(self, chunks: list[str]) -> tuple[faiss.Index, np.ndarray]:
        """Build a FAISS cosine-similarity index from document chunks."""
        embeddings = self.embed_chunks(chunks)
        index = faiss.IndexFlatIP(self.dimension)   # Inner-product ≡ cosine after normalisation
        index.add(embeddings)
        logger.info(f"FAISS index built with {index.ntotal} vectors.")
        return index, embeddings

    def add_to_index(self, index: faiss.Index, chunks: list[str]) -> tuple[faiss.Index, np.ndarray]:
        """Append new document chunks to an existing FAISS index."""
        embeddings = self.embed_chunks(chunks)
        index.add(embeddings)
        logger.info(f"Added {len(chunks)} vectors. FAISS index now has {index.ntotal} vectors.")
        return index, embeddings

    def save_index(
        self, index: faiss.Index, chunks: list[str], path: str = settings.INDEX_PATH
    ) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            faiss.write_index(index, path)

            chunks_path = path + ".json"
            with open(chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)

            logger.info(f"FAISS index saved → {path}")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    def load_index(
        self, path: str = settings.INDEX_PATH
    ) -> tuple[faiss.Index, list[str]] | tuple[None, None]:
        chunks_path = path + ".json"
        if os.path.exists(path) and os.path.exists(chunks_path):
            try:
                index = faiss.read_index(path)
                with open(chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                logger.info(f"FAISS index loaded ← {path}  ({index.ntotal} vectors)")
                return index, chunks
            except Exception as e:
                logger.error(f"Failed to load FAISS index: {e}")
                return None, None
        return None, None
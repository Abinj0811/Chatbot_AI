import faiss
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retriever with Maximal Marginal Relevance (MMR) re-ranking.

    Why MMR?
    --------
    Standard top-k often returns near-duplicate chunks (e.g. the same leave
    policy rule repeated across overlapping windows).  MMR balances:
        - Relevance   : similarity of each candidate to the query
        - Diversity   : dissimilarity of each candidate to already-chosen chunks

    Score formula:
        MMR(cᵢ) = λ · sim(cᵢ, query) − (1−λ) · max_{cⱼ∈selected} sim(cᵢ, cⱼ)
    """

    def __init__(self, embedder, index: faiss.Index, chunks: list[str]):
        self.embedder = embedder
        self.index = index
        self.chunks = chunks

    def _mmr(
        self,
        query_vec: np.ndarray,
        candidate_idx: list[int],
        top_k: int,
        lambda_mmr: float,
    ) -> list[int]:
        """Greedy MMR. Returns up to top_k chunk indices."""
        if not candidate_idx:
            return []

        candidate_texts = [self.chunks[i] for i in candidate_idx]
        
        # HUGE PERFORMANCE FIX: Instead of re-embedding the candidate chunks using the
        # slow model on CPU, we can just extract the already-computed vectors from FAISS!
        cand_vecs = np.vstack([self.index.reconstruct(i) for i in candidate_idx])  # (N, D)
        q = query_vec[0]                                          # (D,)
        query_sims = cand_vecs @ q                                # (N,)

        selected_pos: list[int] = []
        remaining_pos: list[int] = list(range(len(candidate_idx)))

        for _ in range(min(top_k, len(candidate_idx))):
            if not remaining_pos:
                break

            if not selected_pos:
                best = max(remaining_pos, key=lambda p: float(query_sims[p]))
            else:
                sel_vecs = cand_vecs[selected_pos]  # (S, D)

                def mmr_score(p: int, sv=sel_vecs) -> float:
                    relevance = float(query_sims[p])
                    redundancy = float(np.max(cand_vecs[p] @ sv.T))
                    return lambda_mmr * relevance - (1 - lambda_mmr) * redundancy

                best = max(remaining_pos, key=mmr_score)

            selected_pos.append(best)
            remaining_pos.remove(best)

        return [candidate_idx[p] for p in selected_pos]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        fetch_k: int = 20,
        lambda_mmr: float = 0.6,
    ) -> list[str]:
        """
        Retrieve top_k diverse, relevant chunks for a query.

        Parameters
        ----------
        top_k      : Final number of chunks returned to the LLM (default 5).
        fetch_k    : Candidate pool size fetched from FAISS before MMR (default 20).
        lambda_mmr : Relevance-diversity trade-off. 0.6–0.7 works well for HR Q&A.
        """
        if not self.index or not self.chunks:
            logger.warning("Index or chunks are empty. Cannot retrieve.")
            return []

        query_vec = self.embedder.embed_query(query)  # (1, D)

        actual_fetch = min(fetch_k, self.index.ntotal)
        distances, indices = self.index.search(query_vec, actual_fetch)

        candidate_idx = [
            int(i) for i in indices[0]
            if i != -1 and 0 <= int(i) < len(self.chunks)
        ]

        if not candidate_idx:
            logger.warning("FAISS returned no valid candidates.")
            return []

        selected_idx = self._mmr(query_vec, candidate_idx, top_k, lambda_mmr)
        results = [self.chunks[i] for i in selected_idx]

        logger.info(
            f"Retrieved {len(results)} chunks (MMR λ={lambda_mmr}) "
            f"for query: '{query[:70]}'"
        )
        return results
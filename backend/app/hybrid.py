"""使用 RRF (Reciprocal Rank Fusion) 融合两路检索结果。"""
from .knowledge import Chunk, Hit, Retriever


def rrf_fuse(
    ranked_lists: list[list[Hit]],
    top_k: int,
    rrf_constant: int = 60,
) -> list[Hit]:
    """只使用排名融合，不直接混合余弦分数与 BM25 分数。"""
    if rrf_constant < 1:
        raise ValueError("rrf_constant must be positive")
    if top_k < 1:
        return []

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}

    # 每个 ranked_hits 都是一种检索方式返回的、已降序排列的列表。
    for ranked_hits in ranked_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(ranked_hits, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            # 同一 chunk_id 使用同一份原文，融合分数可以累加。
            chunks[chunk_id] = hit.chunk
            contribution = 1 / (rrf_constant + rank)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + contribution

    # 按 RRF 得分从大到小排序；同分时按 chunk_id 排序使结果可复现。
    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [Hit(chunk=chunks[chunk_id], score=scores[chunk_id])
            for chunk_id in ranked_ids[:top_k]]


class HybridRetriever:
    """先分别召回 Dense 和 BM25 候选，再使用 RRF 融合。"""
    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        candidate_k: int = 10,
        rrf_constant: int = 60,
    ):
        if candidate_k < 1 or rrf_constant < 1:
            raise ValueError("candidate_k and rrf_constant must be positive")
        self.dense = dense
        self.lexical = lexical
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant

    def search(self, question: str, k: int) -> list[Hit]:
        if k < 1:
            return []
        # 候选数量至少为最终 Top-K，避免提前丢掉过多结果。
        candidate_count = max(self.candidate_k, k)
        dense_hits = self.dense.search(question, candidate_count)
        lexical_hits = self.lexical.search(question, candidate_count)

        return rrf_fuse(
            ranked_lists=[dense_hits, lexical_hits],
            top_k=k,
            rrf_constant=self.rrf_constant,
        )

    def close(self) -> None:
        # 混合检索器同时持有两个检索器，由它统一关闭时各关闭一次。
        try:
            self.dense.close()
        finally:
            self.lexical.close()

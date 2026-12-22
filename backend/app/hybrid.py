"""普通 RRF 与加权 RRF：基于排名融合不同检索器的结果。"""
import math
from .knowledge import Chunk, Hit, Retriever

# 基于第一轮开发集结果提出的新权重，仍需通过实验验证效果。
DEFAULT_DENSE_WEIGHT = 0.7


def rrf_fuse(
    ranked_lists: list[list[Hit]],
    top_k: int,
    rrf_constant: int = 60,
    weights: list[float] | None = None,
) -> list[Hit]:
    """按排名融合，weights 与检索结果列表一一对应；省略时每路权重为 1。"""
    if rrf_constant < 1:
        raise ValueError("rrf_constant must be positive")
    if top_k < 1 or not ranked_lists:
        return []

    # 不传权重就保留旧版等权 RRF，可用于历史基线对照。
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists")
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
        raise ValueError("weights must be finite, non-negative and at least one positive")

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}

    # zip 把每路排名和对应的权重配对，例如 Dense 对应 0.7。
    for ranked_hits, weight in zip(ranked_lists, weights):
        if weight == 0:
            continue
        seen: set[str] = set()
        for rank, hit in enumerate(ranked_hits, start=1):
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            # 同一 chunk_id 使用同一份原文，融合分数可以累加。
            chunks[chunk_id] = hit.chunk
            # 加权 RRF：每路贡献 = 对应权重 / (平滑常数 + 排名)。
            contribution = weight / (rrf_constant + rank)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + contribution

    # 按 RRF 得分从大到小排序；同分时按 chunk_id 排序使结果可复现。
    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [Hit(chunk=chunks[chunk_id], score=scores[chunk_id])
            for chunk_id in ranked_ids[:top_k]]


class HybridRetriever:
    """分别召回 Dense 和 BM25 候选，默认使用 0.7 / 0.3 加权 RRF。"""
    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        candidate_k: int = 10,
        rrf_constant: int = 60,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
    ):
        if candidate_k < 1 or rrf_constant < 1:
            raise ValueError("candidate_k and rrf_constant must be positive")
        if not 0 <= dense_weight <= 1:
            raise ValueError("dense_weight must be between 0 and 1")
        self.dense = dense
        self.lexical = lexical
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant
        self.dense_weight = dense_weight
        self.lexical_weight = 1.0 - dense_weight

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
            weights=[self.dense_weight, self.lexical_weight],
        )

    def close(self) -> None:
        # 混合检索器同时持有两个检索器，由它统一关闭时各关闭一次。
        try:
            self.dense.close()
        finally:
            self.lexical.close()

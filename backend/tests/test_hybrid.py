import pytest
from app.hybrid import HybridRetriever, rrf_fuse
from app.knowledge import Chunk, Hit


def make_hit(chunk_id: str, score: float) -> Hit:
    return Hit(Chunk(chunk_id, chunk_id, "demo.md", chunk_id), score)


def test_rrf_shared_document():
    dense = [make_hit("A", 0.9), make_hit("B", 0.8), make_hit("C", 0.7)]
    lexical = [make_hit("B", 35), make_hit("D", 15), make_hit("A", 10)]
    fused = rrf_fuse([dense, lexical], top_k=3)
    assert [hit.chunk.chunk_id for hit in fused] == ["B", "A", "D"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert len({hit.chunk.chunk_id for hit in fused}) == 3


def test_rrf_does_not_add_raw_scores():
    a = make_hit("A", 0.001)
    b = make_hit("B", 10000)
    # 每个文档都在一个列表排第一名；原分数差再大，RRF 得分也一致。
    fused = rrf_fuse([[a], [b]], top_k=2)
    assert fused[0].score == fused[1].score == pytest.approx(1 / 61)


def test_rrf_empty_and_duplicates():
    a = make_hit("A", 0.8)
    assert rrf_fuse([[], []], top_k=3) == []
    assert rrf_fuse([[a, a]], top_k=3)[0].score == pytest.approx(1 / 61)


class FakeRetriever:
    """独立测试融合，避免真的调用 Embedding API 和 Milvus。"""
    def __init__(self, hits: list[Hit]):
        self.hits = hits
        self.requested_k = None
        self.closed = False

    def search(self, question: str, k: int) -> list[Hit]:
        self.requested_k = k
        return self.hits[:k]

    def close(self) -> None:
        self.closed = True


def test_hybrid_candidates_and_close():
    dense = FakeRetriever([make_hit("A", 0.9), make_hit("B", 0.8)])
    lexical = FakeRetriever([make_hit("B", 30), make_hit("C", 10)])
    hybrid = HybridRetriever(dense, lexical, candidate_k=10)
    assert hybrid.search("test", 1)[0].chunk.chunk_id == "B"
    assert dense.requested_k == lexical.requested_k == 10
    hybrid.close()
    assert dense.closed and lexical.closed

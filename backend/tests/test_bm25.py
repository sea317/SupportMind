from app.bm25 import BM25Retriever
from app.knowledge import Chunk


def example_chunks() -> list[Chunk]:
    return [
        Chunk("e3:1", "E3", "e3.md", "E3 耳机 续航 8 小时"),
        Chunk("e3pro:1", "E3 Pro", "e3pro.md", "E3 Pro 耳机 续航 10 小时"),
        Chunk("e5:1", "E5", "e5.md", "E5 耳机 续航 12 小时"),
    ]


def test_df_and_idf():
    retriever = BM25Retriever(example_chunks())
    assert retriever.doc_freq["pro"] == 1
    assert retriever.doc_freq["续航"] == 3
    assert retriever.idf["pro"] > retriever.idf["续航"]


def test_exact_model_and_top_k():
    retriever = BM25Retriever(example_chunks())
    hits = retriever.search("E3 Pro 续航", 2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "e3pro:1"
    assert hits[0].score >= hits[1].score > 0


def test_no_match():
    retriever = BM25Retriever(example_chunks())
    assert retriever.search("zzzxxyyqqqq", 3) == []

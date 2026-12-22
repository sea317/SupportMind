"""BM25 词面检索器：独立实现，暂不影响当前 Milvus 问答接口。"""
from collections import Counter
import math

from .knowledge import Chunk, Hit, features


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25 requires at least one chunk")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be in [0, 1]")

        self.chunks = chunks
        self.k1 = k1  # 词频饱和程度
        self.b = b    # 文档长度归一化程度

        # 1. 复用已有 features()：英文/数字词元 + 中文相邻两字词元。
        # 每个 Counter 保存该文档片段中的词元及出现次数。
        self.term_frequencies = [features(chunk.text) for chunk in chunks]

        # 2. 文档长度：按词元数（含重复）计算，而不是字符数。
        self.doc_lengths = [sum(tf.values()) for tf in self.term_frequencies]
        self.avg_doc_length = sum(self.doc_lengths) / len(chunks)
        if self.avg_doc_length == 0:
            raise ValueError("BM25 corpus contains no tokens")

        # 3. 统计 DF：每个词元出现在多少个不同的文档片段中。
        self.doc_freq = Counter()
        for tf in self.term_frequencies:
            self.doc_freq.update(tf.keys())

        # 4. 计算 IDF：罕见词元（例如特定型号）的权重通常更高。
        n_docs = len(chunks)
        self.idf = {}
        for term, df in self.doc_freq.items():
            self.idf[term] = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, question: str, k: int) -> list[Hit]:
        """为每个片段计算 BM25 分数，返回得分大于 0 的前 k 条。"""
        if k < 1:
            return []

        # 本实现将重复的查询词元视为一次，避免重复用词主导检索。
        query_terms = features(question).keys()
        hits = []

        for index, chunk in enumerate(self.chunks):
            tf = self.term_frequencies[index]
            doc_length = self.doc_lengths[index]
            score = 0.0

            # BM25 的文档长度归一化项，可在每个文档内复用。
            length_norm = self.k1 * (
                1 - self.b + self.b * doc_length / self.avg_doc_length
            )

            for term in query_terms:
                frequency = tf[term]  # Counter 中不存在的词元返回 0
                if frequency == 0:
                    continue

                # BM25：IDF × 词频饱和与文档长度归一化后的权重
                term_score = self.idf[term] * (
                    frequency * (self.k1 + 1) / (frequency + length_norm)
                )
                score += term_score

            if score > 0:
                hits.append(Hit(chunk=chunk, score=score))

        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]

    def close(self) -> None:
        # 词频统计保存在 Python 内存中，不需要关闭数据库连接。
        pass


if __name__ == "__main__":
    # 在 backend 目录执行：python -m app.bm25 "E3 耳机单次续航多久？"
    import sys
    from .config import DATA_DIR
    from .knowledge import load_chunks

    question = sys.argv[1] if len(sys.argv) > 1 else "E3 耳机单次续航多久？"
    retriever = BM25Retriever(load_chunks(DATA_DIR))
    print("问题：", question)
    print("查询词频：", features(question))
    for rank, hit in enumerate(retriever.search(question, 3), start=1):
        print(f"{rank}. {hit.chunk.chunk_id}  BM25={hit.score:.4f}")
        print(hit.chunk.text)
        print()

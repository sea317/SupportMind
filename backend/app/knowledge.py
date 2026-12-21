"""Sample corpus ingestion, chunking and two explicit retrieval modes."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from collections import Counter
import math
from typing import Protocol

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    filename: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, question: str, k: int) -> list[Hit]: ...
    def close(self) -> None: ...


def load_chunks(directory: Path) -> list[Chunk]:
    """Preserve heading-level context; split long sections further."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=60,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            continue
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip()
        sections = re.split(r"(?m)^##\s+", "\n".join(lines[1:]))
        index = 0
        for section in sections:
            if not section.strip():
                continue
            for text in splitter.split_text(f"{title}\n{section.strip()}"):
                index += 1
                chunks.append(Chunk(f"{path.stem}:{index}", title, path.name, text))
    if not chunks:
        raise ValueError("No knowledge chunks found")
    return chunks


def features(text: str) -> Counter:
    """Tiny lexical baseline: Latin words and Chinese character bigrams."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        words.extend(run[i:i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            words.append(run)
    return Counter(words)


class DemoRetriever:
    """Offline baseline for validating API flow; not semantic vector search."""
    def __init__(self, chunks: list[Chunk]):
        self.items = [(chunk, features(chunk.text)) for chunk in chunks]

    def search(self, question: str, k: int) -> list[Hit]:
        query = features(question)
        norm_q = math.sqrt(sum(value ** 2 for value in query.values()))
        if not norm_q:
            return []
        hits = []
        for chunk, terms in self.items:
            overlap = sum(count * terms[term] for term, count in query.items())
            norm_d = math.sqrt(sum(value ** 2 for value in terms.values()))
            if overlap and norm_d:
                hits.append(Hit(chunk, overlap / (norm_q * norm_d)))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]

    def close(self) -> None:
        pass


class MilvusRetriever:
    """Real dense retrieval. Reuses the index for identical corpus/model."""
    def __init__(self, chunks: list[Chunk], settings: Settings):
        from langchain_openai import OpenAIEmbeddings
        from pymilvus import MilvusClient

        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
            request_timeout=30,
            max_retries=1,
        )
        options = {"uri": settings.milvus_uri, "timeout": 30}
        if settings.milvus_token:
            options["token"] = settings.milvus_token
        self.client = MilvusClient(**options)
        digest = sha256((settings.embedding_base_url + "\0" + settings.embedding_model + "\0" +
                         "\n".join(f"{c.chunk_id}\0{c.text}" for c in chunks)).encode()).hexdigest()[:16]
        self.collection = f"supportmind_day1_{digest}"
        try:
            if not self.client.has_collection(self.collection):
                vectors = self.embeddings.embed_documents([c.text for c in chunks])
                if len(vectors) != len(chunks) or not vectors or not vectors[0]:
                    raise RuntimeError("Embedding service returned unexpected vectors")
                self.client.create_collection(
                    collection_name=self.collection,
                    dimension=len(vectors[0]), metric_type="COSINE", auto_id=False,
                    consistency_level="Strong", enable_dynamic_field=True,
                )
                try:
                    self.client.insert(collection_name=self.collection, data=[
                        {"id": n, "vector": vec, "chunk_id": c.chunk_id,
                         "title": c.title, "filename": c.filename, "text": c.text}
                        for n, (c, vec) in enumerate(zip(chunks, vectors), start=1)
                    ])
                    self.client.flush(self.collection)
                except Exception:
                    # Only clean up the new collection we just created, not an existing index.
                    self.client.drop_collection(self.collection)
                    raise
            self.client.load_collection(self.collection)
        except Exception:
            self.client.close()
            raise

    def search(self, question: str, k: int) -> list[Hit]:
        vector = self.embeddings.embed_query(question)
        results = self.client.search(
            collection_name=self.collection, data=[vector], limit=k,
            search_params={"metric_type": "COSINE", "params": {}},
            output_fields=["chunk_id", "title", "filename", "text"],
            consistency_level="Strong",
        )
        return [Hit(Chunk(**{key: item["entity"][key] for key in ("chunk_id", "title", "filename", "text")}),
                    float(item["distance"])) for item in results[0]]

    def close(self) -> None:
        self.client.close()

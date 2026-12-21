from contextlib import asynccontextmanager
import logging
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from .config import DATA_DIR, Settings
from .knowledge import DemoRetriever, MilvusRetriever, load_chunks
from .rag import RAGService

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    citation: str
    chunk_id: str
    title: str
    filename: str
    text: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    mode: Literal["demo", "milvus"]
    latency_ms: int


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or Settings.from_env()
        chunks = load_chunks(DATA_DIR)
        retriever = DemoRetriever(chunks) if cfg.mode == "demo" else MilvusRetriever(chunks, cfg)
        try:
            app.state.rag = RAGService(retriever, cfg)
            app.state.settings = cfg
            app.state.chunks = chunks
            yield
        finally:
            retriever.close()

    app = FastAPI(title="SupportMind", version="0.1.0", lifespan=lifespan,
                  description="企业智能售后助手 · 第一天基线")

    @app.get("/api/health")
    def health(request: Request):
        return {"status": "ok", "mode": request.app.state.settings.mode,
                "chunk_count": len(request.app.state.chunks)}

    @app.get("/api/documents")
    def documents(request: Request):
        catalog = {}
        for chunk in request.app.state.chunks:
            item = catalog.setdefault(chunk.filename, {"filename": chunk.filename,
                                                        "title": chunk.title, "chunk_count": 0})
            item["chunk_count"] += 1
        return list(catalog.values())

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request):
        try:
            return request.app.state.rag.answer(payload.question, payload.top_k)
        except Exception as exc:
            # Avoid returning provider internals or secrets to the browser.
            logger.error("RAG pipeline failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail="检索或模型服务出错，请检查后端配置与服务状态。") from exc

    return app


app = create_app()

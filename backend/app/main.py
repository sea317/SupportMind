# 从标准库导入异步上下文管理器装饰器，用于定义应用的生命周期钩子
from contextlib import asynccontextmanager
# 导入日志标准库，用于记录服务运行和错误信息
import logging
# 导入 Annotated（给类型附加约束）和 Literal（限定字面量取值）用于类型标注
from typing import Annotated, Literal
from threading import Lock

# 从 FastAPI 导入应用类、HTTP 异常类和请求对象
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
# 从 pydantic 导入数据模型基类、字段约束和字符串约束
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# 导入数据目录常量和配置类，用于定位文档及确定运行模式
from .config import BACKEND_DIR, DATA_DIR, Settings
# 导入两种检索器实现（内存演示 / Milvus 向量库）和文档加载函数
from .knowledge import DemoRetriever, MilvusRetriever, load_chunks
# 导入 BM25 和 RRF 混合检索器。
from .bm25 import BM25Retriever
from .hybrid import HybridRetriever
# 导入 RAG 服务，负责串联检索与答案生成
from .rag import RAGService
from .agent_service import AgentSessionService, AgentServiceError

# 创建本模块专属的 logger，使日志能标明来源模块
logger = logging.getLogger(__name__)
# 前端构建产物不提交 Git；存在时可由 FastAPI 直接服务。
FRONTEND_DIST = BACKEND_DIR.parent / "frontend" / "dist"


# 聊天请求模型：校验前端调用 POST /api/chat 时提交的参数
class ChatRequest(BaseModel):
    # 用户问题：字符串，自动去除首尾空白，长度限制为 2~1000 个字符
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]
    # 可选的检索条数：默认 None，若传入则必须位于 1~10 之间
    top_k: int | None = Field(default=None, ge=1, le=10)
    # 可选择向量检索或混合检索；默认 dense 以保留原有行为。
    retrieval_strategy: Literal["dense", "hybrid"] = "dense"


# 引用来源模型：描述返回给前端的一条证据
class Source(BaseModel):
    # 便于阅读的引用编号，例如 "[1]"
    citation: str
    # 文档块的唯一标识
    chunk_id: str
    # 文档标题
    title: str
    # 来源文件名
    filename: str
    # 文档块的原文片段
    text: str
    # 该块的检索得分；具体含义取决于响应中的 retrieval_strategy。
    score: float


# 聊天响应模型：定义 POST /api/chat 的返回结构
class ChatResponse(BaseModel):
    # 模型生成的最终答案
    answer: str
    # 答案所依据的来源列表
    sources: list[Source]
    # 当前检索模式："demo" 为内存演示检索，"milvus" 为向量库检索
    mode: Literal["demo", "milvus"]
    # 实际使用的检索策略：demo / dense / hybrid。
    retrieval_strategy: Literal["demo", "dense", "hybrid"]
    # 本次请求的处理耗时（毫秒）
    latency_ms: int
    retrieval_ms: int
    generation_ms: int
    # 缺失时为 null；仅指聊天模型 Token，不包含 Embedding API。
    token_usage: dict[str, int] | None = None


# Agent 接口单独定义消息与审批参数，客户端不能传入待执行的 SQL 或修改草稿。
SessionID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class AgentChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]
    session_id: SessionID | None = None


class AgentApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: SessionID
    approval_id: SessionID
    decision: Literal["approve", "reject"]


# 应用工厂函数：按配置创建 FastAPI 实例；settings 为空时从环境变量读取
def create_app(settings: Settings | None = None) -> FastAPI:
    # 定义异步上下文管理器，用于管理应用启动与关闭阶段的资源
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 优先使用传入的配置，否则从环境变量加载配置
        cfg = settings or Settings.from_env()
        # 从数据目录读取并切分所有文档块
        chunks = load_chunks(DATA_DIR)
        # 根据运行模式选择检索器：demo 模式用内存检索，否则用 Milvus 向量检索
        retriever = DemoRetriever(chunks) if cfg.mode == "demo" else MilvusRetriever(chunks, cfg)
        # 先设为 None，只有真实模式才创建混合检索器。
        hybrid = None
        # 启动阶段：把共享依赖挂到 app.state 上，供各路由访问。
        try:
            if cfg.mode == "milvus":
                # BM25 使用与 Milvus 相同的 chunks；复用已创建的 MilvusRetriever。
                hybrid = HybridRetriever(retriever, BM25Retriever(chunks), candidate_k=10)
            # 两种检索方式共用一个 RAG 服务和大模型客户端。
            app.state.rag = RAGService(retriever, cfg, hybrid)
            # 保存配置对象，供路由读取当前运行模式
            app.state.settings = cfg
            # 保存文档块列表，供健康检查和文档目录接口使用
            app.state.chunks = chunks
            # Agent 延迟初始化，保留原有 RAG 启动与离线测试行为。
            app.state.hybrid = hybrid
            app.state.agent_service = None
            app.state.agent_lock = Lock()
            # 挂起于此，表示应用进入运行状态并开始接收请求
            yield
        # 关闭阶段：无论是否发生异常都执行清理
        finally:
            # HybridRetriever 负责关闭两个子检索器；避免重复关闭共享 Milvus。
            if hybrid is not None:
                hybrid.close()
            else:
                retriever.close()

    # 创建 FastAPI 应用实例，设置标题、版本、生命周期钩子和描述
    app = FastAPI(title="SupportMind", version="0.3.0", lifespan=lifespan,
                  description="企业智能售后助手 · RAG 与 Agent 工单审批")

    # 注册健康检查接口：GET /api/health
    @app.get("/api/health")
    def health(request: Request):
        # 返回服务状态、当前运行模式以及已加载的文档块数量
        return {"status": "ok", "mode": request.app.state.settings.mode,
                "chunk_count": len(request.app.state.chunks)}

    # 注册文档目录接口：GET /api/documents，按文件聚合返回文档清单
    @app.get("/api/documents")
    def documents(request: Request):
        # 创建以文件名为键的聚合字典
        catalog = {}
        # 遍历全部文档块进行聚合统计
        for chunk in request.app.state.chunks:
            # 文件首次出现时登记条目，否则取已有条目；chunk_count 初始为 0
            item = catalog.setdefault(chunk.filename, {"filename": chunk.filename,
                                                        "title": chunk.title, "chunk_count": 0})
            # 每个文档块让该文件的计数加一
            item["chunk_count"] += 1
        # 只返回值列表，即每个文件一条汇总记录
        return list(catalog.values())

    # 注册聊天接口：POST /api/chat，使用 ChatResponse 约束响应结构
    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request):
        # demo 没有真实 Dense 检索，不允许将两种词面检索冒充混合检索。
        if payload.retrieval_strategy == "hybrid" and request.app.state.settings.mode != "milvus":
            raise HTTPException(status_code=400, detail="混合检索需要启用 Milvus 模式。")
        # 捕获 RAG 流程中的异常，避免把内部错误细节暴露给前端。
        try:
            # 将前端选择的策略传给 RAGService，默认行为保持不变。
            return request.app.state.rag.answer(payload.question, payload.top_k, payload.retrieval_strategy)
        except Exception as exc:
            # 仅记录异常类型名，避免把提供商内部信息或密钥写入日志或响应
            logger.error("RAG pipeline failed: %s", type(exc).__name__)
            # 统一返回 502 状态码和面向用户的中文提示
            raise HTTPException(status_code=502, detail="检索或模型服务出错，请检查后端配置与服务状态。") from exc

    def agent_service(request: Request) -> AgentSessionService:
        state = request.app.state
        if state.settings.mode != "milvus" or state.hybrid is None:
            raise HTTPException(status_code=400, detail="Agent 工作台需要真实 Milvus 模式及 MySQL 业务库。")
        with state.agent_lock:
            if state.agent_service is None:
                try:
                    state.agent_service = AgentSessionService.from_settings(state.settings, state.hybrid)
                except Exception as exc:
                    logger.warning("Agent initialization failed: %s", type(exc).__name__)
                    raise HTTPException(status_code=502, detail="Agent 初始化失败，请检查模型及依赖。") from exc
            return state.agent_service

    @app.post("/api/agent/chat")
    def agent_chat(payload: AgentChatRequest, request: Request):
        try:
            return agent_service(request).chat(payload.question, payload.session_id)
        except AgentServiceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/agent/approve")
    def agent_approve(payload: AgentApprovalRequest, request: Request):
        # 只接收会话 ID、服务器签发的审批 ID 与用户决定，绝不接受替换稿件参数。
        try:
            return agent_service(request).approve(payload.session_id, payload.approval_id, payload.decision)
        except AgentServiceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # 必须在所有 API 路由之后挂载前端，避免静态路由截获 /api 和 /docs。
    if (FRONTEND_DIST / "index.html").is_file():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    # 返回构建完成的应用实例
    return app


# 模块级应用对象，供 uvicorn 等服务器直接引用（如 app.main:app）
app = create_app()

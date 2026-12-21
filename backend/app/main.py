# 从标准库导入异步上下文管理器装饰器，用于定义应用的生命周期钩子
from contextlib import asynccontextmanager
# 导入日志标准库，用于记录服务运行和错误信息
import logging
# 导入 Annotated（给类型附加约束）和 Literal（限定字面量取值）用于类型标注
from typing import Annotated, Literal

# 从 FastAPI 导入应用类、HTTP 异常类和请求对象
from fastapi import FastAPI, HTTPException, Request
# 从 pydantic 导入数据模型基类、字段约束和字符串约束
from pydantic import BaseModel, Field, StringConstraints

# 导入数据目录常量和配置类，用于定位文档及确定运行模式
from .config import DATA_DIR, Settings
# 导入两种检索器实现（内存演示 / Milvus 向量库）和文档加载函数
from .knowledge import DemoRetriever, MilvusRetriever, load_chunks
# 导入 RAG 服务，负责串联检索与答案生成
from .rag import RAGService

# 创建本模块专属的 logger，使日志能标明来源模块
logger = logging.getLogger(__name__)


# 聊天请求模型：校验前端调用 POST /api/chat 时提交的参数
class ChatRequest(BaseModel):
    # 用户问题：字符串，自动去除首尾空白，长度限制为 2~1000 个字符
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]
    # 可选的检索条数：默认 None，若传入则必须位于 1~10 之间
    top_k: int | None = Field(default=None, ge=1, le=10)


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
    # 该块的检索相似度分数
    score: float


# 聊天响应模型：定义 POST /api/chat 的返回结构
class ChatResponse(BaseModel):
    # 模型生成的最终答案
    answer: str
    # 答案所依据的来源列表
    sources: list[Source]
    # 当前检索模式："demo" 为内存演示检索，"milvus" 为向量库检索
    mode: Literal["demo", "milvus"]
    # 本次请求的处理耗时（毫秒）
    latency_ms: int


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
        # 启动阶段：把共享依赖挂到 app.state 上，供各路由访问
        try:
            # 创建 RAG 服务，绑定检索器和配置
            app.state.rag = RAGService(retriever, cfg)
            # 保存配置对象，供路由读取当前运行模式
            app.state.settings = cfg
            # 保存文档块列表，供健康检查和文档目录接口使用
            app.state.chunks = chunks
            # 挂起于此，表示应用进入运行状态并开始接收请求
            yield
        # 关闭阶段：无论是否发生异常都执行清理
        finally:
            # 关闭检索器，释放其持有的资源（如连接）
            retriever.close()

    # 创建 FastAPI 应用实例，设置标题、版本、生命周期钩子和描述
    app = FastAPI(title="SupportMind", version="0.1.0", lifespan=lifespan,
                  description="企业智能售后助手 · 第一天基线")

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
        # 捕获 RAG 流程中的异常，避免把内部错误细节暴露给前端
        try:
            # 调用应用状态中的 RAG 服务生成答案
            return request.app.state.rag.answer(payload.question, payload.top_k)
        except Exception as exc:
            # 仅记录异常类型名，避免把提供商内部信息或密钥写入日志或响应
            logger.error("RAG pipeline failed: %s", type(exc).__name__)
            # 统一返回 502 状态码和面向用户的中文提示
            raise HTTPException(status_code=502, detail="检索或模型服务出错，请检查后端配置与服务状态。") from exc

    # 返回构建完成的应用实例
    return app


# 模块级应用对象，供 uvicorn 等服务器直接引用（如 app.main:app）
app = create_app()

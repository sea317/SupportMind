"""Agent 业务工具：产品/工单查询与受审批控制的工单创建。"""
from hashlib import sha256
from langchain.tools import ToolRuntime, tool
from .database import get_product
from .tickets import TicketDraft, create_ticket_record, get_ticket
from .knowledge import Retriever


@tool
def query_product(model: str) -> dict:
    """查询指定产品型号的结构化规格，例如 X7、X7 Pro、C65、E3 或 E3 Pro。

    model 必须是完整产品型号，不要将普通版与 Pro 版混淆。
    返回 found 字段表示是否查询成功；不存在的型号或规格不能编造。
    此工具只查询产品数据库，不创建工单，不修改数据。
    """
    return get_product(model)


@tool
def query_ticket(ticket_id: str) -> dict:
    """根据完整售后工单编号查询实际处理状态，只读，不修改工单。"""
    return get_ticket(ticket_id)


@tool
def create_ticket(model: str, issue: str, attempted_steps: str, contact: str,
                  runtime: ToolRuntime) -> dict:
    """申请创建售后工单。需要完整产品型号、故障现象、已尝试的排查步骤和联系方式。

    信息不全时应先询问，不得编造。必须通过应用的人工确认中间件才能执行。
    这是本地虚构项目演示，联系信息请使用用户提供的测试值，禁止索取银行卡或密码。
    返回实际数据库写入状态及工单编号，未成功时不能声称已创建。
    """
    draft = TicketDraft(model=model, issue=issue, attempted_steps=attempted_steps, contact=contact)
    # runtime 由 LangChain 注入，不是模型可以填写的工具参数。
    # 同一 thread_id + tool_call_id 在重试时保持稳定，以此生成幂等键。
    thread_id = runtime.config.get("configurable", {}).get("thread_id")
    call_id = runtime.tool_call_id
    if not thread_id or not call_id:
        return {"ok": False, "message": "缺少可追踪审批上下文，未创建工单。"}
    request_key = sha256(f"{thread_id}\0{call_id}".encode("utf-8")).hexdigest()
    return create_ticket_record(draft, request_key)


def build_knowledge_tool(retriever: Retriever):
    """把已初始化的混合检索器封装成工具；不会新建 Milvus 连接或调用额外聊天模型。"""
    @tool
    def search_knowledge(question: str) -> dict:
        """检索产品说明书与售后规则，适合故障排查、操作步骤等知识问题。

        返回候选原文、chunk_id、文件名和 RRF 得分。必须核对实际型号和证据；
        分数不是正确率，证据不足时不能编造答案。
        """
        if not 2 <= len(question.strip()) <= 1000:
            return {"found": False, "message": "检索问题长度不合法。"}
        hits = retriever.search(question.strip(), 3)
        return {"found": bool(hits), "retrieval_strategy": "hybrid", "sources": [
            {"chunk_id": hit.chunk.chunk_id, "filename": hit.chunk.filename,
             "title": hit.chunk.title, "text": hit.chunk.text, "score": round(hit.score, 6)}
            for hit in hits
        ]}
    return search_knowledge

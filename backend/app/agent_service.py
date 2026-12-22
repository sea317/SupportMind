"""Web Agent 会话与审批服务：复用 LangChain Agent，不信任客户端传回的草稿参数。"""
from dataclasses import dataclass, field
import json
import logging
from threading import Lock
from time import monotonic
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .agent import build_agent
from .tickets import TicketDraft
from .models import build_chat_model

logger = logging.getLogger(__name__)


class AgentServiceError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class Session:
    session_id: str
    touched: float = field(default_factory=monotonic)
    pending_id: str | None = None
    draft: dict | None = None
    turn_start: int = 0
    decision_used: bool = False
    failed: bool = False

    @property
    def config(self) -> dict:
        return {"recursion_limit": 25, "configurable": {"thread_id": self.session_id}}


TOOL_LABELS = {
    "search_knowledge": "知识库混合检索",
    "query_product": "MySQL 产品查询",
    "query_ticket": "MySQL 工单查询",
    "create_ticket": "MySQL 工单创建",
}


class AgentSessionService:
    """本机单进程演示；通过不透明会话 ID 隔离状态，用锁串行化审批。"""
    def __init__(self, model, retriever):
        self.checkpointer = InMemorySaver()
        self.agent = build_agent(model, allow_ticket_creation=True, retriever=retriever,
                                 checkpointer=self.checkpointer)
        self.sessions: dict[str, Session] = {}
        # 仅 Agent 请求串行处理；原有 RAG 接口不受此锁影响。
        self.lock = Lock()
        self.ttl_seconds = 1800
        self.max_sessions = 50

    @classmethod
    def from_settings(cls, settings, retriever):
        return cls(build_chat_model(settings, tool_calling=True), retriever)

    def _prune(self):
        now = monotonic()
        expired = [sid for sid, session in self.sessions.items() if now - session.touched > self.ttl_seconds]
        for sid in expired:
            self.checkpointer.delete_thread(sid)
            del self.sessions[sid]
        if len(self.sessions) >= self.max_sessions:
            oldest = min(self.sessions.values(), key=lambda s: s.touched)
            self.checkpointer.delete_thread(oldest.session_id)
            del self.sessions[oldest.session_id]

    def _find(self, session_id: str) -> Session:
        session = self.sessions.get(session_id)
        if session is None or monotonic() - session.touched > self.ttl_seconds:
            raise AgentServiceError(404, "会话不存在或已过期，请开启新会话。")
        if session.failed:
            raise AgentServiceError(409, "本会话执行异常；请在 Navicat 或查询工单中核对结果，再开启新会话。")
        session.touched = monotonic()
        return session

    def chat(self, question: str, session_id: str | None = None) -> dict:
        with self.lock:
            if session_id is None:
                self._prune()
                session = Session(uuid4().hex)
                self.sessions[session.session_id] = session
            else:
                session = self._find(session_id)
                if session.pending_id is not None:
                    raise AgentServiceError(409, "请先确认或取消当前工单草稿。")
            session.decision_used = False
            try:
                previous = self.agent.get_state(session.config).values.get("messages", []) if session_id is not None else []
                session.turn_start = len(previous)
                result = self.agent.invoke({"messages": [HumanMessage(content=question)]}, config=session.config)
                return self._response(session, result)
            except Exception as exc:
                session.failed = True
                logger.warning("Agent chat failed: %s", type(exc).__name__)
                raise AgentServiceError(502, "Agent 执行异常，请检查模型、知识库或 MySQL 连接并开启新会话。") from exc

    def approve(self, session_id: str, approval_id: str, decision: str) -> dict:
        if decision not in {"approve", "reject"}:
            raise AgentServiceError(400, "不支持的审批决定。")
        with self.lock:
            session = self._find(session_id)
            if session.pending_id is None or session.pending_id != approval_id:
                raise AgentServiceError(409, "该审批已处理或已失效，不会再次执行写入。")
            # 在恢复前消耗审批 ID；即使网络响应失败，重复请求也不能再次批准。
            session.pending_id = None
            session.draft = None
            session.decision_used = True
            value = {"type": decision}
            if decision == "reject":
                value["message"] = "用户取消本次创建；不要重复申请。"
            try:
                result = self.agent.invoke(Command(resume={"decisions": [value]}), config=session.config)
                return self._response(session, result)
            except Exception as exc:
                session.failed = True
                logger.warning("Agent approval failed: %s", type(exc).__name__)
                raise AgentServiceError(502, "审批后执行异常，结果可能已保存。请先核对 MySQL，不要重复创建。") from exc

    def _response(self, session: Session, result: dict) -> dict:
        # 每个用户回合至多审阅一个有效工单；无效或再次提出的草稿自动拒绝，不写入。
        for _ in range(4):
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            if len(interrupts) != 1:
                raise RuntimeError("Unexpected interrupt structure")
            actions = interrupts[0].value["action_requests"]
            if not actions or any(action["name"] != "create_ticket" for action in actions):
                raise RuntimeError("Unexpected approval action")
            valid_draft = None
            if len(actions) == 1 and not session.decision_used:
                try:
                    valid_draft = TicketDraft.model_validate(actions[0]["args"]).model_dump()
                except ValueError:
                    pass
            if valid_draft is not None:
                session.pending_id = uuid4().hex
                session.draft = valid_draft
                return self._format(session, result, "approval_required")
            session.decision_used = True
            result = self.agent.invoke(Command(resume={"decisions": [
                {"type": "reject", "message": "草稿缺少必填字段、包含多笔工单或本轮已有审批决定。禁止继续创建。"}
                for _ in actions
            ]}), config=session.config)
        if result.get("__interrupt__"):
            raise RuntimeError("Too many approval interruptions")
        session.pending_id = None
        session.draft = None
        return self._format(session, result, "completed")

    def _format(self, session: Session, result: dict, status: str) -> dict:
        # 只返回本轮工具结果，避免界面将历史查询误作本轮证据。
        messages = result.get("messages", [])[session.turn_start:]
        sources, tickets, events = {}, {}, []
        for message in messages:
            if not isinstance(message, ToolMessage) or message.name not in TOOL_LABELS:
                continue
            try:
                data = json.loads(message.content) if isinstance(message.content, str) else {}
            except (ValueError, TypeError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            name = message.name
            ok = message.status != "error" and bool(data.get("ok", data.get("found", False)))
            events.append({"name": name, "label": TOOL_LABELS[name], "success": ok})
            if name == "search_knowledge" and ok:
                for source in data.get("sources", []):
                    sources[source["chunk_id"]] = source
            if name in {"query_ticket", "create_ticket"} and ok and "ticket" in data:
                ticket = data["ticket"]
                tickets[ticket["ticket_id"]] = {key: ticket.get(key) for key in
                    ("ticket_id", "product_model", "status", "status_label", "created_at")}
        answer = None
        if status == "completed":
            last = messages[-1] if messages else None
            if not isinstance(last, AIMessage) or last.tool_calls or not isinstance(last.content, str) or not last.content.strip():
                raise RuntimeError("No final assistant answer")
            answer = last.content
        return {"session_id": session.session_id, "status": status, "answer": answer,
                "approval": {"approval_id": session.pending_id, "draft": session.draft}
                if session.pending_id else None,
                "tool_events": events, "sources": list(sources.values()), "tickets": list(tickets.values())}

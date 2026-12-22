"""统一构建 OpenAI 兼容聊天模型客户端。"""
from urllib.parse import urlparse

from .config import Settings


def build_chat_model(settings: Settings, *, tool_calling: bool = False):
    """保留原有 RAG 与 Agent 的参数；工具模式关闭 DeepSeek 思考以兼容多轮工具调用。"""
    from langchain_openai import ChatOpenAI

    options = {}
    if tool_calling:
        options["max_tokens"] = 1024
        if urlparse(settings.llm_base_url).hostname == "api.deepseek.com":
            options["extra_body"] = {"thinking": {"type": "disabled"}}

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
        timeout=45,
        max_retries=1,
        **options,
    )

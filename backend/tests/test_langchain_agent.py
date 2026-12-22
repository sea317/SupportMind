"""测试 create_agent 自动工具调用循环，不调用真实模型或 MySQL。"""
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import app.agent_tools as agent_tools
from app.agent import build_agent


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        # 模拟支持工具绑定的聊天模型；按 responses 顺序返回预设消息。
        return self


def tool_request():
    return AIMessage(content='', tool_calls=[{
        'name': 'query_product', 'args': {'model': 'X7 Pro'},
        'id': 'call_1', 'type': 'tool_call',
    }])


def test_agent_calls_product_tool(monkeypatch):
    calls = []
    def fake_get_product(model):
        calls.append(model)
        return {'found': True, 'product': {'model': model, 'pd_input_max_w': 140}}

    monkeypatch.setattr(agent_tools, 'get_product', fake_get_product)
    model = FakeToolModel(responses=[tool_request(), AIMessage(content='最高 140W。')])
    result = build_agent(model).invoke({'messages': [HumanMessage(content='X7 Pro 功率？')]})
    assert calls == ['X7 Pro']
    assert isinstance(result['messages'][-2], ToolMessage)
    assert result['messages'][-2].tool_call_id == 'call_1'
    assert '140' in result['messages'][-1].content


def test_agent_tool_error_middleware(monkeypatch):
    def fake_get_product(model):
        raise RuntimeError('private database detail')

    monkeypatch.setattr(agent_tools, 'get_product', fake_get_product)
    model = FakeToolModel(responses=[tool_request(), AIMessage(content='暂时无法确认。')])
    result = build_agent(model).invoke({'messages': [HumanMessage(content='查询 X7 Pro')]})
    tool_result = result['messages'][-2]
    assert isinstance(tool_result, ToolMessage)
    assert tool_result.status == 'error'
    assert 'private database detail' not in tool_result.content
    assert '无法确认' in result['messages'][-1].content

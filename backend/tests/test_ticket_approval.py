"""验证 HITL：未批准时不执行写入，拒绝不写入，批准后才写入。"""
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import app.agent_tools as agent_tools
from app.agent import build_agent


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize('decision', ['approve', 'reject'])
def test_ticket_write_requires_approval(monkeypatch, decision):
    writes = []

    def fake_create_ticket(draft, request_key):
        writes.append((draft.model, request_key))
        return {'ok': True, 'ticket': {'ticket_id': 'SM-TEST', 'status': 'pending'}}

    monkeypatch.setattr(agent_tools, 'create_ticket_record', fake_create_ticket)
    # runtime 只能由框架注入，而非模型自行指定。
    properties = agent_tools.create_ticket.tool_call_schema.model_json_schema()['properties']
    assert 'runtime' not in properties

    request = AIMessage(content='', tool_calls=[{
        'name': 'create_ticket', 'id': 'call_ticket_1', 'type': 'tool_call',
        'args': {'model': 'X7', 'issue': '黑屏', 'attempted_steps': '换线', 'contact': 'demo@example.com'},
    }])
    model = FakeToolModel(responses=[request, AIMessage(content='处理完成。')])
    agent = build_agent(model, allow_ticket_creation=True)
    config = {'configurable': {'thread_id': uuid4().hex}}
    paused = agent.invoke({'messages': [HumanMessage(content='申请创建测试工单')]}, config=config)

    assert writes == []  # 中断时绝对不能调用实际写数据库的函数。
    assert len(paused['__interrupt__']) == 1
    actions = paused['__interrupt__'][0].value['action_requests']
    assert actions[0]['name'] == 'create_ticket'
    assert actions[0]['args']['model'] == 'X7'

    final = agent.invoke(Command(resume={'decisions': [{'type': decision}]}), config=config)
    assert not final.get('__interrupt__')
    if decision == 'approve':
        assert len(writes) == 1
        assert writes[0][0] == 'X7' and len(writes[0][1]) == 64
    else:
        assert writes == []

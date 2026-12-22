"""验证网页 Agent 服务：实际 LangChain 审批机制 + 模拟模型/数据库/检索器。"""
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import app.agent_tools as agent_tools
from app.agent_service import AgentServiceError, AgentSessionService
from app.knowledge import Chunk, Hit


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class FakeRetriever:
    def search(self, question, k):
        return [Hit(Chunk('hub-x7:1', 'X7', 'hub-x7.md', '请检查 HDMI 线材。'), 0.016)]

    def close(self):
        pass


def request_tool(name, args, call_id='call_1'):
    return AIMessage(content='', tool_calls=[{
        'name': name, 'args': args, 'id': call_id, 'type': 'tool_call',
    }])


def ticket_request():
    return request_tool('create_ticket', {
        'model': 'X7', 'issue': '显示器黑屏', 'attempted_steps': '更换线材', 'contact': 'demo@example.com',
    })


@pytest.mark.parametrize('decision', ['approve', 'reject'])
def test_web_approval_one_time(monkeypatch, decision):
    writes = []

    def fake_create(draft, key):
        writes.append(key)
        return {'ok': True, 'ticket': {'ticket_id': 'SM-DEMO', 'product_model': draft.model, 'status': 'pending',
                                       'status_label': '待处理', 'created_at': '2026-12-22 19:00:00'}}

    monkeypatch.setattr(agent_tools, 'create_ticket_record', fake_create)
    model = FakeToolModel(responses=[ticket_request(), AIMessage(content='处理完成。')])
    service = AgentSessionService(model, FakeRetriever())
    paused = service.chat('申请测试工单')
    assert paused['status'] == 'approval_required' and writes == []
    assert paused['approval']['draft']['model'] == 'X7'
    sid, aid = paused['session_id'], paused['approval']['approval_id']
    # 等待确认时禁止发新问题，错误审批 ID 也不能触发写入。
    with pytest.raises(AgentServiceError) as error:
        service.chat('继续', sid)
    assert error.value.status_code == 409
    with pytest.raises(AgentServiceError):
        service.approve(sid, 'wrong-id', 'approve')
    assert not writes
    final = service.approve(sid, aid, decision)
    assert final['status'] == 'completed'
    assert len(writes) == (1 if decision == 'approve' else 0)
    if decision == 'approve':
        assert final['tickets'][0]['ticket_id'] == 'SM-DEMO'
    # 即使重复提交审批请求，也不会再执行工具。
    with pytest.raises(AgentServiceError) as error:
        service.approve(sid, aid, 'approve')
    assert error.value.status_code == 409
    assert len(writes) == (1 if decision == 'approve' else 0)


def test_agent_knowledge_and_followup():
    model = FakeToolModel(responses=[
        request_tool('search_knowledge', {'question': 'X7 黑屏排查'}),
        AIMessage(content='检查 HDMI 线材 [hub-x7:1]。'),
        AIMessage(content='请补充现象。'),
    ])
    service = AgentSessionService(model, FakeRetriever())
    first = service.chat('普通 X7 黑屏怎么办？')
    assert first['status'] == 'completed'
    assert first['tool_events'][0]['name'] == 'search_knowledge'
    assert first['sources'][0]['chunk_id'] == 'hub-x7:1'
    second = service.chat('还是不行', first['session_id'])
    assert second['session_id'] == first['session_id']
    assert second['sources'] == []  # 本轮没有检索，不误展示上一轮证据。
    assert second['answer'] == '请补充现象。'


def test_fastapi_web_agent_routes(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    from app.config import Settings

    writes = []
    monkeypatch.setattr(agent_tools, 'create_ticket_record', lambda draft, key: writes.append(key) or {'ok': True})
    service = AgentSessionService(FakeToolModel(responses=[ticket_request(), AIMessage(content='取消完成。')]), FakeRetriever())
    monkeypatch.setattr(main_module, 'MilvusRetriever', lambda chunks, settings: FakeRetriever())
    monkeypatch.setattr(main_module, 'RAGService', lambda *args: object())
    monkeypatch.setattr(AgentSessionService, 'from_settings', classmethod(lambda cls, settings, retriever: service))
    with TestClient(main_module.create_app(Settings(mode='milvus'))) as client:
        response = client.post('/api/agent/chat', json={'question': '创建测试工单'})
        assert response.status_code == 200
        paused = response.json()
        assert paused['status'] == 'approval_required'
        payload = {'session_id': paused['session_id'], 'approval_id': paused['approval']['approval_id'], 'decision': 'reject'}
        response = client.post('/api/agent/approve', json=payload)
        assert response.status_code == 200 and response.json()['status'] == 'completed'
        assert not writes
        assert client.post('/api/agent/approve', json=payload).status_code == 409

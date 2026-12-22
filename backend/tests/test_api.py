from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app


def test_health_and_corpus():
    with TestClient(create_app(Settings())) as client:
        status = client.get('/api/health').json()
        documents = client.get('/api/documents').json()

        assert status['status'] == 'ok'
        assert status['mode'] == 'demo'

        assert len(documents) > 0
        assert status['chunk_count'] > 0

        assert sum(
            doc['chunk_count'] for doc in documents
        ) == status['chunk_count']


def test_retrieval_and_citation():
    with TestClient(create_app(Settings())) as client:
        response = client.post('/api/chat', json={'question': 'X7 USB-C 扩展坞连接显示器没有画面', 'top_k': 2})
        assert response.status_code == 200
        result = response.json()
        assert result['mode'] == 'demo'
        assert result['retrieval_strategy'] == 'demo'
        assert len(result['sources']) == 2
        first = result['sources'][0]
        assert first['filename'] == 'hub-x7.md'
        assert 'DisplayPort Alt Mode' in first['text']
        assert '[S1]' in result['answer']
        assert '不是大模型生成' in result['answer']


def test_no_matching_evidence():
    with TestClient(create_app(Settings())) as client:
        result = client.post('/api/chat', json={'question': 'zzzxxyyqqqq'}).json()
        assert result['sources'] == []
        assert '未检索到' in result['answer']


def test_invalid_requests():
    with TestClient(create_app(Settings())) as client:
        assert client.post('/api/chat', json={'question': '   '}).status_code == 422
        assert client.post('/api/chat', json={'question': 'hello', 'top_k': 99}).status_code == 422
        assert client.post('/api/chat', json={'question': 'hello', 'retrieval_strategy': 'unknown'}).status_code == 422
        assert client.post('/api/chat', json={'question': 'hello', 'retrieval_strategy': 'hybrid'}).status_code == 400
        assert client.post('/api/agent/chat', json={'question': '查询产品'}).status_code == 400
        assert client.post('/api/agent/approve', json={
            'session_id': 'a' * 32, 'approval_id': 'b' * 32, 'decision': 'approve', 'draft': {'model': 'X7'},
        }).status_code == 422  # 不允许客户端在审批时替换草稿。


def test_switch_dense_and_hybrid_without_api(monkeypatch):
    """替换真实 Milvus 和聊天客户端，但通过真实 FastAPI 路由与融合逻辑。"""
    from types import SimpleNamespace
    import app.main as main_module
    import langchain_openai
    from app.knowledge import Hit

    counters = {'dense': 0, 'model': 0, 'closed': 0}

    class FakeDense:
        def __init__(self, chunks, settings):
            self.chunks = chunks
            counters['dense'] += 1

        def search(self, question, k):
            return [Hit(chunk, 0.9 - index * 0.01)
                    for index, chunk in enumerate(self.chunks[:k])]

        def close(self):
            counters['closed'] += 1

    class FakeChatModel:
        def __init__(self, **kwargs):
            counters['model'] += 1

        def invoke(self, messages):
            return SimpleNamespace(content='模拟模型答案 [S1]')

    monkeypatch.setattr(main_module, 'MilvusRetriever', FakeDense)
    monkeypatch.setattr(langchain_openai, 'ChatOpenAI', FakeChatModel)

    with TestClient(create_app(Settings(mode='milvus'))) as client:
        for strategy in ('dense', 'hybrid', 'dense'):
            response = client.post('/api/chat', json={
                'question': 'X7 扩展坞连接显示器没有画面',
                'top_k': 3,
                'retrieval_strategy': strategy,
            })
            assert response.status_code == 200
            result = response.json()
            assert result['mode'] == 'milvus'
            assert result['retrieval_strategy'] == strategy
            assert len(result['sources']) == 3
            if strategy == 'hybrid':
                # 0.7 + 0.3 = 1，因此最大加权 RRF 得分（含四舍五入）约为 1 / 61。
                assert 0 < result['sources'][0]['score'] <= 0.0164
            else:
                assert result['sources'][0]['score'] == 0.9

    assert counters == {'dense': 1, 'model': 1, 'closed': 1}


def test_built_frontend_is_served_without_hiding_api(tmp_path, monkeypatch):
    import app.main as main_module
    (tmp_path / 'index.html').write_text('<h1>SupportMind deployed</h1>', encoding='utf-8')
    monkeypatch.setattr(main_module, 'FRONTEND_DIST', tmp_path)
    with TestClient(create_app(Settings())) as client:
        page = client.get('/')
        assert page.status_code == 200 and 'SupportMind deployed' in page.text
        assert client.get('/api/health').json()['status'] == 'ok'
        assert client.get('/docs').status_code == 200

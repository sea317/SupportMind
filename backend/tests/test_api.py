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

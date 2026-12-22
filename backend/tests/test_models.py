from app.config import Settings
from app.models import build_chat_model


def test_model_factory_preserves_rag_and_tool_options(monkeypatch):
    import langchain_openai

    monkeypatch.setattr(langchain_openai, 'ChatOpenAI', lambda **kwargs: kwargs)
    cfg = Settings(llm_model='fake-model', llm_base_url='https://api.deepseek.com', llm_api_key='test-only')
    rag = build_chat_model(cfg)
    agent = build_chat_model(cfg, tool_calling=True)
    assert rag['model'] == agent['model'] == 'fake-model'
    assert 'max_tokens' not in rag and 'extra_body' not in rag
    assert agent['max_tokens'] == 1024
    assert agent['extra_body'] == {'thinking': {'type': 'disabled'}}
    other = build_chat_model(Settings(llm_base_url='https://example.com/v1'), tool_calling=True)
    assert 'extra_body' not in other

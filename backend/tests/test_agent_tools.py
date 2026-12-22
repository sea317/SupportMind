import app.agent_tools as agent_tools


def test_product_tool_schema_and_execution(monkeypatch):
    calls = []

    def fake_get_product(model):
        calls.append(model)
        return {'found': True, 'product': {'model': model}}

    monkeypatch.setattr(agent_tools, 'get_product', fake_get_product)
    tool = agent_tools.query_product
    assert tool.name == 'query_product'
    assert tool.args['model']['type'] == 'string'
    assert tool.invoke({'model': 'X7 Pro'}) == {'found': True, 'product': {'model': 'X7 Pro'}}
    assert calls == ['X7 Pro']

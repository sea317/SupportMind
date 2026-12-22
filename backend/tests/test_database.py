"""不连接真实 MySQL 的数据访问层测试；实际连库用 python -m app.database 验收。"""
from unittest.mock import MagicMock
import json

import app.database as database


def fake_connection(monkeypatch):
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(database, 'connect_db', lambda settings=None: conn)
    return conn, cursor


def test_init_seeds_without_overwriting_specifications(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    database.init_db()
    sql, rows = cursor.executemany.call_args.args
    assert 'ON DUPLICATE KEY UPDATE' in sql
    assert len(rows) == 5
    assert len({r[0] for r in rows}) == 5
    assert json.loads(next(row[3] for row in rows if row[0] == 'E3'))['battery_single_max_h'] == 8
    conn.commit.assert_called_once()
    conn.close.assert_called_once()


def test_exact_model_and_result(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    cursor.fetchone.return_value = {
        'model': 'E3 PRO', 'name': 'E3 Pro 耳机', 'category': '耳机',
        'specifications_json': '{"battery_anc_off_max_h":10}',
    }
    result = database.get_product('  e3   pro  ')
    sql, params = cursor.execute.call_args.args
    assert 'WHERE model = %s' in sql
    assert params == ('E3 PRO',)
    assert result['found'] and result['product']['specifications']['battery_anc_off_max_h'] == 10
    assert 'specifications_json' not in result['product']
    conn.close.assert_called_once()


def test_unknown_product_and_parameter_binding(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    cursor.fetchone.return_value = None
    assert database.get_product('E9')['found'] is False
    # 特殊字符与型号一起作为参数传入，不应出现在 SQL 模板中。
    assert database.get_product("E3' test")['found'] is False
    sql, params = cursor.execute.call_args.args
    assert params == ("E3' TEST",)
    assert "E3' TEST" not in sql
    assert conn.close.call_count == 2


def test_init_rolls_back_and_closes_on_error(monkeypatch):
    import pytest
    conn, cursor = fake_connection(monkeypatch)
    cursor.executemany.side_effect = RuntimeError('write failed')
    with pytest.raises(RuntimeError):
        database.init_db()
    conn.rollback.assert_called_once()
    conn.close.assert_called_once()
    conn.commit.assert_not_called()

"""工单数据层模拟测试，不连接真实 MySQL 或创建真实工单。"""
from datetime import datetime
from unittest.mock import MagicMock
import pytest

import app.tickets as tickets


def fake_connection(monkeypatch):
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(tickets, 'connect_db', lambda settings=None: conn)
    return conn, cursor


def draft():
    return tickets.TicketDraft(model='  x7 ', issue='显示器黑屏', attempted_steps='更换 HDMI 线', contact='demo@example.com')


def test_draft_validates_fields():
    assert draft().model == 'X7'
    with pytest.raises(ValueError):
        tickets.TicketDraft(model='X7', issue='  ', attempted_steps='更换线材', contact='test')


def test_unknown_product_never_inserts(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    cursor.fetchone.return_value = None
    assert not tickets.create_ticket_record(draft(), 'a' * 64)['ok']
    assert cursor.execute.call_count == 1
    conn.commit.assert_not_called()
    conn.close.assert_called_once()


def test_idempotent_duplicate_returns_existing_ticket(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    row = {'ticket_id': 'SM-OLD', 'product_model': 'X7', 'issue': '显示器黑屏',
           'attempted_steps': '更换 HDMI 线', 'contact': 'demo@example.com',
           'status': 'pending', 'created_at': datetime(2026, 12, 22, 10, 0)}
    cursor.fetchone.side_effect = [{'model': 'X7'}, row]
    result = tickets.create_ticket_record(draft(), 'a' * 64)
    assert result['ok'] and not result['created']
    assert result['ticket']['ticket_id'] == 'SM-OLD'
    assert result['ticket']['status_label'] == '待处理'
    assert 'contact' not in result['ticket']
    assert 'ON DUPLICATE KEY UPDATE' in cursor.execute.call_args_list[1].args[0]
    assert cursor.execute.call_args_list[1].args[1][1] == 'a' * 64
    conn.commit.assert_called_once()
    conn.close.assert_called_once()


def test_ticket_lookup_is_parameterized(monkeypatch):
    conn, cursor = fake_connection(monkeypatch)
    cursor.fetchone.return_value = None
    assert not tickets.get_ticket('SM-UNKNOWN')['found']
    assert cursor.execute.call_args.args[1] == ('SM-UNKNOWN',)
    conn.close.assert_called_once()

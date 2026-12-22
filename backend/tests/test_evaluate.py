import pytest
from app.evaluate import score_retrieval, summarize


def test_partial_recall_and_first_correct_rank():
    metrics = score_retrieval(['A', 'B'], ['C', 'A', 'D'])
    assert metrics == pytest.approx({'hit_at_k': 1, 'recall_at_k': 0.5, 'mrr_at_k': 0.5})


def test_no_relevant_hit_and_unanswerable():
    assert score_retrieval(['A'], ['B', 'C']) == {'hit_at_k': 0, 'recall_at_k': 0, 'mrr_at_k': 0}
    assert score_retrieval([], ['A']) is None


def test_summary_excludes_unanswerable():
    details = [
        {'dense': {'metrics': score_retrieval(['A'], ['A']), 'retrieval_ms': 10}},
        {'dense': {'metrics': score_retrieval(['B'], ['C']), 'retrieval_ms': 20}},
        {'dense': {'metrics': None, 'retrieval_ms': 30}},
    ]
    result = summarize(details, 'dense')
    assert result == {
        'answerable_count': 2, 'unanswerable_count': 1,
        'hit_at_k': 0.5, 'recall_at_k': 0.5, 'mrr_at_k': 0.5,
        'mean_retrieval_ms': 20.0,
    }

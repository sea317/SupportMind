from app.evaluate_answers import citation_check, percentile95, summary


def test_citation_check():
    result = citation_check('答案 [S1]，另见 [S5] 和 [S1]。', [{'citation': 'S1'}])
    assert result['cited'] == ['S1', 'S5']
    assert result['invalid'] == ['S5']
    assert not result['all_citations_exist']
    assert not citation_check('无法确认。', [])['has_citations']


def test_small_sample_p95():
    assert percentile95([50, 10, 30, 20, 40, 60]) == 60
    assert percentile95([]) is None


def test_summary_only_counts_measured_values():
    details = [
        {'status': 'ok', 'relevant_chunk_ids': ['a'], 'latency_ms': 500, 'retrieval_ms': 100,
         'generation_ms': 400, 'token_usage': {'total_tokens': 100},
         'citation_check': {'has_citations': True, 'invalid': []}},
        {'status': 'ok', 'relevant_chunk_ids': [], 'latency_ms': 300, 'retrieval_ms': 100,
         'generation_ms': 200, 'token_usage': None,
         'citation_check': {'has_citations': False, 'invalid': []}},
        {'status': 'error'},
    ]
    result = summary(details)
    assert result['completed'] == 2 and result['errors'] == 1
    assert result['p50_latency_ms'] == 400 and result['p95_latency_ms'] == 500
    assert result['total_token_coverage'] == 1 and result['reported_total_tokens'] == 100
    assert result['answer_correctness'] is None and result['faithfulness'] is None

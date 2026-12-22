"""生成阶段评估：真实 RAG 答案、引用结构、延迟、Token 与人工核对表。"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import mean, median

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"


def citation_check(answer: str, sources: list[dict]) -> dict:
    """仅检查引用编号是否存在于本次检索结果；不能证明引用支持具体事实。"""
    cited = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
    valid = {source["citation"] for source in sources}
    invalid = [citation for citation in cited if citation not in valid]
    return {"cited": cited, "invalid": invalid, "has_citations": bool(cited), "all_citations_exist": not invalid}


def percentile95(values: list[int]) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    # nearest-rank P95；样本很少时通常等于最大值。
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def summary(details: list[dict]) -> dict:
    completed = [item for item in details if item.get("status") == "ok"]
    latencies = [item["latency_ms"] for item in completed]
    answerable = [item for item in completed if item["relevant_chunk_ids"]]
    tokens = [item["token_usage"]["total_tokens"] for item in completed
              if item.get("token_usage") is not None and "total_tokens" in item["token_usage"]]
    return {
        "questions": len(details), "completed": len(completed), "errors": len(details) - len(completed),
        "answerable_completed": len(answerable),
        "answerable_with_citation": sum(item["citation_check"]["has_citations"] for item in answerable),
        "answers_with_invalid_citations": sum(bool(item["citation_check"]["invalid"]) for item in completed),
        "p50_latency_ms": median(latencies) if latencies else None,
        "p95_latency_ms": percentile95(latencies),
        "average_retrieval_ms": round(mean(item["retrieval_ms"] for item in completed), 2) if completed else None,
        "average_generation_ms": round(mean(item["generation_ms"] for item in completed), 2) if completed else None,
        "total_token_coverage": len(tokens), "reported_total_tokens": sum(tokens) if tokens else None,
        "answer_correctness": None, "faithfulness": None, "refusal_accuracy": None,
        "review_note": "引用编号存在性不等于引用忠实度。答案正确性、证据支持性及无答案拒答必须人工核对；未完成的指标保持 null。",
    }


def review_csv(path: Path, details: list[dict]) -> None:
    """生成可在 Excel 中打开的人工标注表；不预填评价结论。"""
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['id', 'question', 'expected_answer', 'answer', 'sources', 'answerable',
                  'correct_0_1', 'grounded_0_1', 'refused_correctly_0_1', 'notes']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in details:
            if item['status'] != 'ok':
                continue
            row = {
                'id': item['id'], 'question': item['question'], 'expected_answer': item['expected_answer'],
                'answer': item['answer'], 'sources': '\n\n'.join(f"[{s['citation']}] {s['chunk_id']}\n{s['text']}" for s in item['sources']),
                'answerable': 'yes' if item['relevant_chunk_ids'] else 'no',
                'correct_0_1': '', 'grounded_0_1': '', 'refused_correctly_0_1': '', 'notes': '',
            }
            # 模型输出是不可完全信任的文本；防止表格软件把开头特殊字符解释成公式。
            writer.writerow({key: "'" + value if value.lstrip().startswith(('=', '+', '-', '@')) else value
                             for key, value in row.items()})


def main():
    from .bm25 import BM25Retriever
    from .config import DATA_DIR, Settings
    from .hybrid import HybridRetriever
    from .knowledge import MilvusRetriever, load_chunks
    from .rag import RAGService

    parser = argparse.ArgumentParser(description='Evaluate RAG generation; uses real Embedding and chat API calls')
    parser.add_argument('--split', choices=['dev', 'holdout', 'all'], default='holdout')
    parser.add_argument('--strategy', choices=['dense', 'hybrid'], default='hybrid')
    parser.add_argument('--top-k', type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    settings = Settings.from_env()
    if settings.mode != 'milvus':
        raise SystemExit('生成评估需要 RAG_MODE=milvus 及有效模型配置。')
    questions = json.loads((EVAL_DIR / 'questions.json').read_text(encoding='utf-8-sig'))
    questions = [item for item in questions if args.split == 'all' or item['split'] == args.split]
    chunks = load_chunks(DATA_DIR)
    dense = MilvusRetriever(chunks, settings)
    hybrid = None
    details = []
    try:
        hybrid = HybridRetriever(dense, BM25Retriever(chunks))
        rag = RAGService(dense, settings, hybrid)
        print(f'生成评估：{len(questions)} 题，{args.strategy}，Top-{args.top_k}（会真实调用聊天模型）')
        for item in questions:
            try:
                result = rag.answer(item['question'], args.top_k, args.strategy)
                row = {**item, 'status': 'ok', **result,
                       'citation_check': citation_check(result['answer'], result['sources'])}
                details.append(row)
                print(f"{item['id']} | {result['latency_ms']} ms | {item['question']}\n  {result['answer']}\n")
            except Exception as exc:
                # 不将模型 API 错误的原始响应写到报告中。
                details.append({**item, 'status': 'error', 'error_type': type(exc).__name__})
                print(item['id'], 'ERROR', type(exc).__name__)
    finally:
        if hybrid is not None: hybrid.close()
        else: dense.close()
    report = {'config': {'split': args.split, 'strategy': args.strategy, 'top_k': args.top_k,
                         'embedding_model': settings.embedding_model, 'llm_model': settings.llm_model,
                         'chunk_count': len(chunks), 'cost_note': 'Token 仅来自聊天模型返回，不包括 Embedding 请求。'},
              'summary': summary(details), 'details': details}
    output_dir = EVAL_DIR / 'results'
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    stem = f'answers_{args.split}_{args.strategy}_top{args.top_k}_{stamp}'
    json_path = output_dir / (stem + '.json')
    csv_path = output_dir / (stem + '_review.csv')
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    review_csv(csv_path, details)
    print('\n=== 生成评估（自动记录，不含人工准确率） ===')
    print(json.dumps(report['summary'], indent=2, ensure_ascii=False))
    print('答案明细：', json_path)
    print('人工核对表：', csv_path)


if __name__ == '__main__':
    main()

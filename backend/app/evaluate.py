"""离线检索评估入口：仅调用 Embedding + Milvus，不调用聊天模型。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean
from time import perf_counter


EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"


def score_retrieval(relevant_chunk_ids: list[str], ranked_chunk_ids: list[str]) -> dict[str, float] | None:
    """对已截取到 Top-K 的结果计算 Hit@K、Recall@K 与 MRR@K 单题贡献。"""
    relevant = set(relevant_chunk_ids)
    if not relevant:
        # 无答案问题另作回答拒答评估；不能用 0 个相关文档作 Recall 分母。
        return None

    found = relevant.intersection(ranked_chunk_ids)
    first_rank = None
    for rank, chunk_id in enumerate(ranked_chunk_ids, start=1):
        if chunk_id in relevant:
            first_rank = rank
            break

    return {
        "hit_at_k": float(bool(found)),
        "recall_at_k": len(found) / len(relevant),
        "mrr_at_k": 1 / first_rank if first_rank is not None else 0.0,
    }


def summarize(details: list[dict], strategy: str) -> dict:
    """求所有有标准相关片段问题的平均指标，无答案问题单独计数。"""
    scores = [row[strategy]["metrics"] for row in details if row[strategy]["metrics"] is not None]
    latencies = [row[strategy]["retrieval_ms"] for row in details]
    return {
        "answerable_count": len(scores),
        "unanswerable_count": len(details) - len(scores),
        "hit_at_k": round(mean(s["hit_at_k"] for s in scores), 4) if scores else None,
        "recall_at_k": round(mean(s["recall_at_k"] for s in scores), 4) if scores else None,
        "mrr_at_k": round(mean(s["mrr_at_k"] for s in scores), 4) if scores else None,
        "mean_retrieval_ms": round(mean(latencies), 2) if latencies else None,
    }


def record(hits, expected: list[str], elapsed_ms: float) -> dict:
    # 只保存排名与得分；评分依赖标准 chunk_id，而不是由大模型主观判断。
    ranked_ids = [hit.chunk.chunk_id for hit in hits]
    return {
        "results": [{"chunk_id": hit.chunk.chunk_id, "score": round(hit.score, 6)} for hit in hits],
        "metrics": score_retrieval(expected, ranked_ids),
        "retrieval_ms": round(elapsed_ms, 2),
    }


def main() -> None:
    from .bm25 import BM25Retriever
    from .config import DATA_DIR, Settings
    from .hybrid import DEFAULT_DENSE_WEIGHT, rrf_fuse
    from .knowledge import MilvusRetriever, load_chunks

    parser = argparse.ArgumentParser(description="Compare Dense, equal RRF and weighted RRF on labeled questions")
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--dense-weight", type=float, default=DEFAULT_DENSE_WEIGHT,
                        help="加权 RRF 的 Dense 权重；BM25 权重为 1 减去该值")
    args = parser.parse_args()
    if not 0 <= args.dense_weight <= 1:
        parser.error("--dense-weight must be between 0 and 1")

    settings = Settings.from_env()
    if settings.mode != "milvus":
        raise SystemExit("请先在 .env 中设置 RAG_MODE=milvus，再运行真实检索评估。")

    chunks = load_chunks(DATA_DIR)
    dataset = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8-sig"))
    questions = [item for item in dataset if args.split == "all" or item["split"] == args.split]
    if not questions:
        raise ValueError("No evaluation questions found")

    # 正式检索前校验标注 ID，避免把知识库改动误当成算法错误。
    valid_ids = {chunk.chunk_id for chunk in chunks}
    for item in questions:
        missing_ids = set(item["relevant_chunk_ids"]) - valid_ids
        if missing_ids:
            raise ValueError(f"{item['id']}: unknown relevant chunk IDs: {sorted(missing_ids)}")

    k = args.top_k
    candidate_k = max(10, k)
    rrf_constant = 60
    weights = [args.dense_weight, 1.0 - args.dense_weight]
    strategies = ("dense", "hybrid_equal", "hybrid_weighted")
    lexical = BM25Retriever(chunks)
    dense = MilvusRetriever(chunks, settings)
    details = []

    print(f"语料 {len(chunks)} 片段 | {args.split} {len(questions)} 题 | Top-{k} | 候选 Top-{candidate_k}")
    print(f"加权 RRF：Dense={weights[0]:.2f}, BM25={weights[1]:.2f}")
    try:
        for item in questions:
            question = item["question"]
            expected = item["relevant_chunk_ids"]

            # 每道题只调用一次问题 Embedding，三种策略共享相同 Dense 候选。
            start = perf_counter()
            dense_candidates = dense.search(question, candidate_k)
            dense_ms = (perf_counter() - start) * 1000
            dense_hits = dense_candidates[:k]

            start = perf_counter()
            lexical_hits = lexical.search(question, candidate_k)
            lexical_ms = (perf_counter() - start) * 1000

            # 同一组 Dense / BM25 候选分别执行两种 RRF，保证公平对比。
            ranked_lists = [dense_candidates, lexical_hits]
            start = perf_counter()
            equal_hits = rrf_fuse(ranked_lists, k, rrf_constant)
            equal_ms = (perf_counter() - start) * 1000

            start = perf_counter()
            weighted_hits = rrf_fuse(ranked_lists, k, rrf_constant, weights=weights)
            weighted_ms = (perf_counter() - start) * 1000

            row = {
                **item,
                # 保存两路原始排名，方便定位 RRF 失败或并列原因。
                "dense_candidates": [h.chunk.chunk_id for h in dense_candidates],
                "bm25_candidates": [h.chunk.chunk_id for h in lexical_hits],
                "dense": record(dense_hits, expected, dense_ms),
                "hybrid_equal": record(equal_hits, expected, dense_ms + lexical_ms + equal_ms),
                "hybrid_weighted": record(weighted_hits, expected, dense_ms + lexical_ms + weighted_ms),
            }
            details.append(row)

            # 控制台逐题显示三种检索策略的首位文档及单题 Recall。
            print(f"{item['id']} | {question}")
            for strategy in strategies:
                entry = row[strategy]
                first = entry["results"][0]["chunk_id"] if entry["results"] else "无"
                score = entry["metrics"]
                recall = f"{score['recall_at_k']:.3f}" if score is not None else "不计入"
                print(f"  {strategy:16s} 第一名={first:20s} Recall@{k}={recall}")
    finally:
        dense.close()
        lexical.close()

    summary = {strategy: summarize(details, strategy) for strategy in strategies}
    report = {
        "config": {
            "split": args.split,
            "top_k": k,
            "candidate_k": candidate_k,
            "rrf_constant": rrf_constant,
            "equal_weights": {"dense": 1.0, "bm25": 1.0},
            "weighted_weights": {"dense": weights[0], "bm25": round(weights[1], 10)},
            "chunk_count": len(chunks),
            "embedding_model": settings.embedding_model,
            "collection": dense.collection,
            "method_note": "Dense 取共享 Dense 候选前 K；两个 Hybrid 对同一组 Dense/BM25 候选分别做等权和加权 RRF。耗时使用共享候选查询时间，各 Hybrid 加上 BM25 与各自 RRF 耗时，不含 LLM；无答案问题不计入检索指标。等权使用 1/1 以复现旧版分数，加权使用归一化权重，两种 RRF 的分数绝对值不可直接比较。",
        },
        "summary": summary,
        "details": details,
    }
    output_dir = EVAL_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"retrieval_{args.split}_top{k}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 检索评估结果 ===")
    print(f"{'方案':<16} {'Hit@K':>9} {'Recall@K':>10} {'MRR@K':>9} {'平均检索ms':>10}")
    for strategy, stats in summary.items():
        print(f"{strategy:<16} {str(stats['hit_at_k']):>9} {str(stats['recall_at_k']):>10} "
              f"{str(stats['mrr_at_k']):>9} {str(stats['mean_retrieval_ms']):>10}")
    print(f"明细已保存：{path}")


if __name__ == "__main__":
    main()

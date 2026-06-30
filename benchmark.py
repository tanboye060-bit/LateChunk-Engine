"""
性能压测脚本
==============
对法律咨询系统进行全面性能基准测试。

测试维度:
    1. 检索性能: 纯检索延迟和吞吐量（不含 LLM）
    2. 混合检索对比: BM25 vs 向量 vs 混合
    3. API 压测: FastAPI 接口并发性能
    4. 索引性能: 增量索引构建速度

用法:
    python benchmark.py                    # 全量测试
    python benchmark.py --api-only         # 仅 API 压测
    python benchmark.py --retrieval-only   # 仅检索性能
    python benchmark.py --concurrency 20   # 设置并发数
"""

import argparse
import os
import sys
import time
import statistics
import logging
from typing import Optional

# HuggingFace 镜像
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 测试查询集
# ─────────────────────────────────────────────

TEST_QUERIES = [
    "合同违约怎么赔偿",
    "民法典第577条",
    "劳动者被辞退的经济补偿",
    "什么是不可抗力",
    "房东不退押金",
    "劳动合同解除条件",
    "连带责任的法律规定",
    "善意取得的构成要件",
    "拖欠工资三个月怎么办",
    "合同解除的法定情形",
    "违约金的计算方式",
    "诉讼时效期间是多久",
    "用人单位违法解除劳动合同",
    "经济补偿金怎么算",
    "租赁合同纠纷",
    "损害赔偿的范围",
    "合同无效的情形",
    "劳动仲裁的程序",
    "保证责任的承担",
    "不当得利的返还",
]


# ─────────────────────────────────────────────
# 检索性能测试
# ─────────────────────────────────────────────

def benchmark_retrieval():
    """测试检索性能（不含 LLM）"""
    print("\n" + "=" * 60)
    print("  📊 检索性能基准测试")
    print("=" * 60)

    # 初始化引擎
    print("\n  正在初始化引擎...")
    from latechunk_engine.late_chunking_engine import LateChunkingEngine
    from latechunk_engine.retriever import VectorStoreRetriever
    from latechunk_engine.hybrid_retriever import BM25Retriever, HybridRetriever
    from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase

    engine = LateChunkingEngine(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        max_seq_length=512,
        similarity_threshold=0.50,
        parent_merge_count=3,
    )

    documents = LegalKnowledgeBase().load_all()
    child_chunks, parent_chunks = engine.process_documents(documents)

    # 向量检索
    vector_retriever = VectorStoreRetriever(
        collection_name="benchmark_index",
        embedding_model=engine.model,
    )
    vector_retriever.build_index(child_chunks, parent_chunks)

    # BM25 检索
    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(child_chunks)

    # 混合检索
    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        alpha=0.6,
    )

    print(f"  索引: {len(child_chunks)} child, {len(parent_chunks)} parent\n")

    # ── 测试 1: 向量检索 ──
    print("  ── 向量检索 (Vector Only) ──")
    vector_latencies = []
    for q in TEST_QUERIES:
        start = time.time()
        results = vector_retriever.retrieve(q, top_k=5, return_parent=True)
        elapsed = (time.time() - start) * 1000
        vector_latencies.append(elapsed)
    _print_stats(vector_latencies, "向量检索")

    # ── 测试 2: BM25 检索 ──
    print("\n  ── BM25 检索 (BM25 Only) ──")
    bm25_latencies = []
    for q in TEST_QUERIES:
        start = time.time()
        results = bm25_retriever.retrieve(q, top_k=5)
        elapsed = (time.time() - start) * 1000
        bm25_latencies.append(elapsed)
    _print_stats(bm25_latencies, "BM25检索")

    # ── 测试 3: 混合检索 ──
    print("\n  ── 混合检索 (Hybrid BM25 + Vector) ──")
    hybrid_latencies = []
    for q in TEST_QUERIES:
        start = time.time()
        results = hybrid_retriever.retrieve(q, top_k=5, return_parent=True)
        elapsed = (time.time() - start) * 1000
        hybrid_latencies.append(elapsed)
    _print_stats(hybrid_latencies, "混合检索")

    # ── 对比报告 ──
    print("\n  ── 检索方式对比 ──")
    print(f"  {'方法':<16} {'P50 (ms)':>10} {'P95 (ms)':>10} {'P99 (ms)':>10} {'平均 (ms)':>10}")
    print(f"  {'─' * 56}")
    for name, lats in [("向量检索", vector_latencies), ("BM25检索", bm25_latencies), ("混合检索", hybrid_latencies)]:
        print(
            f"  {name:<14} "
            f"{_percentile(lats, 50):>9.2f} "
            f"{_percentile(lats, 95):>9.2f} "
            f"{_percentile(lats, 99):>9.2f} "
            f"{statistics.mean(lats):>9.2f}"
        )

    return {
        "vector": vector_latencies,
        "bm25": bm25_latencies,
        "hybrid": hybrid_latencies,
    }


# ─────────────────────────────────────────────
# API 并发压测
# ─────────────────────────────────────────────

def benchmark_api(base_url: str = "http://localhost:8000", concurrency: int = 10):
    """API 并发压测"""
    import urllib.request
    import json
    import concurrent.futures

    print("\n" + "=" * 60)
    print(f"  📊 API 并发压测 (并发数: {concurrency})")
    print("=" * 60)

    # 健康检查
    try:
        req = urllib.request.Request(f"{base_url}/api/health")
        resp = urllib.request.urlopen(req, timeout=5)
        health = json.loads(resp.read())
        print(f"  服务状态: {health['status']}")
        if not health.get("kb_loaded"):
            print("  ⚠️ 知识库未加载，请先启动 api_server.py")
            return
    except Exception as e:
        print(f"  ✗ 无法连接 API 服务: {e}")
        print("  请先启动: uvicorn api_server:app --host 0.0.0.0 --port 8000")
        return

    # 并发请求
    results = {"success": 0, "error": 0, "latencies": []}

    def single_request(query: str) -> float:
        """发送单个请求并计时"""
        start = time.time()
        try:
            data = json.dumps({"question": query}).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            resp = urllib.request.urlopen(req, timeout=60)
            elapsed = (time.time() - start) * 1000
            results["success"] += 1
            results["latencies"].append(elapsed)
            return elapsed
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            results["error"] += 1
            results["latencies"].append(elapsed)
            return elapsed

    # 构建请求队列
    requests_list = TEST_QUERIES * max(1, concurrency // len(TEST_QUERIES) + 1)
    requests_list = requests_list[:concurrency * 2]  # 总请求数 = 并发数 × 2

    print(f"  总请求数: {len(requests_list)}")
    print(f"  正在压测...\n")

    total_start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(single_request, q) for q in requests_list]
        concurrent.futures.wait(futures)

    total_time = time.time() - total_start
    lats = results["latencies"]

    # 统计
    print(f"  ── API 压测结果 ──")
    _print_stats(lats, "API 请求")
    print(f"\n  吞吐量: {results['success'] / total_time:.1f} QPS")
    print(f"  成功率: {results['success'] / len(requests_list) * 100:.1f}%")
    print(f"  总耗时: {total_time:.1f}s")


# ─────────────────────────────────────────────
# 增量索引性能测试
# ─────────────────────────────────────────────

def benchmark_incremental_index():
    """增量索引性能测试"""
    print("\n" + "=" * 60)
    print("  📊 增量索引性能测试")
    print("=" * 60)

    from latechunk_engine.late_chunking_engine import LateChunkingEngine
    from latechunk_engine.retriever import VectorStoreRetriever
    from latechunk_engine.hybrid_retriever import BM25Retriever
    from latechunk_engine.incremental_indexer import IncrementalIndexer
    from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase

    engine = LateChunkingEngine(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        max_seq_length=512,
    )

    vector_retriever = VectorStoreRetriever(
        collection_name="benchmark_incr_index",
        embedding_model=engine.model,
    )

    bm25_retriever = BM25Retriever()

    indexer = IncrementalIndexer(
        engine=engine,
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        state_file=".benchmark_index_state.json",
    )
    indexer.reset()

    documents = LegalKnowledgeBase().load_all()

    # 首次全量索引
    print("\n  ── 首次全量索引 ──")
    start = time.time()
    result1 = indexer.index_documents(documents)
    time1 = time.time() - start
    print(f"  耗时: {time1:.2f}s | 新增文档: {result1['new_docs']} | Chunks: {result1['total_new_chunks']}")

    # 增量更新（无变化）
    print("\n  ── 增量更新 (无变化) ──")
    start = time.time()
    result2 = indexer.index_documents(documents)
    time2 = time.time() - start
    print(f"  耗时: {time2:.2f}s | 跳过: {result2['skipped_docs']}")

    # 模拟新增文档
    print("\n  ── 模拟新增文档 ──")
    from latechunk_engine.models import Document
    new_doc = Document(
        id="legal_new_test",
        title="新增测试文档",
        content="这是一份新增的法律测试文档，用于验证增量索引功能。" * 20,
        metadata={"doc_type": "regulation"},
    )
    start = time.time()
    result3 = indexer.index_documents(documents + [new_doc])
    time3 = time.time() - start
    print(f"  耗时: {time3:.2f}s | 新增: {result3['new_docs']} | 跳过: {result3['skipped_docs']}")

    # 清理
    indexer.reset()

    print(f"\n  ── 索引性能汇总 ──")
    print(f"  {'场景':<20} {'耗时 (s)':>10} {'新增':>6} {'跳过':>6}")
    print(f"  {'─' * 42}")
    print(f"  {'首次全量索引':<18} {time1:>9.2f} {result1['new_docs']:>6} {0:>6}")
    print(f"  {'增量(无变化)':<16} {time2:>9.2f} {result2['new_docs']:>6} {result2['skipped_docs']:>6}")
    print(f"  {'增量(新增1文档)':<14} {time3:>9.2f} {result3['new_docs']:>6} {result3['skipped_docs']:>6}")


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def _print_stats(latencies: list[float], name: str):
    """打印延迟统计"""
    if not latencies:
        print(f"  {name}: 无数据")
        return
    print(f"  {name}:")
    print(f"    最小: {min(latencies):.2f}ms | 最大: {max(latencies):.2f}ms")
    print(f"    平均: {statistics.mean(latencies):.2f}ms | 中位数: {statistics.median(latencies):.2f}ms")
    print(f"    P95:  {_percentile(latencies, 95):.2f}ms | P99: {_percentile(latencies, 99):.2f}ms")
    print(f"    QPS:  {1000 / statistics.mean(latencies):.1f}")


def _percentile(data: list[float], p: int) -> float:
    """计算百分位数"""
    if not data:
        return 0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[-1]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="法律咨询系统性能压测")
    parser.add_argument("--api-only", action="store_true", help="仅 API 压测")
    parser.add_argument("--retrieval-only", action="store_true", help="仅检索性能")
    parser.add_argument("--incremental-only", action="store_true", help="仅增量索引")
    parser.add_argument("--concurrency", type=int, default=10, help="API 并发数")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000", help="API 地址")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║        法律咨询系统 性能基准测试 (Benchmark)            ║")
    print("╚══════════════════════════════════════════════════════════╝")

    total_start = time.time()

    if args.retrieval_only:
        benchmark_retrieval()
    elif args.api_only:
        benchmark_api(args.api_url, args.concurrency)
    elif args.incremental_only:
        benchmark_incremental_index()
    else:
        # 全量测试
        benchmark_retrieval()
        benchmark_incremental_index()
        benchmark_api(args.api_url, args.concurrency)

    total_time = time.time() - total_start
    print(f"\n✅ 压测完成 | 总耗时: {total_time:.1f}s")


if __name__ == "__main__":
    main()

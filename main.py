"""
LateChunk Engine 主入口
========================
企业级长文档语义解析与 Late Chunking 知识库引擎

完整执行流程:
    Phase 1 → 加载语料文档
    Phase 2 → Late Chunking 全局编码 + 语义切分 + 均值池化
    Phase 3 → 构建父子文档向量索引（ChromaDB）
    Phase 4 → 传统分块基线索引（对照组）
    Phase 5 → 生成 500 条评估 QA 对
    Phase 6 → 量化评估与对比报告
    Phase 7 → 交互式检索演示

用法:
    python main.py              # 精简输出
    python main.py --verbose    # 详细日志
"""

import argparse
import logging
import os
import sys
import time

# ─────────────────────────────────────────────
# HuggingFace 镜像源配置（中国大陆网络优化）
# ─────────────────────────────────────────────
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ─────────────────────────────────────────────
# 日志配置
# ─────────────────────────────────────────────
_verbose = "--verbose" in sys.argv or "-v" in sys.argv

logging.basicConfig(
    level=logging.INFO if _verbose else logging.WARNING,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _phase(num: int, title: str) -> None:
    """输出极简 Phase 横幅"""
    print(f"[Phase {num}] {title}")


def main():
    """
    LateChunk Engine 完整执行流水线
    """
    # 解析参数（仅用于帮助信息）
    parser = argparse.ArgumentParser(description="LateChunk Engine")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示详细日志")
    parser.parse_known_args()

    total_start = time.time()

    # ═══════════════════════════════════════════
    # Phase 1: 加载文档语料
    # ═══════════════════════════════════════════
    _phase(1, "加载文档语料")

    from latechunk_engine.document_loader import DocumentLoader

    documents = DocumentLoader.generate_sample_documents()
    total_chars = sum(len(doc.content) for doc in documents)
    print(f"  已加载 {len(documents)} 篇文档, 共 {total_chars:,} 字符")
    for doc in documents:
        logger.info(f"  [{doc.id}] {doc.title} ({len(doc.content)} 字)")

    # ═══════════════════════════════════════════
    # Phase 2: Late Chunking 处理
    # ═══════════════════════════════════════════
    _phase(2, "Late Chunking 全局编码 → 语义切分 → 均值池化")

    from latechunk_engine.late_chunking_engine import LateChunkingEngine

    engine = LateChunkingEngine(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        max_seq_length=512,
        similarity_threshold=0.50,
        parent_merge_count=3,
    )

    lc_start = time.time()
    child_chunks, parent_chunks = engine.process_documents(documents)
    lc_time = time.time() - lc_start

    print(f"  完成 ({lc_time:.1f}s) — Child: {len(child_chunks)}, Parent: {len(parent_chunks)}")

    for i, chunk in enumerate(child_chunks[:3]):
        logger.info(f"  Child[{i+1}] {chunk.id} | {chunk.char_length()}字 | 父块={chunk.parent_chunk_id}")
        logger.info(f"    内容: {chunk.content[:80].replace(chr(10), ' ')}...")

    # 构建层级树
    hierarchy = LateChunkingEngine.build_hierarchy(child_chunks, parent_chunks)
    logger.info(f"  层级树节点数: {len(hierarchy)}")

    # ═══════════════════════════════════════════
    # Phase 3: 构建 Late Chunking 向量索引
    # ═══════════════════════════════════════════
    _phase(3, "构建父子文档向量索引 (ChromaDB)")

    from latechunk_engine.retriever import VectorStoreRetriever

    lc_retriever = VectorStoreRetriever(
        collection_name="latechunk_index",
        embedding_model=engine.model,
    )
    lc_retriever.build_index(child_chunks, parent_chunks)
    stats = lc_retriever.get_stats()
    print(f"  索引完成 — 向量: {stats['chromadb_count']}, 子块: {stats['total_child_chunks']}, 父块: {stats['total_parent_chunks']}")

    # ═══════════════════════════════════════════
    # Phase 4: 传统分块基线索引
    # ═══════════════════════════════════════════
    _phase(4, "传统分块基线 (Fixed-Size + Overlap)")

    from latechunk_engine.baseline import NaiveChunker, NaiveRetriever

    naive_chunker = NaiveChunker(chunk_size=200, overlap=50)
    naive_chunks = naive_chunker.chunk_documents(documents)
    logger.info(f"  传统分块产生 {len(naive_chunks)} 个 chunks")

    naive_retriever = NaiveRetriever(
        collection_name="naive_index",
        embedding_model=engine.model,
    )
    naive_retriever.build_index(naive_chunks)
    print(f"  基线索引完成 — {len(naive_chunks)} chunks")

    # ═══════════════════════════════════════════
    # Phase 5: 生成 500 条评估 QA 对
    # ═══════════════════════════════════════════
    _phase(5, "生成 500 条评估 QA 对")

    from latechunk_engine.evaluation import TestSetGenerator, Evaluator

    doc_contents = {doc.id: doc.content for doc in documents}
    generator = TestSetGenerator(seed=42)
    qa_pairs = generator.generate_qa_pairs(
        child_chunks=child_chunks,
        documents_content=doc_contents,
        target_count=500,
    )
    print(f"  生成 {len(qa_pairs)} 个 QA 对")
    for i, qa in enumerate(qa_pairs[:3]):
        logger.info(f"  QA[{i+1}] Q: {qa.query}")
        logger.info(f"    Chunk: {qa.ground_truth_chunk_id}, Parent: {qa.ground_truth_parent_id}")

    # ═══════════════════════════════════════════
    # Phase 6: 量化评估与对比
    # ═══════════════════════════════════════════
    _phase(6, "量化评估: Late Chunking vs 传统分块")

    evaluator = Evaluator()

    logger.info("  正在评估 Late Chunking...")
    late_metrics = evaluator.evaluate_retrieval(
        qa_pairs=qa_pairs,
        retrieve_fn=lambda q, top_k=5: lc_retriever.retrieve(q, top_k=top_k),
        method_name="Late Chunking",
        top_k=5,
    )
    print(late_metrics.summary())

    logger.info("  正在评估传统分块...")
    naive_metrics = evaluator.evaluate_retrieval(
        qa_pairs=qa_pairs,
        retrieve_fn=lambda q, top_k=5: naive_retriever.retrieve(q, top_k=top_k),
        method_name="传统分块 (Fixed-Size)",
        top_k=5,
    )
    print(naive_metrics.summary())

    report = Evaluator.compare_results(late_metrics, naive_metrics)
    print(report)

    # ═══════════════════════════════════════════
    # Phase 7: 交互式检索演示
    # ═══════════════════════════════════════════
    _phase(7, "检索演示 (Small-to-Big)")

    demo_queries = [
        "Transformer架构的核心思想是什么",
        "什么是RAG检索增强生成",
        "向量数据库有哪些索引算法",
        "如何解决分布式系统的一致性问题",
        "BERT模型的预训练任务有哪些",
    ]

    for q in demo_queries:
        results = lc_retriever.retrieve(q, top_k=3, return_parent=True)
        top_score = results[0].score if results else 0
        print(f"  \"{q}\" → Top-1 score={top_score:.4f}")
        for rank, r in enumerate(results, 1):
            logger.info(f"    #{rank} [{r.score:.4f}] {r.chunk.content[:60].replace(chr(10), ' ')}...")
            if r.parent_chunk:
                logger.info(f"      Parent: {r.parent_chunk.content[:80].replace(chr(10), ' ')}...")

    # ═══════════════════════════════════════════
    # 总结
    # ═══════════════════════════════════════════
    total_time = time.time() - total_start
    print(f"\n✅ LateChunk Engine 全流程完成 | 总耗时: {total_time:.1f}s")


if __name__ == "__main__":
    main()

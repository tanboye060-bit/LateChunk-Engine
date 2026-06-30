"""
法律咨询 Agent 主入口
======================
完整的法律咨询 Agent 启动入口，包含数据导入和交互式对话。

执行流程:
    Phase 1 → 加载法律文书 PDF
    Phase 2 → Late Chunking 全局编码 + 语义切分
    Phase 3 → 构建向量索引（ChromaDB + BM25）
    Phase 4 → 初始化法律 Agent
    Phase 5 → 交互式法律咨询对话

用法:
    python agent_main.py --pdf-dir ./legal_data          # 从目录加载PDF
    python agent_main.py --pdf-file judgment.pdf          # 加载单个PDF
    python agent_main.py --demo                           # 使用内置演示数据
    python agent_main.py --pdf-dir ./legal_data --verbose # 详细日志
"""

import argparse
import logging
import os
import sys
import time

# HuggingFace 镜像源配置
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 自动加载 .env 文件（如果存在）
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 日志配置
_verbose = "--verbose" in sys.argv or "-v" in sys.argv
logging.basicConfig(
    level=logging.INFO if _verbose else logging.WARNING,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _phase(num: int, title: str) -> None:
    print(f"\n[Phase {num}] {title}")


def main():
    parser = argparse.ArgumentParser(description="法律咨询 Agent")
    parser.add_argument("--pdf-dir", type=str, help="法律文书目录 (PDF/DOCX/TXT/MD)")
    parser.add_argument("--pdf-file", type=str, help="单个法律文件路径")
    parser.add_argument("--law-dir", type=str, help="完整法律全文目录（生产级，推荐）")
    parser.add_argument("--demo", action="store_true", help="使用内置摘要版法律知识库（31部精选条款，快速演示）")
    parser.add_argument("--merge", action="store_true", help="合并内置摘要 + 外部全文（配合 --law-dir）")
    parser.add_argument("--persist-dir", type=str, default="./chroma_db", help="ChromaDB 向量数据库持久化目录")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示详细日志")
    parser.add_argument("--llm-provider", type=str, default=None, help="LLM服务商（默认从.env读取）")
    parser.add_argument("--llm-model", type=str, default=None, help="LLM模型名称（默认从.env读取）")
    args = parser.parse_args()

    total_start = time.time()

    # ═══════════════════════════════════════════
    # Phase 1: 加载法律文书
    # ═══════════════════════════════════════════
    _phase(1, "加载法律文书")

    from latechunk_engine.models import Document

    documents: list[Document] = []

    if args.law_dir:
        # 完整法律全文目录（生产级）
        from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
        kb = LegalKnowledgeBase()
        if args.merge:
            documents = kb.load_with_external(args.law_dir)
            print(f"  ✅ 合并加载: 内置摘要 + 外部全文 = {len(documents)} 份")
        else:
            documents = kb.load_from_directory(args.law_dir)
            print(f"  ✅ 加载完整法律全文: {len(documents)} 份")

        # 显示统计
        topics = kb.list_topics()
        fulltext = [t for t in topics if t.get("source") == "external_fulltext"]
        summary = [t for t in topics if t.get("source") == "builtin_summary"]
        for t in topics:
            src = "📖全文" if t.get("source") == "external_fulltext" else "📖摘要"
            print(f"    {src} [{t['id']}] {t['title']} ({t['char_count']:,}字)")

    elif args.pdf_dir:
        from latechunk_engine.pdf_loader import LegalPDFLoader
        loader = LegalPDFLoader()
        documents = loader.load_directory(args.pdf_dir)
        print(f"  从目录加载 {len(documents)} 份法律文书")

    elif args.pdf_file:
        from latechunk_engine.pdf_loader import LegalPDFLoader
        loader = LegalPDFLoader()
        doc = loader.load_single(args.pdf_file)
        documents = [doc]
        print(f"  加载单份文书: {doc.title}")

    elif args.demo:
        # 使用内置摘要版法律知识库
        from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
        kb = LegalKnowledgeBase()
        documents = kb.load_all()
        topics = kb.list_topics()
        print(f"  ⚠️  内置摘要版: {len(documents)} 部法规精选条款（快速演示）")
        print(f"  💡 生产环境建议使用完整法律全文:")
        print(f"     python fetch_national_laws.py --output ./full_laws/")
        print(f"     python agent_main.py --law-dir ./full_laws/ --merge")
        for t in topics:
            print(f"    📝摘要 [{t['id']}] {t['title']} ({t['char_count']:,}字)")

    else:
        print("  请指定数据来源:")
        print("  生产级: python agent_main.py --law-dir ./full_laws/ --merge")
        print("  演示版: python agent_main.py --demo")
        sys.exit(1)

    if not documents:
        print("  未加载到任何文档，请检查路径")
        sys.exit(1)

    total_chars = sum(len(d.content) for d in documents)
    print(f"  共 {len(documents)} 份文档, {total_chars:,} 字符")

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

    # ═══════════════════════════════════════════
    # Phase 3: 构建混合索引
    # ═══════════════════════════════════════════
    _phase(3, "构建混合索引 (ChromaDB + BM25)")

    from latechunk_engine.retriever import VectorStoreRetriever
    from latechunk_engine.hybrid_retriever import BM25Retriever, HybridRetriever

    # 向量索引（支持持久化）
    vector_retriever = VectorStoreRetriever(
        collection_name="legal_index",
        embedding_model=engine.model,
        persist_directory=args.persist_dir,  # 向量数据库保存到磁盘
    )
    vector_retriever.build_index(child_chunks, parent_chunks)
    print(f"  向量数据库: {args.persist_dir}")

    # BM25 索引
    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(child_chunks)

    # 混合检索器
    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        alpha=0.6,
    )

    print(f"  向量索引: {vector_retriever.get_stats()['chromadb_count']} 条")
    print(f"  BM25索引: {len(bm25_retriever.chunks)} 条")

    # ═══════════════════════════════════════════
    # Phase 4: 初始化法律 Agent
    # ═══════════════════════════════════════════
    _phase(4, "初始化法律咨询 Agent")

    from latechunk_engine.llm_service import LLMService
    from latechunk_engine.legal_agent import LegalAgent

    llm_service = LLMService(
        provider=args.llm_provider,
        model_name=args.llm_model,
    )

    agent = LegalAgent(
        llm_service=llm_service,
        hybrid_retriever=hybrid_retriever,
        top_k=5,
        verbose=_verbose,
    )

    print(f"  LLM: {args.llm_provider}/{args.llm_model}")
    print(f"  工具: legal_retrieval, case_matching, legal_interpretation")
    print(f"  检索策略: Hybrid (BM25 + Vector, α=0.6)")

    # ═══════════════════════════════════════════
    # Phase 5: 交互式法律咨询
    # ═══════════════════════════════════════════
    _phase(5, "交互式法律咨询 (输入 'quit' 或 'exit' 退出)")

    total_time = time.time() - total_start
    print(f"\n  初始化完成 | 总耗时: {total_time:.1f}s")
    print("  " + "─" * 50)

    # 知识库来源提示
    if args.demo:
        print(f"\n  📚 知识库: 内置法律知识库 ({len(documents)}部法律法规)")
    elif args.pdf_dir:
        print(f"\n  📚 知识库: PDF 目录 ({args.pdf_dir})")

    # 演示查询
    demo_queries = [
        "合同一方违约，另一方可以要求哪些赔偿？",
        "什么是不可抗力？在什么情况下可以适用？",
        "劳动者被无故辞退，如何维护自己的权益？",
        "离婚时夫妻共同财产如何分割？",
        "交通事故中酒驾的法律责任是什么？",
    ]

    print("\n  演示查询:")
    for q in demo_queries:
        print(f"\n  Q: {q}")
        result = agent.chat_with_sources(q)
        answer = result["answer"]
        # 截断显示
        if len(answer) > 300:
            answer = answer[:300] + "..."
        print(f"  A: {answer}")
        if result["steps"]:
            print(f"  [推理步骤: {len(result['steps'])} 步]")

    # 交互循环
    print("\n" + "─" * 55)
    print("  进入交互模式 (输入 quit 退出)")
    print("─" * 55)

    while True:
        try:
            question = input("\n  您的法律问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  再见！")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q", "退出"):
            print("  再见！如有进一步法律问题，欢迎再次咨询。")
            break

        result = agent.chat_with_sources(question)
        print(f"\n  {result['answer']}")

        if _verbose and result["steps"]:
            print(f"\n  [推理过程]")
            for step in result["steps"]:
                print(f"    → {step}")

        print(f"  [耗时 {result['elapsed_ms']:.0f}ms]")


# ─────────────────────────────────────────────
# 兼容旧版入口（重定向到 LegalKnowledgeBase）
# ─────────────────────────────────────────────

def _generate_demo_legal_docs() -> list:
    """
    生成演示用法律文书数据（兼容旧版调用）
    
    已迁移到 LegalKnowledgeBase，此函数保留兼容。
    """
    from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
    return LegalKnowledgeBase().load_all()


if __name__ == "__main__":
    main()

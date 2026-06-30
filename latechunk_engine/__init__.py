"""
LateChunk Engine - 企业级长文档语义解析与 Late Chunking 知识库引擎
                    + 法律咨询 AI Agent (LangChain)

核心算法流程:
    1. 全局上下文向量化 (Late Chunking)
    2. 语义边界切分与均值池化
    3. 父子文档检索 (Small-to-Big)
    4. BM25 + 向量混合检索 (Hybrid RRF)
    5. LangChain Agent 编排 + LLM 生成回答
    6. 量化评估与迭代
"""

# ── 核心引擎 ──
from latechunk_engine.models import Document, Chunk, ChunkNode, RetrievalResult, EvalMetrics
from latechunk_engine.late_chunking_engine import LateChunkingEngine
from latechunk_engine.retriever import VectorStoreRetriever
from latechunk_engine.semantic_chunker import SemanticChunker
from latechunk_engine.evaluation import Evaluator

# ── 扩展模块: PDF 加载 ──
from latechunk_engine.pdf_loader import LegalPDFLoader, load_legal_pdfs

# ── 扩展模块: 混合检索 ──
from latechunk_engine.hybrid_retriever import BM25Retriever, HybridRetriever

# ── 扩展模块: 增量索引 ──
from latechunk_engine.incremental_indexer import IncrementalIndexer

# ── 扩展模块: LLM + Agent ──
from latechunk_engine.llm_service import LLMService
from latechunk_engine.legal_agent import LegalAgent
from latechunk_engine.legal_tools import (
    LegalRetrievalTool,
    CaseMatchingTool,
    LegalInterpretationTool,
    create_legal_tools,
)

# ── 扩展模块: 法律知识库 ──
from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
from latechunk_engine.legal_data_fetcher import LegalDataFetcher

__version__ = "0.2.0"
__all__ = [
    # 核心引擎
    "Document", "Chunk", "ChunkNode", "RetrievalResult", "EvalMetrics",
    "LateChunkingEngine", "VectorStoreRetriever", "SemanticChunker", "Evaluator",
    # PDF 加载
    "LegalPDFLoader", "load_legal_pdfs",
    # 混合检索
    "BM25Retriever", "HybridRetriever",
    # 增量索引
    "IncrementalIndexer",
    # LLM + Agent
    "LLMService", "LegalAgent",
    "LegalRetrievalTool", "CaseMatchingTool", "LegalInterpretationTool",
    "create_legal_tools",
    # 法律知识库
    "LegalKnowledgeBase", "LegalDataFetcher",
]

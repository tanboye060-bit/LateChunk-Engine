"""
法律咨询 API 服务 (FastAPI)
============================
RESTful API 服务，支持法律咨询问答和知识库管理。

启动方式:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

API 文档:
    启动后访问 http://localhost:8000/docs

API 列表:
    POST /api/chat          — 法律咨询对话
    POST /api/chat/stream   — 流式对话（SSE）
    POST /api/kb/upload      — 上传法律文书 PDF
    POST /api/kb/index       — 触发增量索引
    GET  /api/kb/stats       — 知识库状态
    GET  /api/health         — 健康检查
"""

import os
import logging
import time
from typing import Optional
from pathlib import Path

# HuggingFace 镜像
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(levelname)-7s │ %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────

app = FastAPI(
    title="AI 法律顾问 API",
    description="基于 Late Chunking + LangChain Agent 的法律咨询系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# 全局状态
# ─────────────────────────────────────────────

class AppState:
    """应用全局状态"""
    agent = None
    engine = None
    hybrid_retriever = None
    incremental_indexer = None
    kb_loaded = False
    upload_dir = Path("./legal_data/uploads")

state = AppState()


# ─────────────────────────────────────────────
# 请求/响应模型
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    """对话请求"""
    question: str = Field(..., description="法律问题", min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20, description="检索结果数")


class ChatResponse(BaseModel):
    """对话响应"""
    answer: str
    steps: list[str] = []
    elapsed_ms: float = 0
    sources: list[dict] = []


class KBStatsResponse(BaseModel):
    """知识库状态响应"""
    loaded: bool
    documents: int = 0
    child_chunks: int = 0
    parent_chunks: int = 0
    total_chars: int = 0
    bm25_chunks: int = 0


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    kb_loaded: bool
    version: str = "1.0.0"


class IndexResponse(BaseModel):
    """索引结果"""
    new_docs: int
    updated_docs: int
    skipped_docs: int
    total_new_chunks: int
    message: str


# ─────────────────────────────────────────────
# 启动事件
# ─────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """应用启动时初始化"""
    state.upload_dir.mkdir(parents=True, exist_ok=True)

    # 检查是否有已上传的文档，自动加载
    pdf_files = list(state.upload_dir.glob("*.pdf"))
    if pdf_files:
        logger.info(f"发现 {len(pdf_files)} 个已上传的 PDF，自动加载...")
        _initialize_kb(list(state.upload_dir.glob("*.pdf")))


# ─────────────────────────────────────────────
# API 端点
# ─────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    return HealthResponse(
        status="ok" if state.kb_loaded else "kb_not_loaded",
        kb_loaded=state.kb_loaded,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """法律咨询对话"""
    if not state.kb_loaded or state.agent is None:
        raise HTTPException(status_code=503, detail="知识库尚未加载，请先上传法律文书或加载演示数据")

    result = state.agent.chat_with_sources(request.question)

    return ChatResponse(
        answer=result["answer"],
        steps=result.get("steps", []),
        elapsed_ms=result.get("elapsed_ms", 0),
    )


@app.post("/api/kb/upload")
async def upload_pdf(files: list[UploadFile] = File(...)):
    """上传法律文件 (支持 PDF/DOCX/TXT/MD)"""
    supported_suffixes = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
    uploaded = []
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in supported_suffixes:
            raise HTTPException(status_code=400, detail=f"不支持的文件格式 '{suffix}': {file.filename}")

        save_path = state.upload_dir / file.filename
        content = await file.read()
        save_path.write_bytes(content)
        uploaded.append(str(save_path))
        logger.info(f"已上传: {file.filename} ({len(content)} bytes)")

    return {"uploaded": len(uploaded), "files": uploaded, "message": "上传成功，请调用 /api/kb/index 触发索引"}


@app.post("/api/kb/index", response_model=IndexResponse)
async def trigger_index():
    """触发知识库索引构建"""
    # 扫描所有支持格式的文件
    supported_suffixes = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
    all_files = [
        fp for fp in state.upload_dir.iterdir()
        if fp.is_file() and fp.suffix.lower() in supported_suffixes
    ]

    if not all_files and not state.kb_loaded:
        # 使用演示数据
        logger.info("未找到上传的文件，使用演示数据")
        _initialize_kb([], use_demo=True)
    else:
        _initialize_kb(all_files)

    if state.incremental_indexer:
        # 增量索引模式
        from latechunk_engine.pdf_loader import LegalPDFLoader
        loader = LegalPDFLoader()
        docs = []
        for f in all_files:
            try:
                docs.append(loader.load_single(str(f)))
            except Exception as e:
                logger.warning(f"跳过 {f}: {e}")

        if docs:
            result = state.incremental_indexer.index_documents(docs)
            return IndexResponse(**result, message="增量索引完成")

    return IndexResponse(
        new_docs=0, updated_docs=0, skipped_docs=0,
        total_new_chunks=0, message="全量索引已构建"
    )


@app.get("/api/kb/stats", response_model=KBStatsResponse)
async def kb_stats():
    """知识库状态"""
    if not state.kb_loaded:
        return KBStatsResponse(loaded=False)

    stats = state.hybrid_retriever.get_stats() if state.hybrid_retriever else {}
    return KBStatsResponse(
        loaded=True,
        documents=stats.get("total_child_chunks", 0) and 1,
        child_chunks=stats.get("total_child_chunks", 0),
        parent_chunks=stats.get("total_parent_chunks", 0),
        bm25_chunks=stats.get("bm25_chunks", 0),
    )


# ─────────────────────────────────────────────
# 内部初始化逻辑
# ─────────────────────────────────────────────

def _initialize_kb(pdf_paths: list = None, use_demo: bool = True):
    """初始化知识库"""
    from latechunk_engine.models import Document

    documents = []

    # 加载 PDF
    if pdf_paths:
        from latechunk_engine.pdf_loader import LegalPDFLoader
        loader = LegalPDFLoader()
        for path in pdf_paths:
            try:
                documents.append(loader.load_single(str(path)))
            except Exception as e:
                logger.warning(f"跳过 {path}: {e}")

    # 加载演示数据
    if use_demo and not documents:
        from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
        documents = LegalKnowledgeBase().load_all()

    if not documents:
        logger.error("未加载到任何文档")
        return

    # Late Chunking
    from latechunk_engine.late_chunking_engine import LateChunkingEngine
    engine = LateChunkingEngine(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        max_seq_length=512,
        similarity_threshold=0.50,
        parent_merge_count=3,
    )
    child_chunks, parent_chunks = engine.process_documents(documents)

    # 构建索引
    from latechunk_engine.retriever import VectorStoreRetriever
    from latechunk_engine.hybrid_retriever import BM25Retriever, HybridRetriever

    vector_retriever = VectorStoreRetriever(
        collection_name="legal_api_index",
        embedding_model=engine.model,
        persist_directory="./chroma_db_api",  # 持久化到磁盘
    )
    vector_retriever.build_index(child_chunks, parent_chunks)

    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(child_chunks)

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        alpha=0.6,
    )

    # 增量索引器
    from latechunk_engine.incremental_indexer import IncrementalIndexer
    incremental_indexer = IncrementalIndexer(
        engine=engine,
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        state_file=".api_index_state.json",
    )

    # 初始化 Agent
    from latechunk_engine.llm_service import LLMService
    from latechunk_engine.legal_agent import LegalAgent

    llm_service = LLMService.from_env()
    agent = LegalAgent(
        llm_service=llm_service,
        hybrid_retriever=hybrid_retriever,
        top_k=5,
    )

    # 更新全局状态
    state.agent = agent
    state.engine = engine
    state.hybrid_retriever = hybrid_retriever
    state.incremental_indexer = incremental_indexer
    state.kb_loaded = True

    logger.info(
        f"知识库初始化完成 | 文档: {len(documents)} | "
        f"Child: {len(child_chunks)} | Parent: {len(parent_chunks)}"
    )


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

"""
法律咨询 Web 界面 (Streamlit)
==============================
基于 Streamlit 构建的法律咨询对话界面。

启动方式:
    streamlit run web_app.py

功能:
    - 聊天式对话界面
    - 支持上传 PDF 法律文书
    - 显示 Agent 推理步骤
    - 知识库状态展示
"""

import os
import sys
import time
import logging

# HuggingFace 镜像
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 自动加载 .env 文件
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import streamlit as st

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 页面配置
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="AI 法律顾问",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────
# 初始化 Session State
# ─────────────────────────────────────────────

def init_session_state():
    """初始化会话状态"""
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "engine" not in st.session_state:
        st.session_state.engine = None
    if "hybrid_retriever" not in st.session_state:
        st.session_state.hybrid_retriever = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "kb_loaded" not in st.session_state:
        st.session_state.kb_loaded = False
    if "kb_stats" not in st.session_state:
        st.session_state.kb_stats = {}


init_session_state()


# ─────────────────────────────────────────────
# 侧边栏
# ─────────────────────────────────────────────

with st.sidebar:
    st.title("⚖️ AI 法律顾问")
    st.markdown("---")

    # LLM 配置（从 .env 文件读取，不在 UI 暴露敏感信息）
    st.subheader("🤖 模型配置")
    
    # 从环境变量读取配置（.env 文件已自动加载）
    llm_provider = os.environ.get("LLM_PROVIDER", "openai")
    llm_model = os.environ.get("LLM_MODEL", "qwen-max")
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    
    # 显示当前配置（只读，不暴露 API Key）
    st.text(f"服务商: {llm_provider}")
    st.text(f"模型: {llm_model}")
    if base_url:
        st.text(f"API: {base_url}")
    
    # 检查 API Key 是否已配置
    if not os.environ.get("OPENAI_API_KEY"):
        st.warning("⚠️ 未配置 OPENAI_API_KEY，请在 .env 文件中设置")
    else:
        st.success("✅ API Key 已配置")

    st.markdown("---")

    # 知识库管理
    st.subheader("📚 知识库管理")

    # 文件上传（支持多种格式）
    uploaded_files = st.file_uploader(
        "上传法律文件 (PDF/DOCX/TXT/MD)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    # 或使用演示数据
    use_demo = st.checkbox("使用内置摘要版（31部精选条款，快速演示）", value=False)

    # 完整法律全文目录
    st.markdown("---")
    st.caption("📖 生产级: 输入完整法律全文目录路径")
    law_dir = st.text_input(
        "完整法律全文目录",
        value="",
        placeholder="如: ./full_laws/",
        help="放入从 flk.npc.gov.cn 下载的法律全文 TXT/PDF 文件",
    )
    merge_builtin = st.checkbox("合并内置摘要（推荐）", value=True) if law_dir else False

    if st.button("🔄 加载知识库"):
        with st.spinner("正在构建知识库索引..."):
            _load_knowledge_base(uploaded_files, use_demo, law_dir, merge_builtin, llm_provider, llm_model)

    # 知识库状态
    if st.session_state.kb_loaded:
        st.success("✅ 知识库已加载")
        stats = st.session_state.kb_stats
        st.json(stats)
    else:
        st.warning("⚠️ 知识库未加载")

    st.markdown("---")

    # 操作
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        st.rerun()


# ─────────────────────────────────────────────
# 知识库加载逻辑
# ─────────────────────────────────────────────

def _load_knowledge_base(uploaded_files, use_demo, law_dir, merge_builtin, llm_provider, llm_model):
    """加载并索引知识库"""
    from latechunk_engine.models import Document

    documents = []
    kb_info = []

    # 加载上传的文件
    if uploaded_files:
        import tempfile
        from latechunk_engine.pdf_loader import LegalPDFLoader

        loader = LegalPDFLoader()
        for uf in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uf.name)[1]) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            try:
                doc = loader.load_single(tmp_path)
                documents.append(doc)
            except Exception as e:
                st.warning(f"文件 {uf.name} 加载失败: {e}")
            finally:
                os.unlink(tmp_path)

    # 加载完整法律全文目录
    if law_dir:
        from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
        kb = LegalKnowledgeBase()
        if merge_builtin:
            law_docs = kb.load_with_external(law_dir)
            kb_info.append(f"合并加载: 内置摘要 + 外部全文")
        else:
            law_docs = kb.load_from_directory(law_dir)
            kb_info.append(f"完整法律全文: {len(law_docs)} 份")
        documents.extend(law_docs)

    # 加载摘要版演示数据
    if use_demo:
        from latechunk_engine.legal_knowledge_base import LegalKnowledgeBase
        kb = LegalKnowledgeBase()
        summary_docs = kb.load_all()
        documents.extend(summary_docs)
        kb_info.append(f"内置摘要版: {len(summary_docs)} 部精选条款")

    if not documents:
        st.error("未加载到任何文档")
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
        collection_name="legal_web_index",
        embedding_model=engine.model,
        persist_directory="./chroma_db_web",  # 持久化到磁盘
    )
    vector_retriever.build_index(child_chunks, parent_chunks)

    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(child_chunks)

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        alpha=0.6,
    )

    # 初始化 Agent
    from latechunk_engine.llm_service import LLMService
    from latechunk_engine.legal_agent import LegalAgent

    llm_service = LLMService(provider=llm_provider, model_name=llm_model)
    agent = LegalAgent(
        llm_service=llm_service,
        hybrid_retriever=hybrid_retriever,
        top_k=5,
        verbose=False,
    )

    # 保存到 session
    st.session_state.agent = agent
    st.session_state.engine = engine
    st.session_state.hybrid_retriever = hybrid_retriever
    st.session_state.kb_loaded = True
    st.session_state.kb_stats = {
        "documents": len(documents),
        "child_chunks": len(child_chunks),
        "parent_chunks": len(parent_chunks),
        "total_chars": sum(len(d.content) for d in documents),
        "kb_info": kb_info,
    }


# ─────────────────────────────────────────────
# 主对话区域
# ─────────────────────────────────────────────

st.title("⚖️ AI 法律顾问")
st.caption("基于 Late Chunking + LangChain Agent 的法律咨询系统 | 仅供参考，不构成法律意见")

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("steps"):
            with st.expander("🔍 查看推理过程"):
                for step in msg["steps"]:
                    st.text(f"→ {step}")
        if msg.get("elapsed_ms"):
            st.caption(f"⏱ {msg['elapsed_ms']:.0f}ms")

# 用户输入
if prompt := st.chat_input("请输入您的法律问题..."):
    # 检查知识库
    if not st.session_state.kb_loaded:
        st.warning("请先在侧边栏加载知识库")
        st.stop()

    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Agent 回答
    with st.chat_message("assistant"):
        with st.spinner("正在分析法律问题..."):
            result = st.session_state.agent.chat_with_sources(prompt)

        st.markdown(result["answer"])

        if result.get("steps"):
            with st.expander("🔍 查看推理过程"):
                for step in result["steps"]:
                    st.text(f"→ {step}")

        st.caption(f"⏱ {result['elapsed_ms']:.0f}ms")

    # 保存消息
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "steps": result.get("steps", []),
        "elapsed_ms": result.get("elapsed_ms", 0),
    })

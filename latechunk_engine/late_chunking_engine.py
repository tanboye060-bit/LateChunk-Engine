"""
Late Chunking 核心引擎
======================
颠覆传统"先切分再 Embedding"模式的革命性算法实现

核心流程:
    ┌─────────────────────────────────────────────────────────────┐
    │  1. 整篇文档 → Tokenizer → 全局 Token ID 序列              │
    │  2. Token IDs → Model → 每个 Token 的全局上下文向量        │
    │     （自注意力机制使每个 token 都"看到"了整篇文档）          │
    │  3. 句子切分 → 字符位置 → Token 跨度映射                   │
    │  4. 语义边界检测 → 确定分块区间                             │
    │  5. 对每个分块的 Token 向量执行均值池化 → Chunk Embedding   │
    │  6. 构建父子层级 → 存入向量数据库                           │
    └─────────────────────────────────────────────────────────────┘

理论依据:
    - Transformer 的自注意力机制 O(n²) 复杂度使得 token 间的交互是全局的
    - 先切分再嵌入会破坏跨块的语义依赖（代词指代、主题延续等）
    - Late Chunking 让分块内的 token embedding 已经融合了全局信息
    - 均值池化后的 chunk embedding 质量远优于独立嵌入
"""

from __future__ import annotations
import logging
import time
from typing import Optional
import numpy as np
from tqdm import tqdm

from latechunk_engine.models import Document, Chunk, ChunkNode
from latechunk_engine.semantic_chunker import SemanticChunker
from latechunk_engine.utils import clean_text, map_char_to_token_span

logger = logging.getLogger(__name__)


class LateChunkingEngine:
    """
    Late Chunking 引擎 —— 全局上下文向量化 + 语义边界切分 + 均值池化

    Parameters
    ----------
    model_name : str
        HuggingFace 模型名称，默认使用多语言模型以支持中文
    max_seq_length : int
        模型最大序列长度，越长支持的文档越长
    device : str
        推理设备，'auto' 自动选择 GPU/CPU
    similarity_threshold : float
        语义断点检测的相似度阈值
    parent_merge_count : int
        合并为父块的子块数量
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        max_seq_length: int = 512,
        device: str = "auto",
        similarity_threshold: float = 0.55,
        parent_merge_count: int = 3,
    ):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        # 自动检测可用设备
        import torch
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model = None
        self.tokenizer = None
        self.embedding_dim: int = 0

        self.chunker = SemanticChunker(
            similarity_threshold=similarity_threshold,
            parent_merge_count=parent_merge_count,
        )

    # ─────────────────────────────────────────
    # 模型加载
    # ─────────────────────────────────────────

    def load_model(self) -> None:
        """
        加载 Embedding 模型和 Tokenizer

        采用 SentenceTransformer 封装，底层调用 HuggingFace Transformers。
        模型选择原则:
            1. 支持长上下文（>= 512 tokens）
            2. 多语言能力（覆盖中文）
            3. 语义表示质量高
        """
        from sentence_transformers import SentenceTransformer

        logger.info(f"[LateChunkingEngine] 正在加载模型: {self.model_name}")
        start = time.time()

        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.model.max_seq_length = self.max_seq_length
        self.tokenizer = self.model.tokenizer

        # 探测 embedding 维度
        probe = self.model.encode(["维度探测"], convert_to_numpy=True)
        self.embedding_dim = probe.shape[1]

        elapsed = time.time() - start
        logger.info(
            f"[LateChunkingEngine] 模型加载完成 | "
            f"维度={self.embedding_dim} | "
            f"最大长度={self.max_seq_length} | "
            f"耗时={elapsed:.1f}s"
        )

    # ─────────────────────────────────────────
    # 核心算法: 全局 Token Embedding 提取
    # ─────────────────────────────────────────

    def _get_global_token_embeddings(self, text: str) -> tuple[np.ndarray, Optional[list]]:
        """
        ★ Late Chunking 核心步骤 ★

        将整篇文档一次性输入模型，获取每个 token 的全局上下文向量。
        由于 Transformer 的自注意力机制，每个 token 的表示都融合了
        整篇文档的信息——这就是 Late Chunking 的理论基石。

        Parameters
        ----------
        text : str
            完整文档文本

        Returns
        -------
        token_embeddings : np.ndarray, shape=(seq_len, hidden_dim)
            每个 token 的全局上下文向量
        offset_mapping : list or None
            token 到字符的映射关系（仅 fast tokenizer 可用）
        """
        # Tokenize 全文
        encode_kwargs = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
            "max_length": self.max_seq_length,
        }

        # 尝试获取 offset_mapping（仅 fast tokenizer 支持）
        offset_mapping = None
        try:
            encoded = self.tokenizer(text, return_offsets_mapping=True, **encode_kwargs)
            # 提取 offset_mapping（去除 batch 维度）
            raw_offsets = encoded.pop("offset_mapping")[0].tolist()
            offset_mapping = [tuple(o) for o in raw_offsets]
        except (TypeError, ValueError):
            encoded = self.tokenizer(text, **encode_kwargs)
            offset_mapping = None

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        seq_len = input_ids.shape[1]

        logger.info(
            f"[GlobalEncoding] 文档 token 数: {seq_len} | "
            f"offset_mapping: {'有' if offset_mapping else '无'}"
        )

        # 前向传播获取 hidden states
        import torch
        with torch.no_grad():
            outputs = self.model[0].auto_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            # 取最后一层 hidden state: shape=(1, seq_len, hidden_dim)
            token_embeddings = outputs.last_hidden_state[0].cpu().numpy()

        return token_embeddings, offset_mapping

    # ─────────────────────────────────────────
    # 句子 → Token 跨度映射 + 句子向量计算
    # ─────────────────────────────────────────

    def _compute_sentence_vectors(
        self,
        sentences: list[tuple[str, int, int]],
        token_embeddings: np.ndarray,
        total_chars: int,
        offset_mapping: Optional[list],
    ) -> np.ndarray:
        """
        将全局 token embedding 映射到每个句子，通过均值池化获取句子向量

        关键洞察:
            这些句子向量并非独立编码，而是来自全局编码后的 token 子集，
            因此每个句子向量天然包含了与全文其他部分的语义关联。

        Returns
        -------
        sentence_vectors : np.ndarray, shape=(num_sentences, dim)
        """
        seq_len, hidden_dim = token_embeddings.shape
        sentence_vectors = []

        for text, char_start, char_end in sentences:
            tok_start, tok_end = map_char_to_token_span(
                char_start, char_end, total_chars, seq_len, offset_mapping
            )
            # 确保至少有 1 个 token
            if tok_end <= tok_start:
                tok_end = tok_start + 1

            # 均值池化: 对该句子对应的 token 向量取平均
            span_vectors = token_embeddings[tok_start:tok_end]
            if len(span_vectors) == 0:
                span_vectors = token_embeddings[max(0, tok_start - 1):tok_start]

            pooled = np.mean(span_vectors, axis=0)
            sentence_vectors.append(pooled)

        return np.array(sentence_vectors)

    # ─────────────────────────────────────────
    # 处理单篇文档
    # ─────────────────────────────────────────

    def process_document(self, document: Document) -> tuple[list[Chunk], list[Chunk]]:
        """
        Late Chunking 完整处理流水线

        Parameters
        ----------
        document : Document
            待处理的原始文档

        Returns
        -------
        (child_chunks, parent_chunks) :
            子块列表（用于检索）和父块列表（用于上下文回溯）
        """
        if self.model is None:
            self.load_model()

        content = clean_text(document.content)
        if not content:
            return [], []

        logger.info(f"[ProcessDocument] {document.title} | 字符数={len(content)}")

        # ── Step 1: 全局编码 ──
        token_embeddings, offset_mapping = self._get_global_token_embeddings(content)
        total_chars = len(content)

        # ── Step 2: 句子切分 ──
        from latechunk_engine.utils import split_chinese_sentences
        sentences = split_chinese_sentences(content)
        if not sentences:
            return [], []

        # ── Step 3: Token→Sentence 映射 + 均值池化 ──
        sentence_vectors = self._compute_sentence_vectors(
            sentences, token_embeddings, total_chars, offset_mapping
        )

        # ── Step 4: 语义边界切分 + 父子层级构建 ──
        child_chunks, parent_chunks = self.chunker.chunk_document(
            doc_id=document.id,
            content=content,
            sentence_embeddings=sentence_vectors,
        )

        # ── Step 5: 为 child chunk 计算最终 embedding ──
        # 将 child chunk 的句子范围内的 sentence vectors 再次均值池化
        for chunk in child_chunks:
            s_start = chunk.metadata.get("sentence_start", 0)
            s_end = chunk.metadata.get("sentence_end", len(sentence_vectors))
            s_end = min(s_end, len(sentence_vectors))
            if s_start < s_end:
                chunk_vectors = sentence_vectors[s_start:s_end]
                chunk.embedding = np.mean(chunk_vectors, axis=0).tolist()
            else:
                chunk.embedding = np.zeros(self.embedding_dim).tolist()

        # ── Step 6: 为 parent chunk 计算 embedding ──
        for parent in parent_chunks:
            child_embs = [
                c.embedding for c in child_chunks
                if c.parent_chunk_id == parent.id and c.embedding is not None
            ]
            if child_embs:
                parent.embedding = np.mean(child_embs, axis=0).tolist()
            else:
                parent.embedding = np.zeros(self.embedding_dim).tolist()

        logger.info(
            f"[ProcessDocument] 完成 | "
            f"Child Chunks: {len(child_chunks)} | "
            f"Parent Chunks: {len(parent_chunks)}"
        )

        return child_chunks, parent_chunks

    # ─────────────────────────────────────────
    # 批量处理
    # ─────────────────────────────────────────

    def process_documents(
        self, documents: list[Document]
    ) -> tuple[list[Chunk], list[Chunk]]:
        """
        批量处理多篇文档，返回所有子块和父块
        """
        if self.model is None:
            self.load_model()

        all_children: list[Chunk] = []
        all_parents: list[Chunk] = []

        for doc in tqdm(documents, desc="Late Chunking 处理文档"):
            children, parents = self.process_document(doc)
            all_children.extend(children)
            all_parents.extend(parents)

        logger.info(
            f"[BatchProcess] 总计: {len(all_children)} child chunks, "
            f"{len(all_parents)} parent chunks"
        )
        return all_children, all_parents

    # ─────────────────────────────────────────
    # 构建层级树
    # ─────────────────────────────────────────

    @staticmethod
    def build_hierarchy(
        child_chunks: list[Chunk], parent_chunks: list[Chunk]
    ) -> list[ChunkNode]:
        """
        构建父子分块层级树

        Returns
        -------
        parent_nodes : list[ChunkNode]
            父节点列表，每个父节点包含其子节点的引用
        """
        # 创建 parent nodes
        parent_nodes = {p.id: ChunkNode(chunk=p) for p in parent_chunks}

        # 关联 child nodes
        for child in child_chunks:
            child_node = ChunkNode(chunk=child)
            if child.parent_chunk_id and child.parent_chunk_id in parent_nodes:
                parent_nodes[child.parent_chunk_id].add_child(child_node)

        return list(parent_nodes.values())

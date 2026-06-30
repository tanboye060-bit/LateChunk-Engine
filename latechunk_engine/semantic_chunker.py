"""
语义边界切分器
==============
核心算法:
    1. 将文档拆分为句子级最小语义单元
    2. 计算相邻句子 embedding 的余弦相似度
    3. 在相似度骤降处确定语义边界（断点检测法）
    4. 将句子合并为语义连贯的 Chunk

这是 Late Chunking 区别于传统分块的关键步骤：
    - 传统方法: 先切分 → 再嵌入（每块独立嵌入，丢失全局上下文）
    - Late Chunking: 先嵌入 → 再切分（每块嵌入来自全局编码，保留完整语义）
"""

from __future__ import annotations
import numpy as np
from typing import Optional
from latechunk_engine.models import Chunk
from latechunk_engine.utils import cosine_similarity, split_chinese_sentences


class SemanticChunker:
    """
    基于语义相似度的自适应分块器

    Parameters
    ----------
    similarity_threshold : float
        相邻句子相似度低于此值时视为语义断点，默认 0.55
    min_sentences_per_chunk : int
        每个分块最少包含的句子数，防止碎片化，默认 2
    max_sentences_per_chunk : int
        每个分块最多包含的句子数，防止过大块，默认 6
    parent_merge_count : int
        将多少个相邻 child chunk 合并为一个 parent chunk，默认 3
    """

    def __init__(
        self,
        similarity_threshold: float = 0.55,
        min_sentences_per_chunk: int = 2,
        max_sentences_per_chunk: int = 6,
        parent_merge_count: int = 3,
    ):
        self.similarity_threshold = similarity_threshold
        self.min_sentences_per_chunk = min_sentences_per_chunk
        self.max_sentences_per_chunk = max_sentences_per_chunk
        self.parent_merge_count = parent_merge_count

    # ─────────────────────────────────────────
    # 主入口
    # ─────────────────────────────────────────

    def chunk_document(
        self,
        doc_id: str,
        content: str,
        sentence_embeddings: np.ndarray,
    ) -> tuple[list[Chunk], list[Chunk]]:
        """
        对一篇文档进行语义分块，返回 (child_chunks, parent_chunks)

        Parameters
        ----------
        doc_id : str
            文档唯一标识
        content : str
            文档全文
        sentence_embeddings : np.ndarray
            句子级 embedding 矩阵，shape=(num_sentences, dim)
            注意: 这些 embedding 应来自全局编码（Late Chunking），而非独立编码

        Returns
        -------
        (child_chunks, parent_chunks)
        """
        # Step 1: 句子切分
        sentences = split_chinese_sentences(content)
        if not sentences:
            return [], []

        # 对齐: 若句子数与 embedding 行数不一致，取较小值
        n = min(len(sentences), len(sentence_embeddings))
        sentences = sentences[:n]
        sentence_embeddings = sentence_embeddings[:n]

        # Step 2: 检测语义断点
        boundaries = self._detect_boundaries(sentence_embeddings)

        # Step 3: 根据断点合并句子为 child chunk
        child_chunks = self._create_child_chunks(doc_id, sentences, boundaries)

        # Step 4: 合并 child chunk 为 parent chunk
        parent_chunks = self._create_parent_chunks(doc_id, child_chunks, sentences)

        return child_chunks, parent_chunks

    # ─────────────────────────────────────────
    # 语义断点检测
    # ─────────────────────────────────────────

    def _detect_boundaries(self, embeddings: np.ndarray) -> list[int]:
        """
        检测语义断点 —— 使用相似度下降检测法

        算法原理:
            计算相邻句子 embedding 的余弦相似度序列，
            当相似度低于阈值且满足最小/最大句数约束时，标记为断点。

        Parameters
        ----------
        embeddings : np.ndarray, shape=(n, dim)
            句子 embedding 矩阵

        Returns
        -------
        boundaries : list[int]
            断点索引列表，表示在第 i 句之后切分
        """
        n = len(embeddings)
        if n <= self.max_sentences_per_chunk:
            return []

        # 计算相邻句对的余弦相似度序列
        similarities = []
        for i in range(n - 1):
            sim = cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)

        # 自适应阈值: 使用相似度均值减去一个标准差
        sim_array = np.array(similarities)
        adaptive_threshold = max(
            self.similarity_threshold,
            float(np.mean(sim_array) - 0.5 * np.std(sim_array))
        )

        # 扫描检测断点
        boundaries = []
        last_boundary = -1

        for i, sim in enumerate(similarities):
            sentences_since_last = i - last_boundary

            # 硬约束: 达到最大句数必须切分
            if sentences_since_last >= self.max_sentences_per_chunk - 1:
                boundaries.append(i)
                last_boundary = i
                continue

            # 软约束: 超过最小句数且相似度低于阈值
            if (sentences_since_last >= self.min_sentences_per_chunk - 1
                    and sim < adaptive_threshold):
                boundaries.append(i)
                last_boundary = i

        return boundaries

    # ─────────────────────────────────────────
    # Child Chunk 创建
    # ─────────────────────────────────────────

    def _create_child_chunks(
        self,
        doc_id: str,
        sentences: list[tuple[str, int, int]],
        boundaries: list[int],
    ) -> list[Chunk]:
        """
        根据语义断点将句子合并为 child chunk（细粒度块）
        child chunk 用于向量检索，实现高精度语义匹配
        """
        chunks: list[Chunk] = []
        # 构建分段区间: [start, end)
        segments = []
        prev = 0
        for b in boundaries:
            segments.append((prev, b + 1))
            prev = b + 1
        segments.append((prev, len(sentences)))

        for idx, (start, end) in enumerate(segments):
            seg_sentences = sentences[start:end]
            if not seg_sentences:
                continue

            content = "".join(s[0] for s in seg_sentences)
            char_start = seg_sentences[0][1]
            char_end = seg_sentences[-1][2]

            chunk = Chunk(
                id=f"{doc_id}_child_{idx:04d}",
                content=content,
                parent_doc_id=doc_id,
                start_pos=char_start,
                end_pos=char_end,
                chunk_level=1,
                metadata={
                    "sentence_start": start,
                    "sentence_end": end,
                    "sentence_count": end - start,
                },
            )
            chunks.append(chunk)

        return chunks

    # ─────────────────────────────────────────
    # Parent Chunk 创建
    # ─────────────────────────────────────────

    def _create_parent_chunks(
        self,
        doc_id: str,
        child_chunks: list[Chunk],
        sentences: list[tuple[str, int, int]],
    ) -> list[Chunk]:
        """
        将相邻的 child chunk 合并为 parent chunk（粗粒度块）
        parent chunk 提供完整上下文，用于 Small-to-Big 检索时返回
        """
        parent_chunks: list[Chunk] = []
        parent_idx = 0

        for i in range(0, len(child_chunks), self.parent_merge_count):
            group = child_chunks[i:i + self.parent_merge_count]
            if not group:
                continue

            # 合并文本
            content = "".join(c.content for c in group)
            char_start = group[0].start_pos
            char_end = group[-1].end_pos

            parent = Chunk(
                id=f"{doc_id}_parent_{parent_idx:03d}",
                content=content,
                parent_doc_id=doc_id,
                start_pos=char_start,
                end_pos=char_end,
                chunk_level=2,
                metadata={
                    "child_chunk_ids": [c.id for c in group],
                    "child_count": len(group),
                },
            )
            parent_chunks.append(parent)

            # 建立父子链接
            for child in group:
                child.parent_chunk_id = parent.id

            parent_idx += 1

        return parent_chunks

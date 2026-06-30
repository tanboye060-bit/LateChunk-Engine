"""
混合检索器 (BM25 + 向量检索融合)
=================================
结合关键词匹配（BM25）和语义相似度（向量检索）的混合检索策略。

设计原理:
    - BM25: 基于 TF-IDF 的稀疏检索，擅长精确关键词匹配（法条编号、专业术语）
    - 向量检索: 基于语义 embedding 的稠密检索，擅长语义理解（用户意图匹配）
    - 融合: 使用 Reciprocal Rank Fusion (RRF) 算法合并两路排序结果

法律场景优势:
    - BM25 能精确匹配"民法典第577条"等法条编号
    - 向量检索能理解"房东不退押金怎么办"的法律语义
    - 两者互补，显著提升召回率
"""

from __future__ import annotations
import logging
import time
from typing import Optional
import numpy as np
import jieba

from latechunk_engine.models import Chunk, RetrievalResult
from latechunk_engine.retriever import VectorStoreRetriever

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# BM25 稀疏检索器
# ─────────────────────────────────────────────

class BM25Retriever:
    """
    基于 BM25 的中文稀疏检索器

    使用 jieba 分词后构建 BM25 索引，支持法条编号等精确匹配。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._bm25 = None
        self._chunks: list[Chunk] = []
        self._corpus: list[list[str]] = []

    def build_index(self, chunks: list[Chunk]) -> None:
        """
        构建 BM25 索引

        Parameters
        ----------
        chunks : list[Chunk]
            文档分块列表
        """
        from rank_bm25 import BM25Okapi

        self._chunks = chunks
        self._corpus = []

        for chunk in chunks:
            # jieba 分词
            tokens = list(jieba.cut(chunk.content))
            tokens = [t.strip() for t in tokens if t.strip() and len(t.strip()) > 0]
            self._corpus.append(tokens)

        if self._corpus:
            self._bm25 = BM25Okapi(self._corpus, k1=self.k1, b=self.b)

        logger.info(f"[BM25Retriever] 索引完成 | Chunks: {len(chunks)}")

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """增量添加新的 chunks（需重建索引）"""
        self._chunks.extend(chunks)
        if self._bm25 is not None:
            # 重建整个索引（BM25 不支持增量）
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        """重建 BM25 索引"""
        from rank_bm25 import BM25Okapi
        self._corpus = []
        for chunk in self._chunks:
            tokens = list(jieba.cut(chunk.content))
            tokens = [t.strip() for t in tokens if t.strip()]
            self._corpus.append(tokens)
        if self._corpus:
            self._bm25 = BM25Okapi(self._corpus, k1=self.k1, b=self.b)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """
        BM25 检索

        Parameters
        ----------
        query : str
            查询文本
        top_k : int
            返回结果数

        Returns
        -------
        list[(index, score)]
            匹配的 chunk 索引和分数
        """
        if self._bm25 is None or not self._corpus:
            return []

        query_tokens = list(jieba.cut(query))
        query_tokens = [t.strip() for t in query_tokens if t.strip()]

        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        # 获取 top_k
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((int(idx), float(scores[idx])))

        return results

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks


# ─────────────────────────────────────────────
# 混合检索器 (RRF 融合)
# ─────────────────────────────────────────────

class HybridRetriever:
    """
    BM25 + 向量检索 混合检索器

    使用 Reciprocal Rank Fusion (RRF) 算法融合两路结果:
        RRF_score(d) = Σ 1/(k + rank_i(d))

    其中 k 是平滑常数（通常取 60），rank_i 是文档在第 i 路检索中的排名。

    Parameters
    ----------
    vector_retriever : VectorStoreRetriever
        向量检索器（Late Chunking Small-to-Big）
    bm25_retriever : BM25Retriever
        BM25 检索器
    alpha : float
        向量检索权重 (0~1)，BM25 权重为 1-alpha
    rrf_k : int
        RRF 算法平滑常数
    """

    def __init__(
        self,
        vector_retriever: VectorStoreRetriever,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.6,
        rrf_k: int = 60,
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.alpha = alpha
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        return_parent: bool = True,
    ) -> list[RetrievalResult]:
        """
        混合检索: BM25 + 向量检索 + RRF 融合

        Parameters
        ----------
        query : str
            查询文本
        top_k : int
            返回结果数
        return_parent : bool
            是否返回父块上下文

        Returns
        -------
        list[RetrievalResult]
            融合排序后的检索结果
        """
        start_time = time.time()

        # ── 并行获取两路结果（此处串行，生产环境可用 asyncio） ──
        # 向量检索（多取一些用于融合）
        vector_results = self.vector_retriever.retrieve(
            query, top_k=top_k * 3, return_parent=return_parent
        )

        # BM25 检索
        bm25_raw = self.bm25_retriever.retrieve(query, top_k=top_k * 3)

        # ── RRF 融合 ──
        fused_results = self._rrf_fusion(
            vector_results=vector_results,
            bm25_raw=bm25_raw,
            top_k=top_k,
            return_parent=return_parent,
        )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.debug(
            f"[HybridRetriever] query='{query[:30]}...' | "
            f"向量={len(vector_results)}, BM25={len(bm25_raw)}, 融合={len(fused_results)} | "
            f"耗时={elapsed_ms:.1f}ms"
        )

        return fused_results

    def _rrf_fusion(
        self,
        vector_results: list[RetrievalResult],
        bm25_raw: list[tuple[int, float]],
        top_k: int,
        return_parent: bool,
    ) -> list[RetrievalResult]:
        """
        Reciprocal Rank Fusion 融合算法

        对两路检索结果的排名进行融合，避免分数尺度不一致的问题。
        """
        # chunk_id → RRF 累积分数
        rrf_scores: dict[str, float] = {}
        # chunk_id → RetrievalResult 缓存
        result_cache: dict[str, RetrievalResult] = {}

        # 向量检索排名贡献
        for rank, result in enumerate(vector_results):
            cid = result.chunk.id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + self.alpha / (self.rrf_k + rank + 1)
            result_cache[cid] = result

        # BM25 排名贡献
        bm25_chunks = self.bm25_retriever.chunks
        for rank, (chunk_idx, score) in enumerate(bm25_raw):
            if chunk_idx < len(bm25_chunks):
                chunk = bm25_chunks[chunk_idx]
                cid = chunk.id
                rrf_scores[cid] = rrf_scores.get(cid, 0) + (1 - self.alpha) / (self.rrf_k + rank + 1)

                # BM25 结果也需要缓存
                if cid not in result_cache:
                    # 尝试从向量检索器获取 parent
                    parent = None
                    if return_parent and chunk.parent_chunk_id:
                        parent = self.vector_retriever._parent_chunks.get(chunk.parent_chunk_id)

                    result_cache[cid] = RetrievalResult(
                        chunk=chunk,
                        score=score,
                        parent_chunk=parent,
                        retrieved_by="hybrid_bm25",
                    )

        # 按 RRF 分数排序
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        # 组装结果
        results = []
        for cid in sorted_ids[:top_k]:
            if cid in result_cache:
                result = result_cache[cid]
                # 更新 score 为 RRF 分数
                result.score = rrf_scores[cid]
                result.retrieved_by = "hybrid_rrf"
                results.append(result)

        return results

    # ─────────────────────────────────────────
    # 统计信息
    # ─────────────────────────────────────────

    def get_stats(self) -> dict:
        """返回混合检索器统计信息"""
        vector_stats = self.vector_retriever.get_stats()
        return {
            **vector_stats,
            "bm25_chunks": len(self.bm25_retriever.chunks),
            "alpha": self.alpha,
            "rrf_k": self.rrf_k,
            "method": "hybrid_bm25_vector_rrf",
        }

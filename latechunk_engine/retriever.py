"""
向量检索器 (Small-to-Big 父子文档检索)
======================================
核心机制:
    1. 将 child chunk 的 embedding 存入向量数据库（ChromaDB）
    2. 用户查询时，编码 query 并在向量库中搜索最相似的 child chunk
    3. 命中 child chunk 后，自动向上追溯到 parent chunk
    4. 返回 parent chunk 作为最终上下文——包含更完整的语义信息

这就是 Small-to-Big 的精髓:
    - 小块检索 → 高精度语义匹配（粒度细，定位准）
    - 大块返回 → 完整上下文（避免"只看到局部"的问题）
"""

from __future__ import annotations
import logging
import time
from typing import Optional
import numpy as np

from latechunk_engine.models import Chunk, RetrievalResult
from latechunk_engine.utils import cosine_similarity_batch

logger = logging.getLogger(__name__)


class VectorStoreRetriever:
    """
    基于 ChromaDB 的父子文档检索器

    Parameters
    ----------
    collection_name : str
        ChromaDB 集合名称
    embedding_model :
        用于编码查询的 SentenceTransformer 模型（应与索引时使用同一模型）
    persist_directory : str, optional
        ChromaDB 持久化目录。如果指定，向量数据会保存到磁盘。
        如果不指定（默认），则使用内存模式（适合演示）。
    """

    def __init__(
        self,
        collection_name: str = "latechunk_index",
        embedding_model=None,
        persist_directory: str = None,
    ):
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.collection = None
        self._client = None

        # 内存中的 chunk 索引
        self._child_chunks: dict[str, Chunk] = {}
        self._parent_chunks: dict[str, Chunk] = {}

    # ─────────────────────────────────────────
    # 索引构建
    # ─────────────────────────────────────────

    def build_index(
        self,
        child_chunks: list[Chunk],
        parent_chunks: list[Chunk],
    ) -> None:
        """
        将 child chunk 的 embedding 存入 ChromaDB 向量数据库

        设计要点:
            - 只有 child chunk 入索引（精度优先）
            - parent chunk 存在内存中，通过 parent_chunk_id 关联
            - metadata 中记录 parent_chunk_id 用于回溯
        """
        import chromadb
        from chromadb.config import Settings

        # 初始化 ChromaDB
        if self.persist_directory:
            # 持久化模式：向量数据保存到磁盘
            client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
            logger.info(f"[ChromaDB] 持久化模式: {self.persist_directory}")
        else:
            # 内存模式：适合演示，数据不保存
            client = chromadb.Client(Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ))
            logger.info("[ChromaDB] 内存模式（演示用，数据不持久化）")

        self._client = client

        # 清理已有集合并创建新的
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # 构建内存索引
        self._child_chunks = {c.id: c for c in child_chunks}
        self._parent_chunks = {p.id: p for p in parent_chunks}

        # 批量写入 ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []

        for chunk in child_chunks:
            if chunk.embedding is None:
                continue
            ids.append(chunk.id)
            embeddings.append(chunk.embedding)
            documents.append(chunk.content)
            metadatas.append({
                "parent_doc_id": chunk.parent_doc_id,
                "parent_chunk_id": chunk.parent_chunk_id or "",
                "chunk_level": chunk.chunk_level,
                "start_pos": chunk.start_pos,
                "end_pos": chunk.end_pos,
            })

        if ids:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        logger.info(
            f"[BuildIndex] ChromaDB 索引完成 | "
            f"Child Chunks: {len(ids)} | "
            f"Parent Chunks: {len(parent_chunks)}"
        )

    # ─────────────────────────────────────────
    # 查询检索
    # ─────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        return_parent: bool = True,
    ) -> list[RetrievalResult]:
        """
        Small-to-Big 检索: 用 query 匹配 child chunk，返回 parent chunk 上下文

        Parameters
        ----------
        query : str
            用户查询文本
        top_k : int
            返回的最相关结果数
        return_parent : bool
            是否追溯返回父块上下文

        Returns
        -------
        results : list[RetrievalResult]
        """
        if self.collection is None or self.embedding_model is None:
            raise RuntimeError("请先调用 build_index() 构建索引并设置 embedding_model")

        # 编码查询向量
        start_time = time.time()
        query_embedding = self.embedding_model.encode(
            [query], convert_to_numpy=True
        )[0].tolist()

        # ChromaDB 近邻搜索
        raw_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # 组装结果
        results: list[RetrievalResult] = []
        if raw_results and raw_results["ids"] and raw_results["ids"][0]:
            for i, chunk_id in enumerate(raw_results["ids"][0]):
                # ChromaDB 返回的 distance 在 cosine 模式下 = 1 - similarity
                distance = raw_results["distances"][0][i]
                score = 1.0 - distance

                # 获取完整 chunk 对象
                child = self._child_chunks.get(chunk_id)
                if child is None:
                    continue

                # Small-to-Big: 追溯父块
                parent = None
                if return_parent and child.parent_chunk_id:
                    parent = self._parent_chunks.get(child.parent_chunk_id)

                results.append(RetrievalResult(
                    chunk=child,
                    score=score,
                    parent_chunk=parent,
                    retrieved_by="late_chunking",
                ))

        elapsed_ms = (time.time() - start_time) * 1000
        logger.debug(f"[Retrieve] query='{query[:30]}...' | 耗时={elapsed_ms:.1f}ms | 结果={len(results)}")

        return results

    # ─────────────────────────────────────────
    # 批量检索（用于评估）
    # ─────────────────────────────────────────

    def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 5,
        return_parent: bool = True,
    ) -> list[list[RetrievalResult]]:
        """批量检索，用于评估流水线"""
        all_results = []
        for query in queries:
            results = self.retrieve(query, top_k=top_k, return_parent=return_parent)
            all_results.append(results)
        return all_results

    # ─────────────────────────────────────────
    # 统计信息
    # ─────────────────────────────────────────

    def get_stats(self) -> dict:
        """返回索引统计信息"""
        return {
            "collection_name": self.collection_name,
            "total_child_chunks": len(self._child_chunks),
            "total_parent_chunks": len(self._parent_chunks),
            "chromadb_count": self.collection.count() if self.collection else 0,
        }

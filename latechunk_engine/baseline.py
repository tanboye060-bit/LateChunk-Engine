"""
传统分块基线方法
================
实现两种经典的分块策略作为对照组:
    1. 固定长度分块 (Fixed-Size Chunking)
    2. 固定长度分块 + 重叠 (Fixed-Size with Overlap)

这些方法的核心问题:
    - 每个 chunk 独立编码，token embedding 无法感知全局上下文
    - 机械切分可能打断完整的语义单元
    - 代词指代、主题延续等跨块信息丢失

对比 Late Chunking:
    - Late Chunking 先全局编码再切分，每个 chunk 的 embedding 天然包含全局信息
    - 语义边界切分保持语义完整性
"""

from __future__ import annotations
import logging
from typing import Optional
import numpy as np

from latechunk_engine.models import Document, Chunk, RetrievalResult
from latechunk_engine.utils import clean_text

logger = logging.getLogger(__name__)


class NaiveChunker:
    """
    传统固定长度分块器

    Parameters
    ----------
    chunk_size : int
        每个分块的目标字符数
    overlap : int
        相邻分块的重叠字符数
    """

    def __init__(self, chunk_size: int = 200, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        """
        按固定长度切分文档

        这是最朴素的分块方法——完全不考虑语义，只看字符数。
        """
        content = clean_text(document.content)
        if not content:
            return []

        chunks: list[Chunk] = []
        idx = 0
        pos = 0

        while pos < len(content):
            end = min(pos + self.chunk_size, len(content))

            chunk = Chunk(
                id=f"{document.id}_naive_{idx:04d}",
                content=content[pos:end],
                parent_doc_id=document.id,
                start_pos=pos,
                end_pos=end,
                chunk_level=1,
                metadata={"method": "naive_fixed_size"},
            )
            chunks.append(chunk)

            # 步进 = chunk_size - overlap
            step = self.chunk_size - self.overlap
            pos += step
            idx += 1

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """批量切分文档"""
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class NaiveRetriever:
    """
    基于传统分块的向量检索器（对照组）

    与 LateChunking 的 VectorStoreRetriever 形成对比:
        - 无父子层级，直接检索返回
        - 每个 chunk 独立编码，无全局上下文
    """

    def __init__(
        self,
        collection_name: str = "naive_index",
        embedding_model=None,
    ):
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.collection = None
        self._chunks: dict[str, Chunk] = {}

    def build_index(self, chunks: list[Chunk]) -> None:
        """
        将传统分块的 embedding 存入 ChromaDB
        """
        import chromadb
        from chromadb.config import Settings

        if self.embedding_model is None:
            raise RuntimeError("请先设置 embedding_model")

        # 编码所有 chunk
        logger.info(f"[NaiveRetriever] 正在编码 {len(chunks)} 个 chunks...")
        texts = [c.content for c in chunks]
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        # 赋值 embedding
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb.tolist()

        # 初始化 ChromaDB
        client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True,
        ))
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._chunks = {c.id: c for c in chunks}

        ids = [c.id for c in chunks]
        emb_list = [c.embedding for c in chunks]
        docs = [c.content for c in chunks]
        metas = [
            {"parent_doc_id": c.parent_doc_id, "start_pos": c.start_pos, "end_pos": c.end_pos}
            for c in chunks
        ]

        self.collection.add(
            ids=ids, embeddings=emb_list, documents=docs, metadatas=metas,
        )

        logger.info(f"[NaiveRetriever] 索引完成 | Chunks: {len(chunks)}")

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """传统检索：直接返回匹配的 chunk，无父块回溯"""
        if self.collection is None or self.embedding_model is None:
            raise RuntimeError("请先调用 build_index() 构建索引")

        query_embedding = self.embedding_model.encode(
            [query], convert_to_numpy=True
        )[0].tolist()

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        results = []
        if raw and raw["ids"] and raw["ids"][0]:
            for i, chunk_id in enumerate(raw["ids"][0]):
                distance = raw["distances"][0][i]
                score = 1.0 - distance
                chunk = self._chunks.get(chunk_id)
                if chunk:
                    results.append(RetrievalResult(
                        chunk=chunk,
                        score=score,
                        parent_chunk=None,
                        retrieved_by="naive_fixed_size",
                    ))
        return results

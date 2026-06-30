"""
增量索引管理器
===============
支持新增 PDF 文档的增量索引，无需全量重建整个向量库。

核心机制:
    1. 维护已索引文档的指纹记录（文件哈希）
    2. 新增文档时，只处理未索引的文件
    3. 对新增文档执行 Late Chunking → 追加写入 ChromaDB
    4. BM25 索引同步更新

生产环境价值:
    - 律所每周新增数十份判决书，增量更新避免每次全量重建
    - 索引构建时间从小时级降至分钟级
"""

from __future__ import annotations
import json
import logging
import time
from pathlib import Path
from typing import Optional

from latechunk_engine.models import Document, Chunk
from latechunk_engine.late_chunking_engine import LateChunkingEngine
from latechunk_engine.retriever import VectorStoreRetriever
from latechunk_engine.hybrid_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class IncrementalIndexer:
    """
    增量索引管理器

    维护文档指纹状态，仅对新文档执行索引构建。

    Parameters
    ----------
    engine : LateChunkingEngine
        Late Chunking 引擎实例
    vector_retriever : VectorStoreRetriever
        向量检索器实例
    bm25_retriever : Optional[BM25Retriever]
        BM25 检索器实例（可选，若使用混合检索）
    state_file : str
        索引状态持久化文件路径
    """

    def __init__(
        self,
        engine: LateChunkingEngine,
        vector_retriever: VectorStoreRetriever,
        bm25_retriever: Optional[BM25Retriever] = None,
        state_file: str = ".index_state.json",
    ):
        self.engine = engine
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.state_file = Path(state_file)

        # 已索引文档指纹
        self._indexed_fingerprints: dict[str, dict] = {}
        self._load_state()

    # ─────────────────────────────────────────
    # 状态持久化
    # ─────────────────────────────────────────

    def _load_state(self) -> None:
        """加载索引状态"""
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self._indexed_fingerprints = data.get("fingerprints", {})
                logger.info(
                    f"[IncrementalIndexer] 已加载状态 | 已索引文档: {len(self._indexed_fingerprints)}"
                )
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"[IncrementalIndexer] 状态文件损坏，将重建: {e}")
                self._indexed_fingerprints = {}

    def _save_state(self) -> None:
        """持久化索引状态"""
        state = {
            "fingerprints": self._indexed_fingerprints,
            "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_documents": len(self._indexed_fingerprints),
        }
        self.state_file.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ─────────────────────────────────────────
    # 增量索引核心
    # ─────────────────────────────────────────

    def index_documents(self, documents: list[Document]) -> dict:
        """
        增量索引文档列表

        只处理未索引或已更新（指纹变化）的文档。

        Parameters
        ----------
        documents : list[Document]
            待索引的文档列表

        Returns
        -------
        dict
            索引统计信息 {new_docs, updated_docs, skipped_docs, total_chunks}
        """
        new_docs: list[Document] = []
        updated_docs: list[Document] = []
        skipped_docs: list[Document] = []

        # 检查每个文档的指纹
        for doc in documents:
            fingerprint = self._compute_fingerprint(doc)
            doc_id = doc.id

            if doc_id not in self._indexed_fingerprints:
                # 全新文档
                new_docs.append(doc)
            elif self._indexed_fingerprints[doc_id].get("fingerprint") != fingerprint:
                # 文档已更新
                updated_docs.append(doc)
            else:
                # 未变化，跳过
                skipped_docs.append(doc)

        logger.info(
            f"[IncrementalIndexer] 分析完成 | "
            f"新增: {len(new_docs)}, 更新: {len(updated_docs)}, 跳过: {len(skipped_docs)}"
        )

        # 处理需要索引的文档
        docs_to_process = new_docs + updated_docs
        total_new_chunks = 0

        if docs_to_process:
            start_time = time.time()

            # Late Chunking 处理
            child_chunks, parent_chunks = self.engine.process_documents(docs_to_process)
            total_new_chunks = len(child_chunks)

            # 追加到向量索引
            self._append_to_vector_index(child_chunks, parent_chunks)

            # 追加到 BM25 索引
            if self.bm25_retriever is not None:
                self.bm25_retriever.add_chunks(child_chunks)

            # 更新指纹
            for doc in docs_to_process:
                self._indexed_fingerprints[doc.id] = {
                    "fingerprint": self._compute_fingerprint(doc),
                    "title": doc.title,
                    "char_count": len(doc.content),
                    "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }

            # 持久化状态
            self._save_state()

            elapsed = time.time() - start_time
            logger.info(
                f"[IncrementalIndexer] 索引完成 | "
                f"新增 Chunks: {total_new_chunks} | 耗时: {elapsed:.1f}s"
            )
        else:
            logger.info("[IncrementalIndexer] 所有文档已是最新，无需更新")

        return {
            "new_docs": len(new_docs),
            "updated_docs": len(updated_docs),
            "skipped_docs": len(skipped_docs),
            "total_new_chunks": total_new_chunks,
            "total_indexed": len(self._indexed_fingerprints),
        }

    def _compute_fingerprint(self, doc: Document) -> str:
        """
        计算文档指纹（用于判断是否已更新）

        使用文档内容长度 + 前200字符哈希作为轻量指纹。
        """
        import hashlib
        content_sample = doc.content[:200]
        return hashlib.md5(
            f"{len(doc.content)}_{content_sample}".encode()
        ).hexdigest()

    def _append_to_vector_index(
        self,
        child_chunks: list[Chunk],
        parent_chunks: list[Chunk],
    ) -> None:
        """将新 chunks 追加到 ChromaDB 向量索引"""
        collection = self.vector_retriever.collection
        if collection is None:
            logger.warning("[IncrementalIndexer] ChromaDB collection 不存在，跳过追加")
            return

        # 更新内存索引
        self.vector_retriever._child_chunks.update({c.id: c for c in child_chunks})
        self.vector_retriever._parent_chunks.update({p.id: p for p in parent_chunks})

        # 追加到 ChromaDB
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
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(f"[IncrementalIndexer] ChromaDB 追加 {len(ids)} 个向量")

    # ─────────────────────────────────────────
    # 索引管理
    # ─────────────────────────────────────────

    def get_stats(self) -> dict:
        """返回增量索引统计信息"""
        return {
            "indexed_documents": len(self._indexed_fingerprints),
            "state_file": str(self.state_file),
            "last_update": self._indexed_fingerprints and max(
                (v.get("indexed_at", "") for v in self._indexed_fingerprints.values()),
                default="never",
            ),
            "vector_store": self.vector_retriever.get_stats(),
        }

    def reset(self) -> None:
        """清空索引状态（下次将全量重建）"""
        self._indexed_fingerprints = {}
        if self.state_file.exists():
            self.state_file.unlink()
        logger.info("[IncrementalIndexer] 索引状态已重置")

"""
数据模型定义
============
定义整个 LateChunk Engine 的核心数据结构，包括文档、分块、检索结果和评估指标。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# 文档模型
# ─────────────────────────────────────────────

@dataclass
class Document:
    """原始文档对象，承载未经切分的长文本"""
    id: str
    content: str
    title: str = ""
    metadata: dict = field(default_factory=dict)

    def char_count(self) -> int:
        return len(self.content)


# ─────────────────────────────────────────────
# 分块模型
# ─────────────────────────────────────────────

@dataclass
class Chunk:
    """
    文档分块 —— Late Chunking 的核心产物
    embedding 字段存储经过均值池化 (Mean Pooling) 后的向量表示，
    该向量天然包含全局上下文信息（因为 token embedding 来自整篇文档的编码）。
    """
    id: str
    content: str
    parent_doc_id: str
    start_pos: int                               # 原文字符起始位置
    end_pos: int                                  # 原文字符结束位置
    embedding: Optional[list[float]] = None       # mean-pooled 向量
    chunk_level: int = 1                          # 1=child, 2=parent, 3=grandparent
    parent_chunk_id: Optional[str] = None         # 父块 ID（Small-to-Big 核心）
    token_start: int = 0                          # token 起始位置（全局 token 序列中）
    token_end: int = 0                            # token 结束位置
    metadata: dict = field(default_factory=dict)

    def char_length(self) -> int:
        return self.end_pos - self.start_pos


@dataclass
class ChunkNode:
    """
    分块层级树节点 —— 构建父子文档索引的核心结构
    实现 Small-to-Big 检索：命中 child → 返回 parent 的完整上下文
    """
    chunk: Chunk
    children: list[ChunkNode] = field(default_factory=list)
    parent: Optional[ChunkNode] = None

    def add_child(self, child: ChunkNode) -> None:
        child.parent = self
        self.children.append(child)

    def get_ancestors(self) -> list[Chunk]:
        """向上追溯所有祖先块"""
        ancestors = []
        node = self.parent
        while node is not None:
            ancestors.append(node.chunk)
            node = node.parent
        return ancestors


# ─────────────────────────────────────────────
# 检索结果模型
# ─────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """单次检索返回的结果项"""
    chunk: Chunk
    score: float                                  # 相似度得分
    parent_chunk: Optional[Chunk] = None          # 追溯到的父块
    retrieved_by: str = "late_chunking"           # 检索方法标识

    def __repr__(self) -> str:
        return (f"RetrievalResult(score={self.score:.4f}, "
                f"chunk_id={self.chunk.id}, "
                f"level={self.chunk.chunk_level})")


# ─────────────────────────────────────────────
# 评估指标模型
# ─────────────────────────────────────────────

@dataclass
class EvalMetrics:
    """
    量化评估指标集合
    用于对比 Late Chunking 与传统分块方法的检索性能差异
    """
    method_name: str                              # 方法名称（如 "late_chunking" / "naive_fixed"）
    total_queries: int = 0                        # 总查询数
    top1_recall: float = 0.0                      # Top-1 块级召回率
    top3_recall: float = 0.0                      # Top-3 块级召回率
    top5_recall: float = 0.0                      # Top-5 块级召回率
    top5_parent_recall: float = 0.0               # Top-5 父块级召回率
    avg_retrieval_time_ms: float = 0.0            # 平均检索延迟（毫秒）

    def summary(self) -> str:
        return (
            f"┌─ {self.method_name} 评估报告 ─────────────────────\n"
            f"│ 测试样本数 : {self.total_queries}\n"
            f"│ Top-1 召回 : {self.top1_recall:.2%}\n"
            f"│ Top-3 召回 : {self.top3_recall:.2%}\n"
            f"│ Top-5 召回 : {self.top5_recall:.2%}\n"
            f"│ Top-5 父块 : {self.top5_parent_recall:.2%}\n"
            f"│ 平均延迟   : {self.avg_retrieval_time_ms:.2f} ms\n"
            f"└──────────────────────────────────────────────────"
        )

"""
法律咨询 LangChain 工具定义
============================
将 LateChunk Engine 的检索能力封装为 LangChain Tool，供 Agent 调用。

工具列表:
    1. LegalRetrievalTool  — 法条/判例检索
    2. CaseMatchingTool    — 相似案例匹配
    3. LegalInterpretationTool — 法律术语解释
"""

from __future__ import annotations
import logging
from typing import Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from latechunk_engine.prompt_templates import (
    RETRIEVAL_TOOL_DESCRIPTION,
    CASE_MATCHING_TOOL_DESCRIPTION,
    LEGAL_INTERPRETATION_TOOL_DESCRIPTION,
    format_retrieval_context,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 工具输入 Schema
# ─────────────────────────────────────────────

class RetrievalInput(BaseModel):
    """法条检索工具的输入"""
    query: str = Field(
        description="法律相关的查询文本，例如：'合同违约责任'、'民法典第577条'"
    )


class CaseMatchingInput(BaseModel):
    """案例匹配工具的输入"""
    case_description: str = Field(
        description="案情描述，例如：'房东不退押金'、'公司拖欠工资三个月'"
    )


class InterpretationInput(BaseModel):
    """术语解释工具的输入"""
    term: str = Field(
        description="需要解释的法律术语或条文，例如：'不可抗力'、'善意取得'"
    )


# ─────────────────────────────────────────────
# 工具 1: 法条检索
# ─────────────────────────────────────────────

class LegalRetrievalTool(BaseTool):
    """
    检索法律文书知识库中的法条、判例和合同条款。

    使用 Late Chunking + Small-to-Big 检索策略，
    先精确匹配细粒度文本块，再返回完整上下文。
    """

    name: str = "legal_retrieval"
    description: str = RETRIEVAL_TOOL_DESCRIPTION
    args_schema: Type[BaseModel] = RetrievalInput

    # 运行时注入
    retriever: object = None
    hybrid_retriever: object = None
    top_k: int = 5

    def _run(self, query: str) -> str:
        """执行法条检索"""
        # 优先使用混合检索器
        if self.hybrid_retriever is not None:
            results = self.hybrid_retriever.retrieve(
                query, top_k=self.top_k, return_parent=True
            )
        elif self.retriever is not None:
            results = self.retriever.retrieve(
                query, top_k=self.top_k, return_parent=True
            )
        else:
            return "错误：检索器未初始化"

        if not results:
            return "未检索到与查询相关的法律条文或判例。"

        # 格式化结果
        context = format_retrieval_context(results, max_results=self.top_k)
        return f"检索到 {len(results)} 条相关法律文书内容:\n{context}"

    async def _arun(self, query: str) -> str:
        """异步执行（降级为同步）"""
        return self._run(query)


# ─────────────────────────────────────────────
# 工具 2: 案例匹配
# ─────────────────────────────────────────────

class CaseMatchingTool(BaseTool):
    """
    根据案情描述匹配相似判例。

    在检索时自动过滤文书类型为判决书/裁定书的文档，
    返回相似案例的裁判要点和处理方式。
    """

    name: str = "case_matching"
    description: str = CASE_MATCHING_TOOL_DESCRIPTION
    args_schema: Type[BaseModel] = CaseMatchingInput

    retriever: object = None
    hybrid_retriever: object = None
    top_k: int = 3

    def _run(self, case_description: str) -> str:
        """执行案例匹配"""
        # 扩展查询：添加"判例"、"案例"等关键词提升召回
        enhanced_query = f"{case_description} 判决 裁判 案例"

        if self.hybrid_retriever is not None:
            results = self.hybrid_retriever.retrieve(
                enhanced_query, top_k=self.top_k * 2, return_parent=True
            )
        elif self.retriever is not None:
            results = self.retriever.retrieve(
                enhanced_query, top_k=self.top_k * 2, return_parent=True
            )
        else:
            return "错误：检索器未初始化"

        # 优先返回判决书/裁定书类型的结果
        case_results = []
        other_results = []
        for r in results:
            doc_type = (r.chunk.metadata or {}).get("doc_type", "")
            if doc_type in ("judgment", "ruling", "arbitration"):
                case_results.append(r)
            else:
                other_results.append(r)

        # 案例优先，不足时用其他补充
        final_results = (case_results + other_results)[:self.top_k]

        if not final_results:
            return f"未找到与 '{case_description}' 相关的判例。"

        # 格式化
        output_parts = [f"找到 {len(final_results)} 个相关判例:\n"]
        for i, r in enumerate(final_results, 1):
            content = r.parent_chunk.content if r.parent_chunk else r.chunk.content
            metadata = r.chunk.metadata or {}
            court = metadata.get("court", "未知法院")
            case_num = metadata.get("case_number", "未知案号")

            output_parts.append(
                f"【案例 {i}】{court} {case_num}\n"
                f"相关内容: {content.strip()[:800]}\n"
            )

        return "\n".join(output_parts)

    async def _arun(self, case_description: str) -> str:
        return self._run(case_description)


# ─────────────────────────────────────────────
# 工具 3: 法律术语解释
# ─────────────────────────────────────────────

class LegalInterpretationTool(BaseTool):
    """
    对法律术语和条文进行专业解释。

    先检索知识库中的术语定义和相关法条，
    然后基于检索结果给出专业解释。
    """

    name: str = "legal_interpretation"
    description: str = LEGAL_INTERPRETATION_TOOL_DESCRIPTION
    args_schema: Type[BaseModel] = InterpretationInput

    retriever: object = None
    hybrid_retriever: object = None
    top_k: int = 3

    def _run(self, term: str) -> str:
        """执行术语解释"""
        # 检索相关法条
        enhanced_query = f"{term} 定义 含义 适用"

        if self.hybrid_retriever is not None:
            results = self.hybrid_retriever.retrieve(
                enhanced_query, top_k=self.top_k, return_parent=True
            )
        elif self.retriever is not None:
            results = self.retriever.retrieve(
                enhanced_query, top_k=self.top_k, return_parent=True
            )
        else:
            return "错误：检索器未初始化"

        if not results:
            return (
                f"知识库中未找到关于 '{term}' 的定义。"
                f"建议查阅相关法律词典或咨询专业律师。"
            )

        # 格式化解释
        context = format_retrieval_context(results, max_results=self.top_k)
        return (
            f"关于 '{term}' 的相关法律条文:\n{context}\n"
            f"以上条文可作为理解该术语的法律依据。"
        )

    async def _arun(self, term: str) -> str:
        return self._run(term)


# ─────────────────────────────────────────────
# 工具工厂函数
# ─────────────────────────────────────────────

def create_legal_tools(
    retriever=None,
    hybrid_retriever=None,
    top_k: int = 5,
) -> list[BaseTool]:
    """
    创建法律 Agent 的完整工具集

    Parameters
    ----------
    retriever : VectorStoreRetriever, optional
        向量检索器
    hybrid_retriever : HybridRetriever, optional
        混合检索器（优先使用）
    top_k : int
        每个工具返回的最大结果数

    Returns
    -------
    list[BaseTool]
        3 个法律工具的列表
    """
    return [
        LegalRetrievalTool(
            retriever=retriever,
            hybrid_retriever=hybrid_retriever,
            top_k=top_k,
        ),
        CaseMatchingTool(
            retriever=retriever,
            hybrid_retriever=hybrid_retriever,
            top_k=min(top_k, 3),
        ),
        LegalInterpretationTool(
            retriever=retriever,
            hybrid_retriever=hybrid_retriever,
            top_k=min(top_k, 3),
        ),
    ]

"""
量化评估模块
============
构建测试集并对比 Late Chunking 与传统分块的检索性能

评估维度:
    1. Top-1/3/5 块级召回率: 检索到的 chunk 是否包含正确答案所在 chunk
    2. Top-5 父块级召回率: 检索结果追溯的 parent chunk 是否正确
    3. 检索延迟: 单次查询的平均耗时

测试集生成策略:
    - 从每篇文档的句子中提取关键事实
    - 基于事实模板生成自然语言查询
    - 记录每个查询的 ground truth chunk_id 和 parent_chunk_id
"""

from __future__ import annotations
import logging
import random
import re
import time
from typing import Optional
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from latechunk_engine.models import Chunk, EvalMetrics, RetrievalResult
from latechunk_engine.utils import split_chinese_sentences

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 测试数据定义
# ─────────────────────────────────────────────

@dataclass
class QAPair:
    """一个评估用的问答对"""
    query: str                                     # 查询文本
    ground_truth_chunk_id: str                     # 正确答案所在的 child chunk ID
    ground_truth_parent_id: Optional[str] = None   # 正确答案所在的 parent chunk ID
    ground_truth_doc_id: str = ""                  # 文档 ID
    ground_truth_text: str = ""                    # 正确答案的原文片段


# ─────────────────────────────────────────────
# 查询模板
# ─────────────────────────────────────────────

_QUERY_TEMPLATES = [
    "什么是{}？",
    "请解释{}的含义",
    "{}的核心原理是什么？",
    "{}技术有什么特点？",
    "简述{}的概念",
    "{}是如何工作的？",
    "介绍一下{}技术",
    "什么是{}方法？",
    "{}的定义是什么？",
    "详细说明{}",
]


def _extract_key_terms(sentence: str) -> list[str]:
    """
    从句子中提取关键术语/概念用于生成查询
    简单策略: 提取括号内的术语、书名号中的名称、以及引号中的关键词
    """
    terms = []

    # 提取中文括号内的内容
    bracket_pattern = re.compile(r'[（(]([^）)]{2,30})[）)]')
    terms.extend(bracket_pattern.findall(sentence))

    # 提取书名号内的内容
    book_pattern = re.compile(r'[《「]([^》」]{2,30})[》」]')
    terms.extend(book_pattern.findall(sentence))

    # 提取引号内容
    quote_pattern = re.compile(r'["""]([^""""]{2,30})["""]')
    terms.extend(quote_pattern.findall(sentence))

    # 提取英文术语
    eng_pattern = re.compile(r'([A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+)*)')
    terms.extend(eng_pattern.findall(sentence))

    # 提取"XX是"、"XX通过"等结构中的主语
    subject_pattern = re.compile(r'^([^\s，,。；]{2,15})(?:是|通过|采用|利用|旨在|允许|包括|分为)')
    matches = subject_pattern.findall(sentence)
    terms.extend(matches)

    # 去重并保持顺序
    seen = set()
    unique_terms = []
    for t in terms:
        t = t.strip()
        if t and t not in seen and len(t) >= 2:
            seen.add(t)
            unique_terms.append(t)

    return unique_terms[:3]  # 每句最多 3 个术语


# ─────────────────────────────────────────────
# 测试集生成器
# ─────────────────────────────────────────────

class TestSetGenerator:
    """
    自动化测试集生成器

    从文档集合中生成 500 个 QA 对用于评估
    """

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

    def generate_qa_pairs(
        self,
        child_chunks: list[Chunk],
        documents_content: dict[str, str],
        target_count: int = 500,
    ) -> list[QAPair]:
        """
        从分块结果生成 QA 测试对

        策略:
            1. 遍历每个 child chunk 的内容
            2. 提取关键术语
            3. 用模板生成查询
            4. 记录 ground truth (chunk_id, parent_id)

        Parameters
        ----------
        child_chunks : list[Chunk]
            所有 child chunk
        documents_content : dict[str, str]
            {doc_id: full_content} 映射
        target_count : int
            目标生成数量

        Returns
        -------
        qa_pairs : list[QAPair]
        """
        candidates: list[QAPair] = []

        for chunk in child_chunks:
            content = chunk.content
            terms = _extract_key_terms(content)

            if not terms:
                # 如果没有提取到术语，用句子前 15 个字符
                terms = [content[:15]] if len(content) > 5 else []

            for term in terms:
                template = random.choice(_QUERY_TEMPLATES)
                query = template.format(term)
                candidates.append(QAPair(
                    query=query,
                    ground_truth_chunk_id=chunk.id,
                    ground_truth_parent_id=chunk.parent_chunk_id,
                    ground_truth_doc_id=chunk.parent_doc_id,
                    ground_truth_text=content[:100],
                ))

        # 打乱并截取
        random.shuffle(candidates)

        # 如果候选不足，用补充策略填充
        if len(candidates) < target_count:
            supplement = self._generate_supplement(child_chunks, target_count - len(candidates))
            candidates.extend(supplement)

        qa_pairs = candidates[:target_count]
        logger.info(f"[TestSetGenerator] 生成 {len(qa_pairs)} 个 QA 对")
        return qa_pairs

    def _generate_supplement(self, chunks: list[Chunk], count: int) -> list[QAPair]:
        """
        补充策略: 从 chunk 内容中直接截取关键片段作为查询
        """
        supplement = []
        templates = [
            "关于{}", "请问{}的相关知识", "{}的详细解释",
            "描述一下{}", "{}的作用是什么", "如何理解{}",
        ]

        for _ in range(count * 3):  # 多生成一些，随机挑选
            if not chunks:
                break
            chunk = random.choice(chunks)
            # 从 chunk 中随机截取一段
            text = chunk.content
            if len(text) > 20:
                start = random.randint(0, max(0, len(text) - 20))
                snippet = text[start:start + random.randint(8, 20)]
            else:
                snippet = text[:15]

            template = random.choice(templates)
            query = template.format(snippet)

            supplement.append(QAPair(
                query=query,
                ground_truth_chunk_id=chunk.id,
                ground_truth_parent_id=chunk.parent_chunk_id,
                ground_truth_doc_id=chunk.parent_doc_id,
                ground_truth_text=text[:100],
            ))

        random.shuffle(supplement)
        return supplement[:count]


# ─────────────────────────────────────────────
# 评估器
# ─────────────────────────────────────────────

class Evaluator:
    """
    量化评估器 —— 对比不同分块策略的检索性能
    """

    @staticmethod
    def evaluate_retrieval(
        qa_pairs: list[QAPair],
        retrieve_fn,
        method_name: str,
        top_k: int = 5,
    ) -> EvalMetrics:
        """
        通用评估函数

        Parameters
        ----------
        qa_pairs : list[QAPair]
            测试集
        retrieve_fn : callable(query, top_k) -> list[RetrievalResult]
            检索函数
        method_name : str
            方法名称（用于报告）
        top_k : int
            最大评估的 K 值

        Returns
        -------
        metrics : EvalMetrics
        """
        top1_hits = 0
        top3_hits = 0
        top5_hits = 0
        parent_hits = 0
        total_time = 0.0

        for qa in tqdm(qa_pairs, desc=f"评估 {method_name}", leave=False):
            start = time.time()
            results = retrieve_fn(qa.query, top_k=top_k)
            elapsed = time.time() - start
            total_time += elapsed

            # 提取检索到的 chunk IDs
            retrieved_ids = [r.chunk.id for r in results]
            retrieved_parent_ids = [
                r.parent_chunk.id if r.parent_chunk else r.chunk.parent_chunk_id
                for r in results
            ]

            # 块级召回判定
            gt_id = qa.ground_truth_chunk_id
            if len(retrieved_ids) >= 1 and gt_id == retrieved_ids[0]:
                top1_hits += 1
            if len(retrieved_ids) >= 3 and gt_id in retrieved_ids[:3]:
                top3_hits += 1
            if gt_id in retrieved_ids[:top_k]:
                top5_hits += 1

            # 父块级召回判定
            gt_parent = qa.ground_truth_parent_id
            if gt_parent and gt_parent in retrieved_parent_ids[:top_k]:
                parent_hits += 1
            elif not gt_parent:
                # 无父块的 chunk 视为命中（边界情况）
                if gt_id in retrieved_ids[:top_k]:
                    parent_hits += 1

        n = len(qa_pairs)
        metrics = EvalMetrics(
            method_name=method_name,
            total_queries=n,
            top1_recall=top1_hits / n if n > 0 else 0,
            top3_recall=top3_hits / n if n > 0 else 0,
            top5_recall=top5_hits / n if n > 0 else 0,
            top5_parent_recall=parent_hits / n if n > 0 else 0,
            avg_retrieval_time_ms=(total_time / n * 1000) if n > 0 else 0,
        )

        return metrics

    @staticmethod
    def compare_results(
        late_metrics: EvalMetrics,
        naive_metrics: EvalMetrics,
    ) -> str:
        """
        生成对比报告

        Returns
        -------
        report : str
            格式化的对比分析报告
        """
        top5_improve = (
            (late_metrics.top5_recall - naive_metrics.top5_recall)
            / max(naive_metrics.top5_recall, 0.001) * 100
        )

        sep = "=" * 60
        report = (
            f"\n{sep}\n"
            f"        📊 Late Chunking vs 传统分块 量化对比报告\n"
            f"{sep}\n\n"
            f"  {'指标':<20} {'Late Chunking':>14} {'传统分块':>14} {'提升幅度':>12}\n"
            f"  {'─' * 60}\n"
            f"  {'Top-1 块召回率':<18} {late_metrics.top1_recall:>13.2%} {naive_metrics.top1_recall:>13.2%} "
            f"{(late_metrics.top1_recall - naive_metrics.top1_recall) * 100:>+10.1f}%\n"
            f"  {'Top-3 块召回率':<18} {late_metrics.top3_recall:>13.2%} {naive_metrics.top3_recall:>13.2%} "
            f"{(late_metrics.top3_recall - naive_metrics.top3_recall) * 100:>+10.1f}%\n"
            f"  {'Top-5 块召回率':<18} {late_metrics.top5_recall:>13.2%} {naive_metrics.top5_recall:>13.2%} "
            f"{(late_metrics.top5_recall - naive_metrics.top5_recall) * 100:>+10.1f}%\n"
            f"  {'Top-5 父块召回率':<16} {late_metrics.top5_parent_recall:>13.2%} {'N/A':>14} {'':>12}\n"
            f"  {'平均检索延迟':<18} {late_metrics.avg_retrieval_time_ms:>11.2f}ms {naive_metrics.avg_retrieval_time_ms:>11.2f}ms "
            f"{'':>12}\n"
            f"\n  {'─' * 60}\n"
            f"  Top-5 召回率相对提升: {top5_improve:+.1f}%\n"
            f"  测试样本数: {late_metrics.total_queries}\n"
            f"\n{sep}\n"
        )

        return report

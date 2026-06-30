"""
工具函数集
==========
提供余弦相似度、文本清洗、Token 跨度映射等基础工具。
"""

from __future__ import annotations
import re
import numpy as np
from typing import Optional


def cosine_similarity(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """计算两个向量的余弦相似度"""
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_similarity_batch(
    query: np.ndarray | list[float],
    candidates: np.ndarray | list[list[float]],
) -> np.ndarray:
    """批量计算 query 与候选向量的余弦相似度，返回 ndarray"""
    q = np.asarray(query, dtype=np.float64).reshape(1, -1)
    c = np.asarray(candidates, dtype=np.float64)
    if c.ndim == 1:
        c = c.reshape(1, -1)
    q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    c_norm = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)
    return (q_norm @ c_norm.T).flatten()


def split_chinese_sentences(text: str) -> list[tuple[str, int, int]]:
    """
    中文句子切分 —— 基于标点规则
    返回: [(sentence_text, char_start, char_end), ...]

    切分粒度为"句"，是最小语义单元，后续由 SemanticChunker 合并为 chunk。
    """
    # 匹配中英文句号、问号、感叹号、分号作为句子边界
    pattern = re.compile(r'([。！？；\.\!\?\;])')
    segments = pattern.split(text)

    sentences: list[tuple[str, int, int]] = []
    cursor = 0
    i = 0
    while i < len(segments):
        segment = segments[i]
        # 如果有标点紧跟其后，合并进当前句
        if i + 1 < len(segments) and pattern.fullmatch(segments[i + 1]):
            segment += segments[i + 1]
            i += 2
        else:
            i += 1

        segment = segment.strip()
        if not segment or len(segment) < 2:
            cursor += len(segment)
            continue

        start = text.find(segment, cursor)
        if start == -1:
            start = cursor
        end = start + len(segment)
        sentences.append((segment, start, end))
        cursor = end

    # 若整个文本没有标点，则将整段视为一句
    if not sentences and text.strip():
        sentences.append((text.strip(), 0, len(text)))

    return sentences


def map_char_to_token_span(
    char_start: int,
    char_end: int,
    total_chars: int,
    total_tokens: int,
    offset_mapping: Optional[list[tuple[int, int]]] = None,
) -> tuple[int, int]:
    """
    将字符位置映射到 Token 位置

    Parameters
    ----------
    char_start, char_end : 句子在原文中的字符区间
    total_chars : 原文总字符数
    total_tokens : 原文总 token 数
    offset_mapping : 快速分词器返回的 offset_mapping（可选）

    Returns
    -------
    (token_start, token_end) 在 token 序列中的区间
    """
    if offset_mapping is not None:
        # 精确映射：使用 offset_mapping
        token_start = None
        token_end = None
        for idx, (tok_char_start, tok_char_end) in enumerate(offset_mapping):
            if tok_char_start == 0 and tok_char_end == 0:
                # 特殊 token ([CLS], [SEP] 等)
                continue
            if token_start is None and tok_char_start >= char_start:
                token_start = idx
            if tok_char_end <= char_end and tok_char_end > 0:
                token_end = idx + 1
        if token_start is None:
            token_start = 0
        if token_end is None:
            token_end = total_tokens
        return (token_start, min(token_end, total_tokens))
    else:
        # 近似映射：按字符比例估算
        if total_chars == 0:
            return (0, total_tokens)
        ratio_start = char_start / total_chars
        ratio_end = char_end / total_chars
        token_start = max(0, int(ratio_start * total_tokens))
        token_end = min(total_tokens, max(token_start + 1, int(ratio_end * total_tokens)))
        return (token_start, token_end)


def clean_text(text: str) -> str:
    """基础文本清洗：去除多余空白、统一换行"""
    text = re.sub(r'[\r\n]+', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

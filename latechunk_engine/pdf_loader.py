"""
法律文书解析器 (多格式支持)
=============================
支持解析判决书、裁定书、合同、法规等法律文书，输出标准 Document 对象。
无缝对接现有 LateChunk Engine，零改动底层检索管线。

支持格式:
    - PDF  (PyMuPDF)
    - DOCX (python-docx)
    - TXT  (多编码自动检测)
    - MD   (Markdown)
    - HTML (网页法律文本)

功能特性:
    - 多格式解析，统一输出 Document 对象
    - 自动提取法律元数据（案号、法院、案由、当事人）
    - 支持批量目录扫描（混合格式）
    - 自动识别文书类型
"""

from __future__ import annotations
import os
import re
import logging
import hashlib
from pathlib import Path
from typing import Optional

from latechunk_engine.models import Document

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 文书类型枚举
# ─────────────────────────────────────────────

LEGAL_DOC_TYPES = {
    "judgment": "判决书",
    "ruling": "裁定书",
    "mediation": "调解书",
    "contract": "合同",
    "regulation": "法规",
    "opinion": "法律意见书",
    "arbitration": "仲裁裁决书",
    "unknown": "其他文书",
}


# ─────────────────────────────────────────────
# 元数据提取正则
# ─────────────────────────────────────────────

_CASE_NUMBER_PATTERN = re.compile(
    r'[（(]\s*\d{4}\s*[）)]\s*[A-Za-z\u4e00-\u9fff]+\s*第?\s*\d+\s*号'
    r'|(?:\d{4})[A-Za-z\u4e00-\u9fff]+第?\d+号'
)

_COURT_PATTERN = re.compile(
    r'([\u4e00-\u9fff]{2,20}(?:人民法院|互联网法院|海事法院|铁路运输法院))'
)

_CASE_TYPE_PATTERN = re.compile(
    r'(?:案由[：:]\s*)?([\u4e00-\u9fff]{2,10}(?:纠纷|争议|侵权|合同|婚姻|继承|劳动争议|知识产权))'
)

_PARTY_PATTERN = re.compile(
    r'(?:原告|申请人|上诉人)[：:]\s*([\u4e00-\u9fff]{2,20})'
    r'|(?:被告|被申请人|被上诉人)[：:]\s*([\u4e00-\u9fff]{2,20})'
)

_ARTICLE_PATTERN = re.compile(
    r'第[一二三四五六七八九十百千零\d]+条'
)

_DATE_PATTERN = re.compile(
    r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日'
)


class LegalPDFLoader:
    """
    法律文书解析器（多格式支持）

    将法律文件解析为结构化 Document 对象，携带法律元数据。
    支持格式: PDF, DOCX, TXT, MD, HTML

    使用方式:
        loader = LegalPDFLoader()
        doc = loader.load_single("path/to/judgment.pdf")
        doc = loader.load_single("path/to/contract.docx")
        docs = loader.load_directory("path/to/legal_docs/")
    """

    # 支持的文件格式
    SUPPORTED_FORMATS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".text"}

    # ─────────────────────────────────────────
    # 单文件加载（多格式）
    # ─────────────────────────────────────────

    def load_single(self, file_path: str) -> Document:
        """
        解析单个法律文件（自动识别格式）

        支持: .pdf .docx .txt .md .html .htm
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(f"不支持的文件格式 '{suffix}'，支持: {self.SUPPORTED_FORMATS}")

        # 根据格式提取文本
        if suffix == ".pdf":
            text = self._extract_text_pdf(file_path)
        elif suffix == ".docx":
            text = self._extract_text_docx(file_path)
        elif suffix in (".html", ".htm"):
            text = self._extract_text_html(file_path)
        else:  # .txt, .md, .text
            text = self._extract_text_plain(file_path)

        if not text or len(text.strip()) < 10:
            raise ValueError(f"文件内容为空或无法提取: {file_path}")

        # 提取元数据
        metadata = self._extract_metadata(text, file_path)

        # 生成唯一 ID
        file_hash = hashlib.md5(path.read_bytes()).hexdigest()[:12]
        doc_id = f"legal_{file_hash}"

        return Document(
            id=doc_id,
            content=text,
            title=metadata.get("title", path.stem),
            metadata=metadata,
        )

    # ─────────────────────────────────────────
    # 批量目录加载
    # ─────────────────────────────────────────

    def load_directory(self, dir_path: str, recursive: bool = True) -> list[Document]:
        """
        批量扫描目录下所有支持格式的文件

        支持: .pdf .docx .txt .md .html .htm
        """
        docs: list[Document] = []
        root = Path(dir_path)

        if not root.exists():
            logger.error(f"目录不存在: {dir_path}")
            return docs

        supported_suffixes = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".text"}
        all_files = []
        pattern = "**/*" if recursive else "*"
        for fp in sorted(root.glob(pattern)):
            if fp.is_file() and fp.suffix.lower() in supported_suffixes:
                all_files.append(fp)

        logger.info(f"[LegalDocLoader] 扫描到 {len(all_files)} 个支持格式的文件")

        for fp in all_files:
            try:
                doc = self.load_single(str(fp))
                docs.append(doc)
                logger.info(
                    f"  ✓ {fp.name} → {doc.metadata.get('doc_type_cn', '未知')} | {len(doc.content)}字"
                )
            except Exception as e:
                logger.warning(f"  ✗ {fp.name} 解析失败: {e}")

        logger.info(f"[LegalDocLoader] 成功解析 {len(docs)}/{len(all_files)} 个文件")
        return docs

    # ─────────────────────────────────────────
    # 文本提取
    # ─────────────────────────────────────────

    def _extract_text_pdf(self, pdf_path: str) -> str:
        """
        使用 PyMuPDF 提取 PDF 全文
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "需要安装 PyMuPDF: pip install pymupdf"
            )

        doc = fitz.open(pdf_path)
        pages_text = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text("text")
            if text and text.strip():
                pages_text.append(text.strip())

        doc.close()

        # 合并页面，保留段落分隔
        full_text = "\n\n".join(pages_text)

        # 清理常见噪音
        full_text = self._clean_pdf_noise(full_text)
        return full_text

    def _clean_pdf_noise(self, text: str) -> str:
        """清理 PDF 提取中的常见噪音"""
        # 去除连续空行
        text = re.sub(r'\n{4,}', '\n\n\n', text)
        # 去除孤立页码
        text = re.sub(r'\n\s*\d{1,4}\s*\n', '\n', text)
        # 合并被意外拆行的句子（中文语境）
        text = re.sub(r'([^\n。，！？；])\n([^\n。，！？；])', r'\1\2', text)
        # 清理多余空格
        text = re.sub(r'[ \t]{2,}', ' ', text)
        return text.strip()

    def _extract_text_docx(self, docx_path: str) -> str:
        """提取 DOCX 文档全文"""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("需要安装 python-docx: pip install python-docx")

        doc = DocxDocument(docx_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

    def _extract_text_html(self, html_path: str) -> str:
        """提取 HTML 文件中的正文文本"""
        path = Path(html_path)
        html = self._read_file_auto_encoding(path)
        # 移除脚本和样式
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<br\s*/?>', '\n', html, flags=re.IGNORECASE)
        html = re.sub(r'<p[^>]*>', '\n', html, flags=re.IGNORECASE)
        text = re.sub(r'<[^>]+>', '', html)
        text = re.sub(r'&[a-z]+;', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _extract_text_plain(self, file_path: str) -> str:
        """提取纯文本文件 (TXT/MD)"""
        path = Path(file_path)
        return self._read_file_auto_encoding(path)

    def _read_file_auto_encoding(self, path: Path) -> str:
        """自动编码检测读取文件"""
        for enc in ("utf-8", "gbk", "gb2312", "gb18030", "latin-1"):
            try:
                return path.read_text(encoding=enc)
            except (UnicodeDecodeError, FileNotFoundError):
                continue
        raise ValueError(f"无法以常见编码读取: {path}")

    # ─────────────────────────────────────────
    # 元数据提取
    # ─────────────────────────────────────────

    def _extract_metadata(self, text: str, pdf_path: str) -> dict:
        """
        从文本中提取法律文书结构化元数据

        提取字段:
            - case_number: 案号
            - court: 法院名称
            - case_type: 案由
            - parties: 当事人列表
            - doc_type: 文书类型
            - date: 文书日期
            - articles: 涉及的法条列表
        """
        metadata: dict = {
            "source": pdf_path,
            "source_file": Path(pdf_path).name,
        }

        # 案号
        case_match = _CASE_NUMBER_PATTERN.search(text)
        if case_match:
            metadata["case_number"] = case_match.group(0).strip()

        # 法院
        court_match = _COURT_PATTERN.search(text)
        if court_match:
            metadata["court"] = court_match.group(1)

        # 案由
        case_type_match = _CASE_TYPE_PATTERN.search(text)
        if case_type_match:
            metadata["case_type"] = case_type_match.group(1)

        # 当事人
        parties = []
        for m in _PARTY_PATTERN.finditer(text):
            party = m.group(1) or m.group(2)
            if party and party not in parties:
                parties.append(party)
        if parties:
            metadata["parties"] = parties

        # 文书类型
        doc_type, doc_type_cn = self._detect_doc_type(text)
        metadata["doc_type"] = doc_type
        metadata["doc_type_cn"] = doc_type_cn

        # 日期（取最后一个匹配的日期，通常是裁判日期）
        date_matches = _DATE_PATTERN.findall(text)
        if date_matches:
            last_date = date_matches[-1]
            metadata["date"] = f"{last_date[0]}-{last_date[1].zfill(2)}-{last_date[2].zfill(2)}"

        # 法条引用
        articles = list(set(_ARTICLE_PATTERN.findall(text)))
        if articles:
            metadata["articles_referenced"] = articles[:30]  # 最多保留 30 条

        # 标题推断
        metadata["title"] = self._infer_title(text, pdf_path)

        return metadata

    def _detect_doc_type(self, text: str) -> tuple[str, str]:
        """根据文本特征自动判断文书类型"""
        text_sample = text[:2000]

        if any(kw in text_sample for kw in ["民事判决书", "刑事判决书", "行政判决书"]):
            return "judgment", "判决书"
        if any(kw in text_sample for kw in ["民事裁定书", "刑事裁定书", "执行裁定书"]):
            return "ruling", "裁定书"
        if "调解书" in text_sample:
            return "mediation", "调解书"
        if any(kw in text_sample for kw in ["仲裁裁决", "仲裁委员会"]):
            return "arbitration", "仲裁裁决书"
        if any(kw in text_sample for kw in ["合同编号", "甲方", "乙方", "签订日期"]):
            return "contract", "合同"
        if any(kw in text_sample for kw in ["法律意见书", "法律意见"]):
            return "opinion", "法律意见书"

        # 检查是否为法规（大量"第X条"结构）
        article_count = len(_ARTICLE_PATTERN.findall(text_sample))
        if article_count > 5:
            return "regulation", "法规"

        return "unknown", "其他文书"

    def _infer_title(self, text: str, pdf_path: str) -> str:
        """推断文书标题"""
        # 优先取前几行中较短且包含关键词的行作为标题
        lines = text.split("\n")[:10]
        for line in lines:
            line = line.strip()
            if 4 <= len(line) <= 50 and any(
                kw in line for kw in
                ["判决", "裁定", "合同", "协议", "规定", "条例", "意见", "仲裁", "调解"]
            ):
                return line

        # 回退到文件名
        return Path(pdf_path).stem


# ─────────────────────────────────────────────
# 便捷工厂函数
# ─────────────────────────────────────────────

def load_legal_pdfs(path: str) -> list[Document]:
    """
    便捷函数：自动判断路径是文件还是目录并加载

    Parameters
    ----------
    path : str
        PDF 文件路径或目录路径

    Returns
    -------
    list[Document]
    """
    loader = LegalPDFLoader()
    p = Path(path)

    if p.is_file():
        return [loader.load_single(str(p))]
    elif p.is_dir():
        return loader.load_directory(str(p))
    else:
        raise FileNotFoundError(f"路径不存在: {path}")

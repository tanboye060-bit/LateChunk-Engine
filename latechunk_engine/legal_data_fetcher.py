"""
法律数据获取工具
==================
支持从公开法律数据源获取法律文书，转换为标准 Document 对象入库。

数据源:
    1. 本地 TXT/Markdown 文件导入
    2. URL 网页爬取（如国家法律法规数据库公开页面）
    3. 自定义 JSON/CSV 批量导入

使用方式:
    # 命令行
    python -m latechunk_engine.legal_data_fetcher --url "https://..." --output ./legal_data/
    python -m latechunk_engine.legal_data_fetcher --txt-dir ./raw_texts/ --output ./legal_data/
    python -m latechunk_engine.legal_data_fetcher --json-file data.json --output ./legal_data/

    # Python API
    from latechunk_engine.legal_data_fetcher import LegalDataFetcher
    fetcher = LegalDataFetcher()
    docs = fetcher.from_txt_directory("./raw_texts/")
    docs = fetcher.from_json_file("legal_data.json")
"""

from __future__ import annotations
import json
import logging
import re
import hashlib
from pathlib import Path
from typing import Optional

from latechunk_engine.models import Document

logger = logging.getLogger(__name__)


class LegalDataFetcher:
    """
    法律数据获取工具

    将各种来源的法律文本转换为标准 Document 对象。
    """

    # ─────────────────────────────────────────
    # 从 TXT/Markdown 文件导入
    # ─────────────────────────────────────────

    def from_txt_directory(self, dir_path: str) -> list[Document]:
        """
        从目录批量加载 TXT/Markdown 法律文本

        文件命名规则:
            - {法律名称}.txt → 自动识别为法规
            - {案号}.txt → 自动识别为判决书

        Parameters
        ----------
        dir_path : str
            文本文件目录路径
        """
        docs = []
        root = Path(dir_path)

        if not root.exists():
            logger.error(f"目录不存在: {dir_path}")
            return docs

        for suffix in ("*.txt", "*.md", "*.text"):
            for fp in sorted(root.glob(suffix)):
                try:
                    doc = self._parse_text_file(fp)
                    docs.append(doc)
                    logger.info(f"  ✓ {fp.name} → {doc.title} ({len(doc.content)}字)")
                except Exception as e:
                    logger.warning(f"  ✗ {fp.name}: {e}")

        logger.info(f"[DataFetcher] 从目录加载 {len(docs)} 份文档")
        return docs

    def from_txt_file(self, file_path: str) -> Document:
        """加载单个文本文件"""
        return self._parse_text_file(Path(file_path))

    def _parse_text_file(self, path: Path) -> Document:
        """解析文本文件"""
        content = self._read_file_auto_encoding(path)
        if not content or len(content.strip()) < 10:
            raise ValueError("文件内容为空")

        # 推断元数据
        title, doc_type, topic = self._infer_from_filename(path)

        file_hash = hashlib.md5(path.read_bytes()).hexdigest()[:12]
        return Document(
            id=f"legal_txt_{file_hash}",
            title=title,
            content=content.strip(),
            metadata={
                "doc_type": doc_type,
                "topic": topic,
                "source": str(path),
                "source_file": path.name,
            },
        )

    # ─────────────────────────────────────────
    # 从 JSON 批量导入
    # ─────────────────────────────────────────

    def from_json_file(self, json_path: str) -> list[Document]:
        """
        从 JSON 文件批量导入法律数据

        JSON 格式:
            [
                {
                    "title": "民法典·合同编",
                    "content": "第四百六十九条 ...",
                    "doc_type": "regulation",
                    "topic": "合同"
                },
                ...
            ]
        """
        path = Path(json_path)
        data = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(data, list):
            raise ValueError("JSON 文件应为数组格式")

        docs = []
        for i, item in enumerate(data):
            title = item.get("title", f"文档_{i}")
            content = item.get("content", "")
            if not content:
                continue

            doc_id = item.get("id", f"legal_json_{hashlib.md5(content[:100].encode()).hexdigest()[:12]}")
            docs.append(Document(
                id=doc_id,
                title=title,
                content=content,
                metadata={
                    "doc_type": item.get("doc_type", "unknown"),
                    "topic": item.get("topic", ""),
                    "source": json_path,
                },
            ))

        logger.info(f"[DataFetcher] 从 JSON 加载 {len(docs)} 份文档")
        return docs

    # ─────────────────────────────────────────
    # 从 URL 获取（简易爬取）
    # ─────────────────────────────────────────

    def from_url(self, url: str, title: Optional[str] = None) -> Document:
        """
        从 URL 获取法律文本

        使用 urllib 获取页面内容，提取正文文本。
        适用于静态法律文本页面。

        Parameters
        ----------
        url : str
            法律文本页面 URL
        title : str, optional
            文档标题（可选，自动推断）
        """
        import urllib.request

        logger.info(f"[DataFetcher] 正在获取: {url}")

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "LateChunkEngine/1.0 LegalBot"},
        )

        try:
            resp = urllib.request.urlopen(req, timeout=30)
            html = resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            raise ConnectionError(f"无法获取 URL: {url}, 错误: {e}")

        # 提取正文
        text = self._extract_text_from_html(html)
        if not text or len(text.strip()) < 20:
            raise ValueError("无法从 URL 中提取有效文本")

        # 推断标题
        if not title:
            title_match = re.search(r'<title>(.*?)</title>', html, re.IGNORECASE)
            title = title_match.group(1).strip() if title_match else Path(url).stem

        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        return Document(
            id=f"legal_web_{url_hash}",
            title=title,
            content=text.strip(),
            metadata={
                "doc_type": "regulation",
                "topic": "",
                "source": url,
            },
        )

    def from_urls(self, urls: list[str]) -> list[Document]:
        """批量从 URL 获取"""
        docs = []
        for url in urls:
            try:
                doc = self.from_url(url)
                docs.append(doc)
            except Exception as e:
                logger.warning(f"跳过 {url}: {e}")
        return docs

    # ─────────────────────────────────────────
    # 导出为 PDF 目录可识别的格式
    # ─────────────────────────────────────────

    def save_to_directory(self, docs: list[Document], output_dir: str) -> list[str]:
        """
        将文档保存为文本文件到指定目录

        保存后的文件可被 LegalPDFLoader 或 from_txt_directory() 重新加载。

        Parameters
        ----------
        docs : list[Document]
            文档列表
        output_dir : str
            输出目录
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        saved = []
        for doc in docs:
            # 用 title 作为文件名
            safe_name = re.sub(r'[\\/:*?"<>|]', '_', doc.title)[:80]
            fp = out / f"{safe_name}.txt"
            fp.write_text(doc.content, encoding="utf-8")
            saved.append(str(fp))
            logger.info(f"  保存: {fp.name}")

        logger.info(f"[DataFetcher] 导出 {len(saved)} 份文档到 {output_dir}")
        return saved

    # ─────────────────────────────────────────
    # 内部工具方法
    # ─────────────────────────────────────────

    def _read_file_auto_encoding(self, path: Path) -> str:
        """自动编码检测读取文件"""
        for enc in ("utf-8", "gbk", "gb2312", "gb18030", "latin-1"):
            try:
                return path.read_text(encoding=enc)
            except (UnicodeDecodeError, FileNotFoundError):
                continue
        raise ValueError(f"无法以常见编码读取: {path}")

    def _infer_from_filename(self, path: Path) -> tuple[str, str, str]:
        """从文件名推断文档元数据"""
        name = path.stem

        # 判断文档类型
        doc_type = "regulation"
        if any(kw in name for kw in ["判决", "裁定", "仲裁"]):
            doc_type = "judgment"
        elif any(kw in name for kw in ["合同", "协议"]):
            doc_type = "contract"
        elif any(kw in name for kw in ["意见"]):
            doc_type = "opinion"

        # 推断主题
        topic = ""
        topic_keywords = {
            "合同": "合同", "劳动": "劳动", "婚姻": "婚姻家庭",
            "继承": "继承", "侵权": "侵权", "刑法": "刑法",
            "公司": "公司法", "著作权": "知识产权", "商标": "知识产权",
            "专利": "知识产权", "消费者": "消费者权益", "交通": "交通事故",
            "个人": "个人信息", "诉讼": "诉讼",
        }
        for kw, t in topic_keywords.items():
            if kw in name:
                topic = t
                break

        return name, doc_type, topic

    def _extract_text_from_html(self, html: str) -> str:
        """从 HTML 中提取正文文本"""
        # 移除 script 和 style
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        # 移除 HTML 标签
        text = re.sub(r'<[^>]+>', '\n', html)
        # 清理
        text = re.sub(r'&[a-z]+;', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()


# ─────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="法律数据获取工具")
    parser.add_argument("--txt-dir", type=str, help="TXT 文本目录")
    parser.add_argument("--txt-file", type=str, help="单个 TXT 文件")
    parser.add_argument("--json-file", type=str, help="JSON 数据文件")
    parser.add_argument("--url", type=str, help="法律文本 URL")
    parser.add_argument("--output", type=str, default="./legal_data/", help="输出目录")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    )

    fetcher = LegalDataFetcher()
    docs = []

    if args.txt_dir:
        docs = fetcher.from_txt_directory(args.txt_dir)
    elif args.txt_file:
        docs = [fetcher.from_txt_file(args.txt_file)]
    elif args.json_file:
        docs = fetcher.from_json_file(args.json_file)
    elif args.url:
        docs = [fetcher.from_url(args.url)]
    else:
        print("请指定数据来源: --txt-dir / --txt-file / --json-file / --url")
        return

    if docs:
        saved = fetcher.save_to_directory(docs, args.output)
        print(f"已获取 {len(docs)} 份文档，保存到: {args.output}")
    else:
        print("未获取到任何文档")


if __name__ == "__main__":
    main()

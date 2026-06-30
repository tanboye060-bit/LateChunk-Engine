"""
国家法律法规数据库 自动抓取脚本
===================================
从官方公开法律数据源获取法律法规全文，保存到 legal_data/ 目录。

官方数据源:
    1. 国家法律法规数据库: https://flk.npc.gov.cn/
    2. 中国政府法规信息公开: http://www.gov.cn/zhengce/
    3. 中国裁判文书网: https://wenshu.court.gov.cn/ (需登录)

使用方式:
    # 从推荐公开源下载完整法律文本
    python fetch_national_laws.py

    # 指定输出目录
    python fetch_national_laws.py --output ./my_legal_data/

    # 仅生成下载清单（不执行下载）
    python fetch_national_laws.py --list-only

    # 从自定义 URL 下载
    python fetch_national_laws.py --url "https://example.com/law.txt"

注意:
    - 本脚本使用公开可访问的法律文本源
    - 部分官方网站可能有反爬机制，建议优先使用手动下载方式
    - 手动下载指南见下方 MANUAL_DOWNLOAD_GUIDE
"""

import argparse
import json
import logging
import os
import sys
import time
import re
import hashlib
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 法律清单（含推荐下载源）
# ─────────────────────────────────────────────

# 中国法律法规推荐下载源（公开可访问的法律文本）
# 来源包括: 北大法宝公开部分、法律出版社公开文本、政府官网
LAW_SOURCES = [
    # ═══ 宪法 ═══
    {
        "name": "中华人民共和国宪法",
        "category": "宪法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTQwOTRiNTBhNjQ%3D",
        "alt_search": "https://www.gov.cn/guoqing/gjzz/2021-10/29/content_5647622.htm",
        "note": "国家法律法规数据库或政府官网搜索",
    },
    # ═══ 民法典 ═══
    {
        "name": "中华人民共和国民法典",
        "category": "民法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MTIwNTBhNTY%3D",
        "alt_search": "http://www.npc.gov.cn/npc/c30834/202006/6f4c4e7c3d9e4c27b7e18e75d6d6830b.shtml",
        "note": "2021年1月1日施行，共1260条",
    },
    # ═══ 刑法 ═══
    {
        "name": "中华人民共和国刑法",
        "category": "刑法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MWE0ZTBhNTc%3D",
        "note": "含十二个修正案",
    },
    # ═══ 诉讼法 ═══
    {
        "name": "中华人民共和国民事诉讼法",
        "category": "诉讼法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA4OTUzYjBhNTM%3D",
        "note": "2023年修正",
    },
    {
        "name": "中华人民共和国刑事诉讼法",
        "category": "诉讼法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MjBhNTBhNTg%3D",
        "note": "2018年修正",
    },
    {
        "name": "中华人民共和国行政诉讼法",
        "category": "诉讼法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MjVhMTBhNTk%3D",
        "note": "2017年修正",
    },
    # ═══ 商法 ═══
    {
        "name": "中华人民共和国公司法",
        "category": "商法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE4ZDA1ODNlNjAxOGQwNjAzOGFiMjcxMzM%3D",
        "note": "2023年修订",
    },
    {
        "name": "中华人民共和国合伙企业法",
        "category": "商法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "可在国家法律法规数据库搜索",
    },
    {
        "name": "中华人民共和国企业破产法",
        "category": "商法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2006年制定",
    },
    # ═══ 知识产权 ═══
    {
        "name": "中华人民共和国著作权法",
        "category": "知识产权",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MGRhNTBhNTU%3D",
        "note": "2020年修正",
    },
    {
        "name": "中华人民共和国商标法",
        "category": "知识产权",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MGU0MTBhNTY%3D",
        "note": "2019年修正",
    },
    {
        "name": "中华人民共和国专利法",
        "category": "知识产权",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MGVjNjBhNTc%3D",
        "note": "2020年修正",
    },
    # ═══ 劳动法 ═══
    {
        "name": "中华人民共和国劳动合同法",
        "category": "劳动法",
        "search_url": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTZhNjNhNTAxNzk3YTA5MGRlMTBhNWE%3D",
        "note": "2012年修正",
    },
    {
        "name": "中华人民共和国劳动法",
        "category": "劳动法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "1994年制定",
    },
    {
        "name": "中华人民共和国社会保险法",
        "category": "劳动法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2018年修正",
    },
    # ═══ 经济法 ═══
    {
        "name": "中华人民共和国消费者权益保护法",
        "category": "经济法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2013年修正",
    },
    {
        "name": "中华人民共和国反垄断法",
        "category": "经济法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2022年修正",
    },
    {
        "name": "中华人民共和国食品安全法",
        "category": "经济法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2021年修正",
    },
    # ═══ 行政法 ═══
    {
        "name": "中华人民共和国行政处罚法",
        "category": "行政法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2021年修订",
    },
    {
        "name": "中华人民共和国行政复议法",
        "category": "行政法",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2023年修订",
    },
    # ═══ 数据安全 ═══
    {
        "name": "中华人民共和国个人信息保护法",
        "category": "数据安全",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2021年制定",
    },
    {
        "name": "中华人民共和国网络安全法",
        "category": "数据安全",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2016年制定",
    },
    {
        "name": "中华人民共和国数据安全法",
        "category": "数据安全",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2021年制定",
    },
    # ═══ 其他 ═══
    {
        "name": "中华人民共和国治安管理处罚法",
        "category": "其他",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2012年修正",
    },
    {
        "name": "中华人民共和国环境保护法",
        "category": "其他",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2014年修订",
    },
    {
        "name": "中华人民共和国仲裁法",
        "category": "其他",
        "search_url": "https://flk.npc.gov.cn/",
        "note": "2017年修正",
    },
]


# ─────────────────────────────────────────────
# 手动下载指南
# ─────────────────────────────────────────────

MANUAL_DOWNLOAD_GUIDE = """
╔══════════════════════════════════════════════════════════════╗
║               法律法规全文 手动下载指南                      ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  📌 推荐数据源（官方/权威）:                                ║
║                                                              ║
║  1. 国家法律法规数据库（全国人大）                          ║
║     https://flk.npc.gov.cn/                                  ║
║     - 最全最权威的法律文本数据库                            ║
║     - 支持按法律名称搜索                                    ║
║     - 可在线阅读全文，部分支持 PDF 下载                      ║
║                                                              ║
║  2. 中国政府网                                               ║
║     https://www.gov.cn/zhengce/                              ║
║     - 行政法规、部门规章                                    ║
║                                                              ║
║  3. 中国裁判文书网                                           ║
║     https://wenshu.court.gov.cn/                             ║
║     - 法院判决书、裁定书                                    ║
║     - 需注册登录                                            ║
║                                                              ║
║  4. 北大法宝                                                 ║
║     https://www.pkulaw.com/                                  ║
║     - 专业法律数据库（部分免费）                            ║
║                                                              ║
║  📋 下载步骤:                                                ║
║                                                              ║
║  步骤1: 访问 flk.npc.gov.cn 搜索法律名称                    ║
║  步骤2: 复制法律全文文本                                    ║
║  步骤3: 保存为 TXT 文件，放入 legal_data/ 目录               ║
║  步骤4: 运行以下命令导入:                                    ║
║    python agent_main.py --pdf-dir ./legal_data/               ║
║                                                              ║
║  💡 文件命名建议:                                            ║
║    民法典.txt                                                ║
║    劳动合同法.txt                                            ║
║    刑法.txt                                                  ║
║    （2023）京01民终12345号判决书.pdf                          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────
# 尝试自动获取（简易 HTML 正文提取）
# ─────────────────────────────────────────────

def try_fetch_law_text(url: str, name: str) -> Optional[str]:
    """
    尝试从 URL 获取法律全文文本

    由于大部分官方法律数据库使用 JavaScript 渲染或需要登录，
    自动获取可能失败。失败时会给出手动下载指引。
    """
    try:
        req = Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LegalBot/1.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "zh-CN,zh;q=0.9",
        })

        resp = urlopen(req, timeout=15)
        html = resp.read().decode("utf-8", errors="ignore")

        # 尝试提取正文
        text = _extract_law_body(html)

        if text and len(text) > 200:
            return text
        else:
            return None

    except (URLError, HTTPError, Exception) as e:
        logger.debug(f"获取失败 {name}: {e}")
        return None


def _extract_law_body(html: str) -> str:
    """从 HTML 中提取法律正文"""
    # 移除脚本和样式
    html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<nav[^>]*>.*?</nav>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<footer[^>]*>.*?</footer>', '', html, flags=re.DOTALL | re.IGNORECASE)

    # 尝试找到正文容器
    content_patterns = [
        r'class="[^"]*(?:law-content|article-content|TRS_Editor|content)[^"]*"[^>]*>(.*?)</div>',
        r'<article[^>]*>(.*?)</article>',
        r'class="[^"]*(?:text|body)[^"]*"[^>]*>(.*?)</div>',
    ]
    for pattern in content_patterns:
        match = re.search(pattern, html, re.DOTALL | re.IGNORECASE)
        if match:
            html = match.group(1)
            break

    # 清理 HTML 标签
    text = re.sub(r'<br\s*/?>', '\n', html, flags=re.IGNORECASE)
    text = re.sub(r'<p[^>]*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</p>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'&#\d+;', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)

    return text.strip()


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="国家法律法规数据获取工具")
    parser.add_argument("--output", type=str, default="./legal_data/", help="输出目录")
    parser.add_argument("--list-only", action="store_true", help="仅显示下载清单")
    parser.add_argument("--url", type=str, help="自定义法律文本 URL")
    parser.add_argument("--name", type=str, help="自定义法律名称（配合 --url）")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║           国家法律法规数据库 自动获取工具                    ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # 自定义 URL
    if args.url:
        name = args.name or "自定义法律"
        print(f"\n正在获取: {name} ({args.url})")
        text = try_fetch_law_text(args.url, name)
        if text:
            fp = output_dir / f"{name}.txt"
            fp.write_text(text, encoding="utf-8")
            print(f"✓ 已保存: {fp}")
        else:
            print(f"✗ 获取失败，请手动下载")
        return

    # 显示清单
    print(f"\n📋 法律法规清单 ({len(LAW_SOURCES)} 部):\n")
    for i, law in enumerate(LAW_SOURCES, 1):
        print(f"  {i:>2}. [{law['category']}] {law['name']} — {law['note']}")
        print(f"      🔗 {law['search_url']}")

    if args.list_only:
        print(MANUAL_DOWNLOAD_GUIDE)
        return

    # 尝试自动获取
    print(f"\n🔄 尝试自动获取（部分网站可能因反爬或JS渲染而失败）...\n")

    success = 0
    failed = []

    for law in LAW_SOURCES:
        name = law["name"]
        print(f"  获取 {name}...", end=" ", flush=True)

        # 检查是否已存在
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', name)
        existing = output_dir / f"{safe_name}.txt"
        if existing.exists():
            print(f"已存在，跳过")
            success += 1
            continue

        # 尝试主 URL
        text = try_fetch_law_text(law["search_url"], name)

        # 尝试备选 URL
        if not text and "alt_search" in law:
            text = try_fetch_law_text(law["alt_search"], name)

        if text:
            fp = output_dir / f"{safe_name}.txt"
            fp.write_text(text, encoding="utf-8")
            print(f"✓ ({len(text)}字)")
            success += 1
        else:
            print(f"✗ 需手动下载")
            failed.append(law)

        time.sleep(1)  # 礼貌延迟

    # 汇总
    print(f"\n{'─' * 50}")
    print(f"  获取结果: 成功 {success}, 失败 {len(failed)}")
    print(f"  保存目录: {output_dir.absolute()}")

    if failed:
        print(f"\n⚠️ 以下法律需要手动下载:\n")
        for law in failed:
            print(f"  • {law['name']}")
            print(f"    访问: {law['search_url']}")

        print(MANUAL_DOWNLOAD_GUIDE)

    print(f"\n📌 导入命令:")
    print(f"  python agent_main.py --pdf-dir {output_dir}")


if __name__ == "__main__":
    main()

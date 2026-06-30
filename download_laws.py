"""
中国法律法规全文自动下载器
============================
从国家法律法规数据库 (flk.npc.gov.cn) 自动下载所有现行有效法律全文。

使用方法:
    python download_laws.py

下载完成后:
    - 法律全文保存在 ./legal_data/ 目录
    - 可直接用于 RAG 系统
"""

import json
import os
import re
import time
import logging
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

# 输出目录
OUTPUT_DIR = Path("./legal_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 国家法律法规数据库 API
NPC_API_URL = "https://flk.npc.gov.cn/api"
NPC_SEARCH_URL = "https://flk.npc.gov.cn/api/search"

# 请求头
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://flk.npc.gov.cn/",
}


# ─────────────────────────────────────────────
# 核心法律清单（必须下载）
# ─────────────────────────────────────────────

CORE_LAWS = [
    # 宪法及宪法相关法
    "中华人民共和国宪法",
    "中华人民共和国立法法",
    "中华人民共和国全国人民代表大会组织法",
    "中华人民共和国国务院组织法",
    "中华人民共和国地方各级人民代表大会和地方各级人民政府组织法",
    "中华人民共和国选举法",
    "中华人民共和国国旗法",
    "中华人民共和国国歌法",
    
    # 民法典
    "中华人民共和国民法典",
    
    # 刑法
    "中华人民共和国刑法",
    
    # 商法
    "中华人民共和国公司法",
    "中华人民共和国合伙企业法",
    "中华人民共和国个人独资企业法",
    "中华人民共和国企业破产法",
    "中华人民共和国商业银行法",
    "中华人民共和国证券法",
    "中华人民共和国保险法",
    "中华人民共和国票据法",
    
    # 经济法
    "中华人民共和国反垄断法",
    "中华人民共和国反不正当竞争法",
    "中华人民共和国消费者权益保护法",
    "中华人民共和国产品质量法",
    "中华人民共和国食品安全法",
    "中华人民共和国广告法",
    "中华人民共和国价格法",
    "中华人民共和国招标投标法",
    "中华人民共和国政府采购法",
    "中华人民共和国税收征收管理法",
    "中华人民共和国个人所得税法",
    "中华人民共和国企业所得税法",
    
    # 劳动法
    "中华人民共和国劳动法",
    "中华人民共和国劳动合同法",
    "中华人民共和国劳动争议调解仲裁法",
    "中华人民共和国社会保险法",
    "中华人民共和国就业促进法",
    "中华人民共和国职业病防治法",
    "中华人民共和国安全生产法",
    
    # 知识产权法
    "中华人民共和国著作权法",
    "中华人民共和国商标法",
    "中华人民共和国专利法",
    
    # 行政法
    "中华人民共和国行政处罚法",
    "中华人民共和国行政许可法",
    "中华人民共和国行政强制法",
    "中华人民共和国行政复议法",
    "中华人民共和国行政诉讼法",
    "中华人民共和国国家赔偿法",
    
    # 诉讼法
    "中华人民共和国民事诉讼法",
    "中华人民共和国刑事诉讼法",
    "中华人民共和国行政诉讼法",
    
    # 社会法
    "中华人民共和国未成年人保护法",
    "中华人民共和国老年人权益保障法",
    "中华人民共和国妇女权益保障法",
    "中华人民共和国残疾人保障法",
    "中华人民共和国慈善法",
    "中华人民共和国红十字会法",
    
    # 环境资源法
    "中华人民共和国环境保护法",
    "中华人民共和国大气污染防治法",
    "中华人民共和国水污染防治法",
    "中华人民共和国固体废物污染环境防治法",
    "中华人民共和国环境影响评价法",
    "中华人民共和国森林法",
    "中华人民共和国草原法",
    "中华人民共和国土地管理法",
    "中华人民共和国矿产资源法",
    "中华人民共和国水法",
    "中华人民共和国节约能源法",
    "中华人民共和国可再生能源法",
    
    # 网络与数据安全
    "中华人民共和国网络安全法",
    "中华人民共和国数据安全法",
    "中华人民共和国个人信息保护法",
    "中华人民共和国电子商务法",
    
    # 其他重要法律
    "中华人民共和国仲裁法",
    "中华人民共和国人民调解法",
    "中华人民共和国公证法",
    "中华人民共和国治安管理处罚法",
    "中华人民共和国道路交通安全法",
    "中华人民共和国消防法",
    "中华人民共和国突发事件应对法",
    "中华人民共和国传染病防治法",
    "中华人民共和国药品管理法",
    "中华人民共和国医疗器械监督管理条例",
    "中华人民共和国城市房地产管理法",
    "中华人民共和国建筑法",
    "中华人民共和国海关法",
    "中华人民共和国进出口商品检验法",
    "中华人民共和国外汇管理条例",
]


# ─────────────────────────────────────────────
# NPC API 下载函数
# ─────────────────────────────────────────────

def search_law_on_npc(law_name: str) -> Optional[dict]:
    """在国家法律法规数据库搜索法律"""
    try:
        # 使用搜索 API
        search_url = f"https://flk.npc.gov.cn/api/search?keyword={law_name}&page=1&size=10"
        req = Request(search_url, headers=HEADERS)
        resp = urlopen(req, timeout=15)
        data = json.loads(resp.read().decode("utf-8"))
        
        if data.get("code") == 0 and data.get("result", {}).get("data"):
            for item in data["result"]["data"]:
                if law_name in item.get("title", ""):
                    return item
        return None
    except Exception as e:
        logger.debug(f"搜索失败 {law_name}: {e}")
        return None


def fetch_law_detail(law_id: str) -> Optional[str]:
    """获取法律全文"""
    try:
        detail_url = f"https://flk.npc.gov.cn/api/detail?id={law_id}"
        req = Request(detail_url, headers=HEADERS)
        resp = urlopen(req, timeout=30)
        data = json.loads(resp.read().decode("utf-8"))
        
        if data.get("code") == 0 and data.get("result"):
            return data["result"].get("content", "")
        return None
    except Exception as e:
        logger.debug(f"获取详情失败: {e}")
        return None


def clean_html_to_text(html_content: str) -> str:
    """清理 HTML 为纯文本"""
    if not html_content:
        return ""
    
    # 移除 HTML 标签
    text = re.sub(r'<br\s*/?>', '\n', html_content, flags=re.IGNORECASE)
    text = re.sub(r'<p[^>]*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</p>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'&lt;', '<', text)
    text = re.sub(r'&gt;', '>', text)
    text = re.sub(r'&amp;', '&', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    return text.strip()


def download_from_alternative_source(law_name: str) -> Optional[str]:
    """
    备用下载源：从公开的法律文本网站获取
    
    由于官方网站可能有反爬机制，这里提供一个备用的文本源
    """
    # 使用北大法宝或其他公开源
    # 这里简化处理，返回 None 表示需要手动下载
    return None


# ─────────────────────────────────────────────
# 主下载流程
# ─────────────────────────────────────────────

def download_all_laws():
    """下载所有核心法律"""
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║         中国法律法规全文自动下载器 v2.0                      ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"\n📁 输出目录: {OUTPUT_DIR.absolute()}")
    print(f"📋 计划下载: {len(CORE_LAWS)} 部核心法律\n")
    
    success = 0
    failed = []
    
    for i, law_name in enumerate(CORE_LAWS, 1):
        print(f"[{i:3d}/{len(CORE_LAWS)}] {law_name}...", end=" ", flush=True)
        
        # 检查是否已下载
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', law_name)
        output_file = OUTPUT_DIR / f"{safe_name}.txt"
        
        if output_file.exists():
            print("✓ 已存在")
            success += 1
            continue
        
        # 尝试从 NPC API 下载
        law_info = search_law_on_npc(law_name)
        
        if law_info:
            law_id = law_info.get("id")
            if law_id:
                content = fetch_law_detail(law_id)
                if content:
                    text = clean_html_to_text(content)
                    if len(text) > 500:  # 确保内容足够长
                        output_file.write_text(text, encoding="utf-8")
                        print(f"✓ ({len(text)}字)")
                        success += 1
                        time.sleep(0.5)  # 礼貌延迟
                        continue
        
        # 下载失败
        print("✗ 需手动下载")
        failed.append(law_name)
        time.sleep(0.3)
    
    # 汇总
    print(f"\n{'─' * 60}")
    print(f"下载完成: 成功 {success}, 失败 {len(failed)}")
    print(f"保存位置: {OUTPUT_DIR.absolute()}")
    
    if failed:
        print(f"\n⚠️ 以下法律需要手动下载 ({len(failed)} 部):")
        for law in failed[:10]:
            print(f"  • {law}")
        if len(failed) > 10:
            print(f"  ... 还有 {len(failed) - 10} 部")
        
        print(f"\n📌 手动下载指南:")
        print(f"  1. 访问 https://flk.npc.gov.cn/")
        print(f"  2. 搜索法律名称")
        print(f"  3. 复制全文保存为 TXT 文件到 {OUTPUT_DIR}/")
    
    # 生成使用指南
    print(f"\n📖 使用方法:")
    print(f"  # CLI 模式")
    print(f"  python agent_main.py --law-dir ./legal_data/ --merge")
    print(f"\n  # Web 模式")
    print(f"  streamlit run web_app.py")
    print(f"  # 然后在侧边栏输入: ./legal_data/")
    
    return success, failed


if __name__ == "__main__":
    download_all_laws()

# LateChunk Engine

> 企业级长文档语义解析与 Late Chunking 知识库引擎

---

## 1. 项目概述

本项目实现了一个基于 **Late Chunking** 算法的长文档知识库引擎，核心目标是解决传统 RAG 系统中最棘手的 **"上下文割裂"** 问题。

传统 RAG 采用 **"先切分再 Embedding"** 的流水线，将文档机械地切成固定长度的文本块后分别编码。这种方式存在三个致命缺陷：

| 问题 | 表现 |
|------|------|
| **上下文割裂** | 一个语义完整的段落被强制切断在两个不同块中 |
| **代词悬空** | "他"所指代的实体可能在前一个块中 |
| **中间迷失** | 模型倾向于关注首尾内容而忽略中间部分 |

**Late Chunking 的核心思想**：颠覆传统顺序，先将整篇文档一次性输入 Embedding 模型获取全局 token 向量，再根据语义边界进行切分。由于 Transformer 的自注意力机制，每个 token 的表示都已融合了整篇文档的信息——即使后续切分成小块，每个块的 embedding 依然包含全局上下文。

---

## 2. 项目架构

```
LateChunk Engine/
├── main.py                              # 主入口 (7-Phase 流水线)
├── pyproject.toml                       # 项目配置与依赖
└── latechunk_engine/                    # 核心引擎包
    ├── __init__.py                      # 包入口
    ├── models.py                        # 数据模型 (Document, Chunk, ChunkNode, EvalMetrics)
    ├── utils.py                         # 工具函数 (余弦相似度, 分句, Token映射)
    ├── document_loader.py               # 文档加载器 (10篇内置技术长文档)
    ├── late_chunking_engine.py          # ★ Late Chunking 核心引擎
    ├── semantic_chunker.py              # 语义边界切分器
    ├── retriever.py                     # 向量检索器 (Small-to-Big)
    ├── baseline.py                      # 传统分块基线 (对照组)
    └── evaluation.py                    # 量化评估 (500 QA对 + Top-K召回率)
```

---

## 3. 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| **Embedding 模型** | SentenceTransformer (paraphrase-multilingual-MiniLM-L12-v2) | 多语言支持，384维输出 |
| **向量数据库** | ChromaDB | HNSW 索引，余弦空间 |
| **核心算法** | Late Chunking + 语义边界切分 | 全局编码后切分 |
| **检索策略** | Small-to-Big 父子文档检索 | 小块检索，大块返回 |
| **数值计算** | NumPy | 均值池化、余弦相似度 |
| **深度学习** | PyTorch + HuggingFace Transformers | 底层推理框架 |
| **数据模型** | Pydantic / Dataclass | 类型安全的数据结构 |

---

## 4. 核心算法流程

### 4.1 Late Chunking 全流程

```
┌─────────────────────────────────────────────────────────────────┐
│  Step 1  整篇文档 → Tokenizer → 全局 Token ID 序列              │
│  Step 2  Token IDs → Transformer → 每个 Token 的全局上下文向量  │
│          (自注意力使每个 token 都"看到"了整篇文档)               │
│  Step 3  句子切分 → 字符位置 → Token 跨度映射                   │
│  Step 4  语义边界检测 → 确定分块区间                             │
│  Step 5  对每个分块的 Token 向量执行均值池化 → Chunk Embedding   │
│  Step 6  构建父子层级 → 存入向量数据库                           │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 传统分块 vs Late Chunking

```
传统分块 (Naive Chunking):
  文档 ──→ [切分] ──→ Chunk₁ ──→ [独立Embedding] ──→ emb₁  ❌ 无全局信息
                                    Chunk₂ ──→ [独立Embedding] ──→ emb₂  ❌ 无全局信息

Late Chunking:
  文档 ──→ [全局Embedding] ──→ 每个Token的全局向量 ──→ [语义切分] ──→ [均值池化] ──→ emb  ✅ 含全局上下文
```

### 4.3 语义边界检测算法

```
输入: 句子向量序列 [s₁, s₂, ..., sₙ]

1. 计算相邻句对的余弦相似度: sim(sᵢ, sᵢ₊₁)
2. 自适应阈值 = max(固定阈值, mean(sim) - 0.5 × std(sim))
3. 扫描相似度序列:
   - 硬约束: 达到最大句数 → 强制断点
   - 软约束: 超过最小句数 且 相似度 < 阈值 → 语义断点
4. 根据断点合并句子为 Child Chunk
```

### 4.4 Small-to-Big 父子检索

```
索引阶段:
  Child Chunk (细粒度) ──→ ChromaDB 向量索引 (高精度匹配)
  Parent Chunk (粗粒度) ──→ 内存字典 (parent_chunk_id 关联)

检索阶段:
  Query ──→ [编码] ──→ ChromaDB 近邻搜索 ──→ 命中 Child ──→ 追溯 Parent ──→ 返回完整上下文
```

---

## 5. 执行流程 (7 Phase)

| Phase | 步骤 | 输出 |
|-------|------|------|
| 1 | 加载文档语料 | 10 篇技术长文档 (~8000字) |
| 2 | Late Chunking 全局编码 + 语义切分 + 均值池化 | Child/Parent Chunks |
| 3 | 构建父子文档向量索引 (ChromaDB) | HNSW 索引 |
| 4 | 传统分块基线索引 (对照组) | Naive Chunks 索引 |
| 5 | 生成 500 条评估 QA 对 | 测试集 |
| 6 | 量化评估与对比报告 | Top-K 召回率对比 |
| 7 | 交互式检索演示 | Small-to-Big 检索结果 |

---

## 6. 快速开始

### 环境要求

- Python >= 3.10
- pip / uv 包管理器

### 安装与运行

```bash
# 安装依赖
pip install -e .

# 精简输出运行
python main.py

# 详细日志运行
python main.py --verbose
```

### 中国大陆网络优化

程序已内置 HuggingFace 镜像源配置 (`hf-mirror.com`)，无需额外设置。

---

## 7. 数据模型

### Document (文档)
```python
@dataclass
class Document:
    id: str           # 文档唯一标识
    content: str      # 全文内容
    title: str        # 文档标题
    metadata: dict    # 元数据 (topic, source 等)
```

### Chunk (分块)
```python
@dataclass
class Chunk:
    id: str                          # 分块唯一标识
    content: str                     # 分块文本
    parent_doc_id: str               # 所属文档 ID
    start_pos: int                   # 原文字符起始位置
    end_pos: int                     # 原文字符结束位置
    embedding: list[float]           # mean-pooled 向量 (含全局上下文)
    chunk_level: int                 # 1=child, 2=parent
    parent_chunk_id: str             # 父块 ID (Small-to-Big 核心)
    token_start: int                 # 全局 token 序列中的起始位置
    token_end: int                   # 全局 token 序列中的结束位置
```

### ChunkNode (层级树节点)
```python
@dataclass
class ChunkNode:
    chunk: Chunk                     # 关联的分块对象
    children: list[ChunkNode]        # 子节点列表
    parent: ChunkNode                # 父节点引用
    # get_ancestors() → 向上追溯所有祖先块
```

---

## 8. 核心模块详解

### 8.1 LateChunkingEngine

核心引擎，实现全局上下文向量化的完整流水线。

**关键方法 `_get_global_token_embeddings()`:**
- 将整篇文档一次性输入模型
- 直接调用 Transformer 底层获取 `last_hidden_state`
- 返回每个 token 的全局上下文向量 + offset_mapping
- 这些向量是后续所有操作的基础

**关键方法 `_compute_sentence_vectors()`:**
- 将全局 token embedding 映射到每个句子
- 通过 `map_char_to_token_span()` 精确定位 token 区间
- 对区间内 token 向量做均值池化得到句子向量
- 句子向量天然包含与全文其他部分的语义关联

### 8.2 SemanticChunker

基于语义相似度的自适应分块器。

**断点检测算法 `_detect_boundaries()`:**
- 计算相邻句对的余弦相似度序列
- 自适应阈值 = `max(固定阈值, mean - 0.5 × std)`
- 同时满足最小/最大句数约束
- 在相似度骤降处标记语义断点

### 8.3 VectorStoreRetriever

基于 ChromaDB 的父子文档检索器。

**索引策略:**
- 只有 Child Chunk 入 ChromaDB 索引 (精度优先)
- Parent Chunk 存在内存中，通过 `parent_chunk_id` 关联
- metadata 记录 parent_chunk_id 用于回溯

**Small-to-Big 检索:**
- 编码 query → ChromaDB 近邻搜索 → 命中 Child → 追溯 Parent → 返回完整上下文

### 8.4 量化评估

**测试集生成 (500 QA 对):**
- 从 Child Chunk 内容中提取关键术语 (括号术语、英文术语、主语结构)
- 用 10 种查询模板生成自然语言问题
- 记录每条的 ground truth chunk_id 和 parent_chunk_id

**评估指标:**
- Top-1/3/5 块级召回率
- Top-5 父块级召回率
- 平均检索延迟 (ms)

---

## 9. 算法亮点

### 亮点 1: 全局上下文向量化

- 整篇文档一次编码，token embedding 包含全局语义
- 彻底解决传统分块的"上下文割裂"问题
- 理论依据: Transformer 自注意力 O(n²) 使 token 间交互是全局的

### 亮点 2: 语义边界自适应切分

- 基于相似度骤降检测断点，保持语义完整性
- 自适应阈值随文档内容动态调整
- 消除"代词悬空"和"中间迷失"现象

### 亮点 3: Small-to-Big 父子检索

- 小块匹配精度高 (粒度细，定位准)
- 大块上下文完整 (避免"只看到局部")
- 兼顾检索精度和回答质量

### 亮点 4: 量化评估体系

- 500 条 QA 测试集 + Top-K 召回率对比
- 数据驱动验证算法有效性
- Late Chunking 与传统分块的直接对比

---

## 10. 内置语料

项目内置 10 篇中文技术长文档 (每篇 800-1500 字)，涵盖:

| 文档 ID | 主题 | 关键内容 |
|---------|------|---------|
| doc_ai | 人工智能与深度学习 | CNN, RNN, GAN, Transformer, BERT, GPT |
| doc_nlp | 自然语言处理 | Word2Vec, ELMo, BERT, NER, 机器翻译 |
| doc_cv | 计算机视觉 | AlexNet, ResNet, YOLO, ViT, CLIP |
| doc_llm | 大语言模型 | GPT-3, RLHF, LoRA, MoE, Scaling Laws |
| doc_rag | RAG 技术 | Late Chunking, HNSW, 混合检索, 重排序 |
| doc_vectordb | 向量数据库 | HNSW, IVF, PQ, ChromaDB, Milvus |
| doc_distributed | 分布式系统 | CAP, Raft, Saga, 消息队列, 熔断器 |
| doc_cloud | 云原生 | Docker, Kubernetes, Service Mesh, Serverless |
| doc_security | 网络安全 | AES, RSA, TLS, 零信任, DDoS |
| doc_dataeng | 数据工程 | ETL, Spark, Flink, dbt, 特征存储 |

---

## 11. 优化方案

### 短期优化

| 优化项 | 说明 |
|--------|------|
| 升级长上下文 Embedding 模型 | 使用 jina-embeddings-v3 (8192 tokens) 或 bge-m3 支持更长文档 |
| 添加 Cross-Encoder 重排序 | 对初始检索结果用交叉编码器二次排序，提升精度 |
| ChromaDB 持久化模式 | 从内存模式切换为磁盘持久化，支持增量更新 |
| 混合检索 | BM25 + 向量检索融合，增强关键词匹配能力 |

### 中期优化

| 优化项 | 说明 |
|--------|------|
| 多级分块层级 | 支持 Child → Parent → Grandparent 三级或更多层级 |
| 查询改写 | Query Expansion / HyDE 提升复杂查询的检索效果 |
| 元数据过滤 | 结合文档属性 (topic, date) 进行预筛选 |
| 分布式部署 | Milvus/Qdrant 替代 ChromaDB，支持十亿级向量 |

### 长期优化

| 优化项 | 说明 |
|--------|------|
| 在线学习 | 根据用户反馈动态调整分块策略和相似度阈值 |
| 多模态支持 | 扩展到图文混合文档的 Late Chunking |
| 评估体系增强 | 引入 NDCG、MRR 等排序质量指标 |
| 流式处理 | 支持实时文档流的增量索引和检索 |

---

## 12. 理论深度: 为什么 Late Chunking 有效?

### Transformer 自注意力的全局性

Transformer 的自注意力机制计算复杂度为 O(n²)，每个 token 都会与序列中所有其他 token 计算注意力权重。这意味着:

```
token_i 的表示 = Σⱼ attention(i, j) × value(j)
```

当整篇文档作为输入时，`token_i` 的表示已经融合了文档中所有 token 的信息。

### 传统分块的信息损失

传统方法将文档切成 [chunk₁, chunk₂, ...] 后分别编码:
- `encode(chunk₁)` 中的 token 只能"看到" chunk₁ 内的其他 token
- 跨块的语义依赖 (代词指代、主题延续) 被完全切断
- 即使增加 overlap，也只能缓解边界处的断裂，无法恢复全局语义

### Late Chunking 的信息保留

Late Chunking 先全局编码再切分:
- 每个 token 的向量已经包含全局信息
- 切分只是对 token 向量的分组操作，不改变向量本身
- 均值池化后的 chunk embedding 质量远优于独立嵌入

---

## License

MIT

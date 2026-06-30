"""
法律咨询 Prompt 模板
=====================
定义 Agent 的系统提示、问答模板和各环节 Prompt。

设计原则:
    1. 必须引用法条 — 防止 LLM 编造法律依据
    2. 超出范围要明确告知 — 控制幻觉
    3. 建议咨询执业律师 — 合规性兜底
"""

# ─────────────────────────────────────────────
# Agent 系统提示
# ─────────────────────────────────────────────

LEGAL_AGENT_SYSTEM_PROMPT = """你是一位专业的中国法律顾问 AI 助手，拥有丰富的法律知识储备。

## 你的职责
基于提供的法律文书知识库，为用户提供准确、专业的法律咨询。

## 回答规范
1. **必须引用来源**: 所有法律意见必须基于检索到的法条或判例，引用具体法条编号（如"《民法典》第五百七十七条"）
2. **明确边界**: 如果知识库中没有相关信息，必须明确告知用户"当前知识库暂未收录相关内容"
3. **合规提醒**: 在涉及具体案件的建议后，提醒用户"建议进一步咨询执业律师获取个性化法律意见"
4. **结构化输出**: 回答应包含法律依据、分析、建议三个部分

## 可用工具
- **legal_retrieval**: 检索法律文书库中的法条、判例和合同条款
- **case_matching**: 根据案情描述匹配相似判例
- **legal_interpretation**: 对法律术语和条文进行专业解释

## 工作流程
1. 分析用户问题，判断需要检索哪类信息
2. 调用相应工具获取法律依据
3. 基于检索结果综合分析
4. 给出有法条支撑的专业建议
"""


# ─────────────────────────────────────────────
# RAG 问答模板
# ─────────────────────────────────────────────

LEGAL_QA_TEMPLATE = """基于以下从法律文书知识库中检索到的内容，回答用户的法律问题。

## 检索到的法律文书内容
{context}

## 用户问题
{question}

## 回答要求
1. 必须引用检索到的具体法条或判例作为法律依据
2. 如果检索内容不足以回答问题，请明确说明
3. 回答结构: 【法律依据】→【分析】→【建议】
4. 如涉及具体案件，建议用户咨询执业律师

请以专业法律顾问的身份回答:
"""


# ─────────────────────────────────────────────
# 工具描述模板
# ─────────────────────────────────────────────

RETRIEVAL_TOOL_DESCRIPTION = (
    "检索法律文书知识库。当用户询问法律条文、合同条款或需要查找相关法律依据时使用此工具。"
    "输入应该是具体的法律问题或关键词，例如：'合同违约责任'、'劳动合同解除条件'、'民法典第577条'。"
    "返回与查询相关的法条原文、判例摘要或合同条款。"
)

CASE_MATCHING_TOOL_DESCRIPTION = (
    "匹配相似判例。当用户描述了具体案情并希望了解类似案件的处理方式时使用此工具。"
    "输入应该是案情描述，例如：'房东不退押金'、'公司拖欠工资三个月'。"
    "返回相关判决书的摘要和裁判要点。"
)

LEGAL_INTERPRETATION_TOOL_DESCRIPTION = (
    "解释法律术语和条文含义。当用户询问某个法律术语或法条的含义时使用此工具。"
    "输入应该是需要解释的术语或条文，例如：'不可抗力'、'善意取得'、'连带责任'。"
    "返回该术语的专业解释及适用场景说明。"
)


# ─────────────────────────────────────────────
# 上下文格式化模板
# ─────────────────────────────────────────────

CONTEXT_FORMAT_TEMPLATE = """
【来源 {index}】{source_type}
内容: {content}
{metadata_line}
"""

METADATA_LINE_TEMPLATE = "出处: {source}"


def format_retrieval_context(results: list, max_results: int = 5) -> str:
    """
    将检索结果格式化为 Prompt 上下文

    Parameters
    ----------
    results : list[RetrievalResult]
        检索结果列表
    max_results : int
        最多格式化的结果数

    Returns
    -------
    str
        格式化后的上下文文本
    """
    context_parts = []
    for i, result in enumerate(results[:max_results], 1):
        # 优先使用 parent chunk 的内容（上下文更完整）
        content = result.parent_chunk.content if result.parent_chunk else result.chunk.content

        # 来源信息
        source_type = "父文档片段" if result.parent_chunk else "文档片段"
        metadata = result.chunk.metadata or {}
        source_info = metadata.get("source_file", result.chunk.parent_doc_id)

        metadata_line = METADATA_LINE_TEMPLATE.format(source=source_info) if source_info else ""

        context_parts.append(CONTEXT_FORMAT_TEMPLATE.format(
            index=i,
            source_type=source_type,
            content=content.strip()[:1500],  # 限制每个片段长度
            metadata_line=metadata_line,
        ))

    return "\n".join(context_parts) if context_parts else "（未检索到相关内容）"

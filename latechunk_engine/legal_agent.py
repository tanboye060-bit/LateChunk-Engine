"""
法律咨询 Agent 核心
====================
基于 LangChain 的 ReAct Agent，编排法律工具调用和 LLM 推理。

工作流:
    用户提问 → Agent 推理(LLM)
      → 选择工具(法条检索 / 案例匹配 / 术语解释)
      → 获取检索结果
      → 综合分析 → 生成专业法律建议
"""

from __future__ import annotations
import logging
import time
from typing import Optional

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_react_agent, AgentExecutor

from latechunk_engine.llm_service import LLMService
from latechunk_engine.legal_tools import create_legal_tools
from latechunk_engine.prompt_templates import (
    LEGAL_AGENT_SYSTEM_PROMPT,
    LEGAL_QA_TEMPLATE,
    format_retrieval_context,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# ReAct 提示模板（兼容 create_react_agent）
# ─────────────────────────────────────────────

REACT_PROMPT_TEMPLATE = """{system_prompt}

你可以使用以下工具:
{tools}

工具名称列表: {tool_names}

请按照以下格式思考和回答:

Question: 用户的输入问题
Thought: 我需要思考如何回答这个问题
Action: 要使用的工具名称，必须是 [{tool_names}] 中的一个
Action Input: 工具的输入参数
Observation: 工具返回的结果
... (Thought/Action/Action Input/Observation 可以重复多次)
Thought: 我现在知道了最终答案
Final Answer: 对用户的最终回答

重要规则:
1. 必须先使用工具检索相关信息，再基于检索结果回答
2. Action 的值必须是工具名称，不是工具描述
3. 如果工具返回的结果不足以回答，请明确告知用户
4. Final Answer 中必须引用检索到的法条或判例

Begin!

Question: {input}
Thought: {agent_scratchpad}"""


class LegalAgent:
    """
    法律咨询 Agent

    整合 LLM + 法律检索工具，提供专业法律咨询。

    Parameters
    ----------
    llm_service : LLMService
        LLM 服务实例
    retriever : object, optional
        向量检索器
    hybrid_retriever : object, optional
        混合检索器（优先使用）
    top_k : int
        检索返回的最大结果数
    verbose : bool
        是否输出 Agent 推理过程
    """

    def __init__(
        self,
        llm_service: LLMService,
        retriever=None,
        hybrid_retriever=None,
        top_k: int = 5,
        verbose: bool = False,
    ):
        self.llm_service = llm_service
        self.retriever = retriever
        self.hybrid_retriever = hybrid_retriever
        self.top_k = top_k
        self.verbose = verbose

        # 创建工具集
        self.tools = create_legal_tools(
            retriever=retriever,
            hybrid_retriever=hybrid_retriever,
            top_k=top_k,
        )

        # 创建 Agent
        self._agent_executor = self._build_agent()

    def _build_agent(self) -> AgentExecutor:
        """构建 LangChain AgentExecutor"""
        llm = self.llm_service.get_chat_model()

        # 使用 create_react_agent
        from langchain import hub
        try:
            # 尝试拉取标准 ReAct prompt
            prompt = hub.pull("hwchase17/react")
        except Exception:
            # 回退: 手动构建 prompt
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            prompt = ChatPromptTemplate.from_messages([
                ("system", LEGAL_AGENT_SYSTEM_PROMPT),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

        agent = create_react_agent(
            llm=llm,
            tools=self.tools,
            prompt=prompt,
        )

        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=self.verbose,
            max_iterations=5,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

    # ─────────────────────────────────────────
    # 核心对话方法
    # ─────────────────────────────────────────

    def chat(self, user_question: str) -> str:
        """
        与法律 Agent 对话

        Parameters
        ----------
        user_question : str
            用户的法律问题

        Returns
        -------
        str
            Agent 生成的法律建议
        """
        start_time = time.time()

        try:
            result = self._agent_executor.invoke({
                "input": user_question,
            })
            answer = result.get("output", "抱歉，我暂时无法回答这个问题。")
        except Exception as e:
            logger.error(f"[LegalAgent] Agent 执行异常: {e}")
            # 降级: 直接检索 + LLM 回答
            answer = self._fallback_chat(user_question)

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[LegalAgent] 回答完成 | 耗时={elapsed_ms:.0f}ms")

        return answer

    def chat_with_sources(self, user_question: str) -> dict:
        """
        与法律 Agent 对话，同时返回引用的原始文档

        Parameters
        ----------
        user_question : str
            用户的法律问题

        Returns
        -------
        dict
            {answer: str, sources: list[dict], steps: list[str]}
        """
        start_time = time.time()

        try:
            result = self._agent_executor.invoke({
                "input": user_question,
            })
            answer = result.get("output", "抱歉，我暂时无法回答这个问题。")

            # 提取中间步骤
            steps = []
            intermediate = result.get("intermediate_steps", [])
            for action, observation in intermediate:
                steps.append(f"工具: {action.tool} | 输入: {action.tool_input}")

        except Exception as e:
            logger.error(f"[LegalAgent] Agent 执行异常: {e}")
            answer = self._fallback_chat(user_question)
            steps = ["降级模式: 直接检索 + LLM 回答"]

        elapsed_ms = (time.time() - start_time) * 1000

        return {
            "answer": answer,
            "steps": steps,
            "elapsed_ms": elapsed_ms,
        }

    # ─────────────────────────────────────────
    # 降级对话（Agent 异常时使用）
    # ─────────────────────────────────────────

    def _fallback_chat(self, user_question: str) -> str:
        """
        降级模式: 直接检索 + LLM 回答（不经过 Agent 推理）

        当 Agent 解析出错或工具调用失败时，使用此方法保证基本可用。
        """
        logger.info("[LegalAgent] 进入降级模式")

        # 直接检索
        if self.hybrid_retriever is not None:
            results = self.hybrid_retriever.retrieve(
                user_question, top_k=self.top_k, return_parent=True
            )
        elif self.retriever is not None:
            results = self.retriever.retrieve(
                user_question, top_k=self.top_k, return_parent=True
            )
        else:
            return "抱歉，法律知识库尚未初始化，无法提供咨询。"

        # 格式化上下文
        context = format_retrieval_context(results)

        # 调用 LLM 生成回答
        prompt = LEGAL_QA_TEMPLATE.format(
            context=context,
            question=user_question,
        )

        try:
            answer = self.llm_service.invoke_with_context(
                system_prompt=LEGAL_AGENT_SYSTEM_PROMPT,
                user_message=prompt,
            )
        except Exception as e:
            logger.error(f"[LegalAgent] LLM 调用失败: {e}")
            answer = f"检索到 {len(results)} 条相关内容，但暂时无法生成回答。请查看以下法条原文:\n\n{context}"

        return answer

    # ─────────────────────────────────────────
    # 简单问答（不经过 Agent，直接检索回答）
    # ─────────────────────────────────────────

    def simple_qa(self, question: str) -> str:
        """
        简单问答模式: 检索 → LLM（无工具调用开销）

        适合确定性的法条查询，响应更快。
        """
        return self._fallback_chat(question)

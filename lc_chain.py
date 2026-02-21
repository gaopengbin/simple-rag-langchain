"""
LLM 生成模块 - LangChain LCEL 版本

对比原版：
  原版：手动拼 prompt 字符串 + requests.post 调 Ollama /api/generate
  LangChain版：PromptTemplate | OllamaLLM | StrOutputParser 三段 LCEL 链

LCEL（LangChain Expression Language）的好处：
  1. 声明式：|  管道符连接，可读性强
  2. 可追踪：配合 LangSmith 自动记录每步输入/输出/耗时
  3. 可替换：换模型/换 prompt 只改一处，链结构不变
  4. 可扩展：chain.with_retry() / chain.batch() 开箱即用

LangSmith 追踪配置（在 .env 里设置）：
  LANGCHAIN_TRACING_V2=true
  LANGCHAIN_API_KEY=your_key
  LANGCHAIN_PROJECT=simple-rag-lc
"""

import logging
import os
from typing import Optional

from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaLLM

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
DEFAULT_MODEL = os.environ.get('LLM_MODEL', 'qwen2.5:7b')

# ===== Prompt 模板 =====
# 优先从 LangSmith Hub 拉取（支持版本管理，改 Prompt 无需重启服务）
# Hub 里存的也是带 {context} {query} 占位符的模板，变量填值仍在 invoke() 时进行
# 如果没配置 Hub 或网络不通，自动降级到本地硬编码版本

LANGSMITH_PROMPT_ID = os.environ.get("LANGSMITH_PROMPT_ID", "")  # 例如 "your-name/rag-prompt"

LOCAL_PROMPT = PromptTemplate(
    input_variables=["context", "query"],
    template="""你是一个智能问答助手。请根据提供的文档片段回答用户问题。

以下是检索到的相关文档片段：
{context}

用户问题：{query}

回答要求：
1. 根据上述文档内容作答，在句子末尾用 [片段N] 标注信息来源，例如：苹果是一种水果 [片段1]。
2. 如果多个片段支持同一观点，可以同时标注，例如：[片段1][片段3]。
3. 如果文档中没有相关信息，直接说"根据提供的文档，我无法回答这个问题"，不要编造内容。
4. 回答简洁准确，不要逐字复述文档原文。

回答：""",
)


def _load_prompt() -> PromptTemplate:
    """从 Hub 加载 Prompt，失败则降级到本地版本"""
    if LANGSMITH_PROMPT_ID:
        try:
            prompt = hub.pull(LANGSMITH_PROMPT_ID)
            logger.info(f"[LCEL] 已从 Hub 加载 Prompt: {LANGSMITH_PROMPT_ID}")
            return prompt
        except Exception as e:
            logger.warning(f"[LCEL] Hub 加载失败，降级到本地 Prompt: {e}")
    return LOCAL_PROMPT


def build_rag_chain(model: str = DEFAULT_MODEL):
    """
    构建 RAG 生成链

    链结构：
      {"context": ..., "query": ...}
        → RAG_PROMPT          # 渲染 Prompt 模板
        → OllamaLLM           # 调用 LLM 生成
        → StrOutputParser     # 提取纯文本输出

    当 LANGCHAIN_TRACING_V2=true 时，LangSmith 会自动记录：
      - 每步的输入/输出
      - Token 用量
      - 耗时（可看出 LLM 推理耗时 vs Prompt 渲染耗时）
    """
    # Hub 返回 ChatPromptTemplate → 用 ChatOllama（聊天模型）
    # 本地 LOCAL_PROMPT 是 PromptTemplate → 也兼容 ChatOllama
    llm = ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
    )
    prompt = _load_prompt()
    # LCEL 链：prompt | llm | parser
    chain = prompt | llm | StrOutputParser()
    return chain


def generate_answer(
    query: str,
    contexts: list[str],
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    基于检索上下文生成答案（与原版 llm.py 接口完全相同）

    参数:
        query: 用户问题
        contexts: 检索到的文档片段列表
        model: Ollama 模型名

    返回:
        {"answer": str, "model": str, "error": Optional[str]}
    """
    context_text = "\n\n".join(
        [f"[文档片段 {i + 1}]\n{ctx}" for i, ctx in enumerate(contexts)]
    )

    try:
        chain = build_rag_chain(model=model)

        logger.info(f"[LCEL] 开始生成答案, 模型: {model}, 上下文: {len(contexts)}段")

        # chain.invoke 触发 LCEL 链：Prompt渲染 → LLM推理 → 文本解析
        # 如果开启了 LangSmith，这里会自动产生一条 trace
        answer = chain.invoke({"context": context_text, "query": query})

        logger.info(f"[LCEL] 答案生成完成, 长度: {len(answer)}字符")
        return {"answer": answer, "model": model, "error": None}

    except Exception as e:
        logger.error(f"[LCEL] 生成失败: {e}")
        return {"answer": None, "model": model, "error": str(e)}

"""
Embedder 模块 - LangChain 版本

对比原版：
  原版：自己写 chunk_text（固定窗口）+ requests 调 Ollama /api/embeddings
  LangChain版：RecursiveCharacterTextSplitter + OllamaEmbeddings

核心差异：
  RecursiveCharacterTextSplitter 按 ["\n\n", "\n", "。", " ", ""] 优先级递归切割，
  尽量在自然语义边界断开，而不是硬切到 chunk_size 字符处。
"""

import hashlib
import logging
import os

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

OLLAMA_API = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'nomic-embed-text')


def get_embedding_model() -> OllamaEmbeddings:
    """获取 LangChain OllamaEmbeddings 实例"""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_API,
    )


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    使用 LangChain RecursiveCharacterTextSplitter 分块

    与原版固定窗口分块的区别：
    - 按语义分隔符优先切割（段落 > 换行 > 句号 > 空格）
    - 同样大小的文本，分出的 chunk 语义更完整
    - chunk_overlap 保证相邻 chunk 有重叠，防止语义截断
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", " ", ""],
    )
    chunks = splitter.split_text(text.strip())
    # 过滤过短的 chunk
    chunks = [c for c in chunks if len(c.strip()) >= 20]
    logger.info(f"[LangChain] 文本分块完成: {len(text)}字符 -> {len(chunks)}个chunk")
    return chunks


def embed_text(text: str) -> list[float]:
    """
    生成单条文本的 Embedding（用于查询向量化）

    LangChain OllamaEmbeddings.embed_query 与 embed_documents 内部有区别：
    - embed_query：针对查询优化（某些模型会加 "search_query:" 前缀）
    - embed_documents：针对文档优化（某些模型会加 "search_document:" 前缀）
    """
    model = get_embedding_model()
    return model.embed_query(text)


def embed_batch(
    texts: list[str],
    progress_callback=None,
) -> list[list[float]]:
    """
    批量生成 Embedding（用于文档向量化）

    LangChain embed_documents 内部自动处理 API 并发，
    这里仍然手动分批以支持 Celery 的进度回调。
    """
    model = get_embedding_model()
    batch_size = 50
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        # embed_documents：专为文档向量化设计
        batch_embeddings = model.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)

        if progress_callback:
            progress_callback(min(i + batch_size, len(texts)), len(texts))

    logger.info(f"[LangChain] Embedding 完成: {len(all_embeddings)} 个向量")
    return all_embeddings


def get_text_hash(text: str) -> str:
    """计算文本 MD5，用于缓存 key"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

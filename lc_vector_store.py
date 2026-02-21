"""
向量存储模块 - LangChain 版本

对比原版：
  原版：直接操作 chromadb.PersistentClient + 手动封装 VectorStore 类
  LangChain版：使用 langchain-chroma 的 Chroma 封装，
               search 直接传 query_string（内部自动 embed），无需手动向量化查询

核心差异：
  原版 search：先在外部 embed_text(query) → 再传向量给 Chroma
  LangChain版 search：直接传 query 字符串，Chroma 内部调 OllamaEmbeddings
  两种方式等价，LangChain 版代码更简洁
"""

import logging
import os

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)

# 使用独立的数据目录，与原版互不干扰
PERSIST_DIR = os.environ.get('CHROMA_DATA_DIR', './chroma_data_lc')
COLLECTION_NAME = os.environ.get('CHROMA_COLLECTION', 'documents_lc')
OLLAMA_API = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'nomic-embed-text')

# 模块级单例
_vector_store: Chroma | None = None


def get_lc_vector_store() -> Chroma:
    """获取（或初始化）LangChain Chroma 单例"""
    global _vector_store
    if _vector_store is None:
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_API,
        )
        _vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=PERSIST_DIR,
            collection_metadata={"hnsw:space": "cosine"},  # 余弦相似度，与原版一致
        )
        logger.info(
            f"[LangChain] Chroma 初始化完成, 目录: {PERSIST_DIR}, "
            f"collection: {COLLECTION_NAME}"
        )
    return _vector_store


class VectorStore:
    """
    兼容原版接口的 LangChain Chroma 封装

    对外接口与原版完全相同：
      add_documents(chunks, embeddings, doc_id, filename) -> int
      search(query_embedding, top_k) -> [{text, metadata, score}]
    """

    def __init__(self):
        self.db = get_lc_vector_store()

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        doc_id: str,
        filename: str,
    ) -> int:
        """
        添加文档到向量库（传入预计算的 embeddings）

        直接调用底层 chromadb collection，绕过 LangChain 的自动 embed，
        以保留原版 Celery 任务中的进度回调逻辑。
        """
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "chunk_size": len(chunk),
            }
            for i, chunk in enumerate(chunks)
        ]
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]

        # 分批写入（Chroma 单次 add 上限约 5461 条）
        batch_size = 5000
        for i in range(0, len(chunks), batch_size):
            self.db._collection.add(
                ids=ids[i: i + batch_size],
                embeddings=embeddings[i: i + batch_size],
                documents=chunks[i: i + batch_size],
                metadatas=metadatas[i: i + batch_size],
            )
            logger.info(
                f"[LangChain] 批次写入: {i + 1}~{min(i + batch_size, len(chunks))}/{len(chunks)}"
            )

        logger.info(
            f"[LangChain] 文档已存储: {filename}, {len(chunks)}个chunk, doc_id={doc_id}"
        )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """
        向量检索（传入预计算的查询向量）

        注：LangChain Chroma 也支持直接传 query string（内部自动 embed），
        但 main.py 的接口已经在外部 embed 了 query，所以这里用 vector 接口。
        """
        results = self.db._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.db._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        formatted = []
        if results["ids"] and results["ids"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Chroma cosine distance → similarity：score = 1 - distance
                formatted.append(
                    {
                        "text": doc,
                        "metadata": meta,
                        "score": round(1.0 - dist, 4),
                    }
                )

        return formatted


def get_vector_store() -> VectorStore:
    """兼容 main.py 的工厂函数（与原版同名）"""
    return VectorStore()

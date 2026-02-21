"""
Celery 异步任务 - LangChain 版本

对比原版：
  原版：chunk_text（固定窗口）+ embed_batch（requests 调 Ollama）+ Chroma 原生
  LangChain版：RecursiveCharacterTextSplitter + OllamaEmbeddings + langchain-chroma

架构不变（FastAPI → Celery → Redis → Chroma），只替换核心组件。
"""

import json
import logging
import os
import uuid

import redis

from celery_app import celery_app
from lc_embedder import chunk_text, embed_batch, get_text_hash
from lc_vector_store import get_vector_store

REDIS_HOST = os.environ.get('REDIS_HOST', '127.0.0.1')
REDIS_PORT = int(os.environ.get('REDIS_PORT', '6379'))
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=2, decode_responses=True)

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="simple_rag.process_document")
def process_document(self, text: str, filename: str):
    """
    异步处理文档

    步骤：
      1. 检查 Redis 缓存（同文件 hash 命中则直接返回）
      2. RecursiveCharacterTextSplitter 分块
      3. OllamaEmbeddings 批量向量化（分批，带进度回调）
      4. 存入 LangChain Chroma

    返回格式与原版完全相同：
      {"doc_id", "filename", "chunks_count", "total_chars", "status"}
    """
    try:
        # ===== 缓存检查 =====
        text_hash = get_text_hash(text)
        cache_key = f"doc_process:{text_hash}"
        cached_data = redis_client.get(cache_key)
        if cached_data:
            result = json.loads(cached_data)
            result["status"] = "cached"
            logger.info(f"命中缓存: {filename}, doc_id={result['doc_id']}")
            return result

        doc_id = str(uuid.uuid4())

        # ===== Step 1: 分块（RecursiveCharacterTextSplitter）=====
        self.update_state(
            state="PROCESSING",
            meta={
                "step": "文本分块中 (RecursiveCharacterTextSplitter)...",
                "progress": 10,
                "doc_id": doc_id,
            },
        )
        chunks = chunk_text(text)
        logger.info(f"[LangChain] 分块完成: {filename}, {len(chunks)}个chunk")

        if not chunks:
            raise ValueError("文档分块失败，没有生成任何 chunk")

        # ===== Step 2: Embedding（OllamaEmbeddings，分批进度回调）=====
        self.update_state(
            state="PROCESSING",
            meta={
                "step": f"生成 Embedding 向量 (OllamaEmbeddings, 0/{len(chunks)})",
                "progress": 30,
                "doc_id": doc_id,
            },
        )

        def on_embed_progress(current: int, total: int):
            progress = 30 + int((current / total) * 40)
            self.update_state(
                state="PROCESSING",
                meta={
                    "step": f"生成 Embedding 向量 ({current}/{total})",
                    "progress": progress,
                    "doc_id": doc_id,
                },
            )

        embeddings = embed_batch(chunks, progress_callback=on_embed_progress)
        logger.info(f"[LangChain] Embedding 完成: {len(embeddings)}个向量")

        # ===== Step 3: 存入 LangChain Chroma =====
        self.update_state(
            state="PROCESSING",
            meta={"step": "存储到向量数据库 (LangChain Chroma)...", "progress": 75, "doc_id": doc_id},
        )
        store = get_vector_store()
        count = store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
            doc_id=doc_id,
            filename=filename,
        )
        logger.info(f"[LangChain] 文档处理完成: {filename}, doc_id={doc_id}, {count}个chunk")

        # ===== 缓存结果（7天）=====
        result = {
            "doc_id": doc_id,
            "filename": filename,
            "chunks_count": count,
            "total_chars": len(text),
            "status": "success",
        }
        redis_client.setex(cache_key, 86400 * 7, json.dumps(result))
        logger.info(f"结果已缓存: {cache_key}")

        return result

    except Exception as e:
        logger.error(f"文档处理失败: {filename}, 错误: {str(e)}")
        raise self.retry(exc=e, countdown=2 ** self.request.retries * 10)

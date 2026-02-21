"""
FastAPI 主应用 - LangChain 版本

接口与原版完全相同（前端无需改动）：
  POST /documents       上传文档
  GET  /task/{task_id}  查询任务进度
  GET  /search          向量检索 + 可选 LLM 生成
  GET  /               首页
  GET  /api             API 信息

内部区别：
  embedder  → lc_embedder  (OllamaEmbeddings)
  vector_store → lc_vector_store (LangChain Chroma)
  llm       → lc_chain     (LCEL chain)
"""

import json
import logging
import os

from dotenv import load_dotenv
load_dotenv()  # 加载 .env，使 LANGCHAIN_TRACING_V2 / LANGCHAIN_API_KEY 生效

import redis
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from celery_app import celery_app
from lc_chain import generate_answer
from lc_embedder import embed_text, get_text_hash
from lc_vector_store import get_vector_store
from tasks import process_document

REDIS_HOST = os.environ.get('REDIS_HOST', '127.0.0.1')
REDIS_PORT = int(os.environ.get('REDIS_PORT', '6379'))
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=5, decode_responses=True)  # db5，原版用db2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Simple RAG API (LangChain版)",
    description="LangChain + LangSmith 版 RAG 知识库系统，接口与原版完全兼容",
    version="2.0.0",
)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===== 接口1: 首页 =====
@app.get("/")
def home():
    static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(static_file):
        return FileResponse(static_file)
    return {
        "name": "Simple RAG API (LangChain版)",
        "version": "2.0.0",
        "engine": "LangChain + LangSmith",
        "endpoints": {
            "docs": "/docs",
            "upload": "POST /documents",
            "task_status": "GET /task/{task_id}",
            "search": "GET /search?query=xxx&top_k=5",
        },
    }


# ===== 接口1b: API信息 =====
@app.get("/api")
def api_info():
    return {
        "name": "Simple RAG API (LangChain版)",
        "version": "2.0.0",
        "engine": "LangChain + LangSmith",
        "endpoints": {
            "docs": "/docs",
            "upload": "POST /documents",
            "task_status": "GET /task/{task_id}",
            "search": "GET /search?query=xxx&top_k=5",
        },
    }


# ===== 接口2: 上传文档 =====
@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档（支持 .txt / .md）

    内部流程（LangChain版）：
      验证 → 读取 → 缓存检查 → 提交 Celery
      Celery内：RecursiveCharacterTextSplitter → OllamaEmbeddings → LangChain Chroma
    """
    try:
        # 验证文件类型
        allowed = [".txt", ".md"]
        ext = "." + file.filename.split(".")[-1].lower()
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"仅支持: {', '.join(allowed)}")

        content = await file.read()
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="文件编码错误，请使用 UTF-8")

        if len(text.strip()) < 10:
            raise HTTPException(status_code=400, detail="文件内容太短，至少需要10个字符")

        logger.info(f"接收文档: {file.filename}, 大小: {len(text)}字符")

        # 缓存检查（命中则直接返回，不提交 Celery）
        text_hash = get_text_hash(text)
        cache_key = f"doc_process:{text_hash}"
        cached_data = redis_client.get(cache_key)
        if cached_data:
            result = json.loads(cached_data)
            result["status"] = "cached"
            logger.info(f"命中缓存: {file.filename}, doc_id={result['doc_id']}")
            return {
                "status": "cached",
                "message": "文档已处理过（缓存命中）",
                "result": result,
                "filename": file.filename,
                "size": len(text),
            }

        # 提交 Celery 异步任务
        task = process_document.delay(text, file.filename)
        logger.info(f"任务已提交: task_id={task.id}, filename={file.filename}")

        return {
            "status": "processing",
            "message": "文档已提交处理",
            "task_id": task.id,
            "filename": file.filename,
            "size": len(text),
            "check_status_url": f"/task/{task.id}",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传文档失败: {e}")
        raise HTTPException(status_code=500, detail=f"服务器错误: {str(e)}")


# ===== 接口3: 查询任务状态 =====
@app.get("/task/{task_id}")
def get_task_status(task_id: str):
    """查询 Celery 任务状态和进度（响应格式与原版完全相同）"""
    try:
        task = celery_app.AsyncResult(task_id)
        response = {"task_id": task_id, "state": task.state}

        if task.state == "PENDING":
            response["message"] = "任务等待中..."
            response["progress"] = 0
        elif task.state == "PROCESSING":
            info = task.info or {}
            response["progress"] = info.get("progress", 0)
            response["step"] = info.get("step", "处理中...")
            response["message"] = info.get("step", "处理中...")
        elif task.state == "SUCCESS":
            response["progress"] = 100
            response["message"] = "处理完成"
            response["result"] = task.result
        elif task.state == "FAILURE":
            response["progress"] = 0
            response["message"] = "处理失败"
            response["error"] = str(task.info)
        else:
            response["message"] = f"未知状态: {task.state}"

        return response

    except Exception as e:
        logger.error(f"查询任务状态失败: {e}")
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")


# ===== 接口4: 搜索查询 =====
@app.get("/search")
def search(
    query: str,
    top_k: int = 5,
    generate: bool = False,
    model: str = "qwen2.5:7b",
):
    """
    向量检索查询

    内部流程（LangChain版）：
      embed_text(query) [OllamaEmbeddings.embed_query]
      → LangChain Chroma 向量检索
      → (可选) LCEL chain 生成答案 [PromptTemplate | OllamaLLM | StrOutputParser]

    响应格式与原版完全相同：
      results[].text, filename, chunk_index, similarity, doc_id
    """
    try:
        if not query or len(query.strip()) < 2:
            raise HTTPException(status_code=400, detail="查询内容至少需要2个字符")

        logger.info(f"收到查询: {query}, top_k={top_k}, generate={generate}")

        # 生成查询向量（OllamaEmbeddings.embed_query）
        query_vector = embed_text(query)
        logger.info(f"查询向量生成完成: {len(query_vector)}维")

        # LangChain Chroma 向量检索
        store = get_vector_store()
        results = store.search(query_embedding=query_vector, top_k=top_k)
        logger.info(f"检索完成: 返回{len(results)}条结果")

        # 格式化结果（与原版字段名完全相同）
        formatted_results = []
        contexts = []
        for r in results:
            formatted_results.append(
                {
                    "text": r["text"],
                    "filename": r["metadata"]["filename"],
                    "chunk_index": r["metadata"]["chunk_index"],
                    "similarity": r["score"],
                    "doc_id": r["metadata"]["doc_id"],
                }
            )
            contexts.append(r["text"])

        response = {
            "query": query,
            "top_k": top_k,
            "result_count": len(formatted_results),
            "results": formatted_results,
        }

        # 可选：LCEL chain 生成答案
        if generate and contexts:
            logger.info(f"[LCEL] 开始生成答案，上下文: {len(contexts)}段, 模型: {model}")
            llm_result = generate_answer(query, contexts, model=model)
            response["answer"] = llm_result.get("answer")
            response["model"] = llm_result.get("model")
            response["generation_error"] = llm_result.get("error")

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"搜索失败: {e}")
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # 使用 8001 端口，与原版（8000）并行运行互不干扰
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)

# ==========================
# Simple RAG LC Backend Dockerfile
# ==========================
FROM python:3.11-slim

WORKDIR /app

# 系统依赖（chromadb 编译需要）
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY celery_app.py .
COPY tasks.py .
COPY main.py .
COPY lc_embedder.py .
COPY lc_vector_store.py .
COPY lc_chain.py .

# Chroma 持久化目录
RUN mkdir -p /app/chroma_data_lc

# 环境变量默认值（适配 Docker 网络）
ENV REDIS_HOST=redis
ENV REDIS_PORT=6379
ENV OLLAMA_HOST=http://host.docker.internal:11434
ENV EMBEDDING_MODEL=nomic-embed-text
ENV LLM_MODEL=qwen2.5:7b
ENV CHROMA_DATA_DIR=/app/chroma_data_lc
ENV CHROMA_COLLECTION=documents_lc

# LangSmith（运行时由 docker-compose env_file 注入）
ENV LANGCHAIN_TRACING_V2=false

EXPOSE 8001

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]

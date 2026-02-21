# Simple RAG - LangChain + LangSmith 版本

> 与原版（`Simple_RAG/`）接口完全兼容，前端无需改动。
> 端口改为 **8001**，可与原版并行运行对比。

---

## 与原版的核心差异

| 模块 | 原版 | LangChain 版 | 差异说明 |
|------|------|-------------|---------|
| 文本分块 | 固定窗口（自己实现） | `RecursiveCharacterTextSplitter` | 按语义分隔符递归切割，断点更自然 |
| Embedding | `requests` 调 Ollama `/api/embeddings` | `OllamaEmbeddings` | LangChain 封装，自动区分 query/document 向量化 |
| 向量存储 | `chromadb` 原生 API | `langchain-chroma` 封装 | 接口更统一，便于切换其他向量库（Milvus/Pinecone 等） |
| LLM 调用 | `requests` 调 Ollama `/api/generate` | **LCEL chain**：`PromptTemplate \| OllamaLLM \| StrOutputParser` | 声明式管道，可替换任意模型 |
| 可观测性 | 只有日志 | **LangSmith** 全链路追踪 | 记录每次 Prompt/输出/Token/耗时 |
| 架构 | FastAPI + Celery + Redis + Chroma | 完全相同 | 核心工程架构不变 |

---

## 快速启动

### 1. 安装依赖

```bash
python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

### 2. 配置 LangSmith（可选但推荐）

```bash
# 复制配置文件
copy .env.example .env

# 编辑 .env，填入 LangSmith API Key
# 去 https://smith.langchain.com 注册（免费）获取
```

### 3. 启动服务

```bash
# 双击运行
start_all.bat

# 或手动分开启动：
# 终端1：Celery
celery -A celery_app worker --loglevel=info --pool=solo --without-mingle --without-gossip

# 终端2：FastAPI
python main.py
```

- 后端 API：http://localhost:8001
- API 文档：http://localhost:8001/docs

### 4. 连接前端

前端项目（`simple-rag-frontend/`）需要把 API 地址改为 `8001`：

```typescript
// src/api.ts 或类似文件，找到 baseURL 改一下
const API_BASE = 'http://localhost:8001'
```

---

## LangSmith 追踪效果

配置好 `.env` 后，每次调用 LCEL chain（`/search?generate=true`）都会在 LangSmith 产生一条 trace，可以看到：

- **完整 Prompt**：渲染后的最终输入，方便调试 Prompt 模板
- **LLM 输出**：每次生成的原始输出
- **Token 用量**：input tokens / output tokens
- **耗时分解**：Prompt 渲染耗时 vs LLM 推理耗时

访问：https://smith.langchain.com/projects → `simple-rag-lc`

---

## LCEL 链结构说明

```python
# lc_chain.py 核心代码

prompt = PromptTemplate(...)           # 1. 定义 Prompt 模板

llm = OllamaLLM(model=model, ...)     # 2. 定义 LLM

chain = prompt | llm | StrOutputParser()  # 3. 用 | 管道符连接

answer = chain.invoke({                # 4. 传入变量，触发整条链
    "context": context_text,
    "query": query,
})
```

`|` 管道符的每一步都是一个 `Runnable`，LangSmith 对每步单独计时和记录。

---

## 文件结构

```
Simple_RAG_LC/
├── main.py             # FastAPI，与原版接口完全兼容（端口 8001）
├── tasks.py            # Celery 任务，使用 LangChain 组件
├── lc_embedder.py      # RecursiveCharacterTextSplitter + OllamaEmbeddings
├── lc_vector_store.py  # LangChain Chroma 封装
├── lc_chain.py         # LCEL 链（PromptTemplate | OllamaLLM | StrOutputParser）
├── celery_app.py       # Celery 配置（与原版相同）
├── requirements.txt    # 依赖（新增 langchain 相关包）
├── .env.example        # 配置模板（含 LangSmith 配置）
└── start_all.bat       # 一键启动
```

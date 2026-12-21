# SupportMind | 企业智能售后助手

面向消费电子产品的 AI 应用开发求职项目。当前是 **Day 1：单轮知识库问答基线**，不是已完成的企业级生产系统。

用户输入扩展坞或充电器故障问题 → 系统检索示例产品知识 → 大模型根据证据回答 → 前端展示回答与候选证据。后续迭代混合检索、Agent 工单工具、效果评估及部署。

> 示例知识库中的 X7 扩展坞、C65 充电器、售后规则均为虚构，不代表任何真实品牌。

## 01 / 第一次运行（Windows PowerShell）

建议 Python 3.11、Node.js 20 或 22。先在两个独立终端启动后端与前端。无需先申请 API Key；默认的 `demo` 模式用于检查接口和界面，**不是大模型 RAG**。

**终端 A — 后端**

```powershell
cd 'E:\项目\SupportMind\backend'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

如果 `py -3.11` 不可用，先用 `python --version` 确认自己安装的 Python 版本，再用 `python -m venv .venv`。如果已有 `.env`，不要再次覆盖；保留配置。

打开 http://127.0.0.1:8000/docs ，看到 Swagger 即可测试 API。

**终端 B — Vue 3 前端**

```powershell
cd 'E:\项目\SupportMind\frontend'
npm install
npm run dev
```

打开 http://127.0.0.1:5173 ，点击「X7 扩展坞」问题，按「检索并回答」。期望看到检索片段、来源编号和耗时。Vite 开发服务器将 `/api` 代理到后端 8000 端口，不需要额外配置 CORS。

## 02 / 切换真实模型与 Milvus

先准备一个**可访问的 Milvus Standalone 实例**（已有环境直接复用；不要把 Milvus Lite 当作 Windows 本地服务）。用既有的 Milvus 客户端验证连接，确保服务能访问 19530 端口。没有 Milvus 时，可以按 [Milvus 官方文档](https://milvus.io/docs) 安装 Standalone（Docker）或使用兼容的云服务。

然后修改 `backend/.env`：

```dotenv
RAG_MODE=milvus
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=你的聊天模型密钥
LLM_MODEL=qwen-plus
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=你的向量模型密钥
EMBEDDING_MODEL=text-embedding-v3
MILVUS_URI=http://localhost:19530
MILVUS_TOKEN=
```

上面以兼容 OpenAI 接口的 Qwen 模型服务和 Embedding 服务为示例，具体模型名、可用权限、服务区域和 URL 以你的服务商控制台为准。若使用 DeepSeek 等没有 Embedding 接口的模型服务，聊天和 Embedding 应分别配置。Milvus 有认证时填写 Token。不要把真实密钥写入 README 或发到 GitHub；`.gitignore` 已排除 `.env`。

停止后端（Ctrl+C），重新运行 `uvicorn` 命令。在 `milvus` 模式下，启动时加载 Markdown 文档，按标题和段落分块；首次根据 Embedding 模型与文档内容创建 Milvus collection（向量维度由实际向量长度决定），随后复用对应索引。修改文档或 Embedding 模型会创建新的 collection，旧 collection 不会自动删除。

若后端无法启动，优先排查：

- `MILVUS_URI` 与 Token 是否正确，Milvus 服务是否就绪。
- 两个 API Key、模型名、API Base URL 是否正确，Embedding 模型是否有权限。
- 终端里是否出现依赖版本、网络或模型调用问题。

不要为了掩盖错误而自动退回 demo。真实模式失败应当明确修复。

## 03 / API 验收

| 方法 | 路径 | 功能 |
|---|---|---|
| GET | `/api/health` | 系统状态、运行模式、片段数 |
| GET | `/api/documents` | 示例文档名称、片段统计 |
| POST | `/api/chat` | 单轮问答与检索证据 |

在 Swagger 的 `POST /api/chat` 输入：

```json
{"question":"X7 USB-C 扩展坞连接显示器没有画面，怎么解决？","top_k":3}
```

响应字段：`answer`（答案）、`sources`（候选文档片段，含编号、文件名、文本与得分）、`mode`（demo/milvus）、`latency_ms`（后端处理耗时）。注意得分表示检索相似度，不是概率或正确率；候选证据也不一定全部被生成模型引用。

**测试命令**（另一个终端，位于 backend）：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖健康检查/文档列表、检索与引用、空检索结果、非法输入。测试强制使用本地 demo，不消耗模型 API Token。真实 Milvus + LLM 需要根据上文配置后另行手动验收。

**当前验证状态：** 已创建 Day 1 源码、配置和测试，并完成静态检查。此会话的命令执行环境仍在下载，尚未实际安装依赖、运行 pytest 或执行前端构建；真实模式也尚未连接用户的模型与 Milvus。请以本地运行结果为准，不将本版本标为测试已通过。

**前端构建检查**（frontend）：

```powershell
npm run build
```

## 04 / 代码地图

```text
SupportMind/
├─ backend/
│  ├─ app/
│  │  ├─ config.py        # .env 读取、参数校验
│  │  ├─ knowledge.py     # 分块；demo 词面检索；真实 Milvus 向量检索
│  │  ├─ rag.py           # Prompt、候选证据格式化、LLM 调用
│  │  └─ main.py          # FastAPI 路由、应用生命周期
│  ├─ data/               # 3 份虚构产品及售后 Markdown 文档
│  ├─ tests/test_api.py   # Day 1 离线 API 测试
│  ├─ .env.example
│  └─ requirements.txt
├─ frontend/
│  ├─ src/App.vue         # Vue 页面、请求状态与证据展示
│  ├─ src/style.css
│  ├─ src/main.js
│  ├─ vite.config.js
│  └─ package.json
├─ .gitignore
├─ 五天开发任务.md
└─ README.md
```

真实模式的数据流：

```text
启动：Markdown -> Chunk -> Embedding -> Milvus
请求：Vue -> FastAPI -> 问题 Embedding -> Milvus Top-K
                      -> 证据组装 + Prompt -> Chat LLM
                      -> 答案和候选引用 -> Vue
```

当前实现有意不包含上传动态知识库、会话历史、SSE、工单、用户鉴权和评估面板。先验证这个最小闭环，再继续开发，避免把功能数量当作项目质量。

下一步：阅读 [五天开发任务.md](五天开发任务.md)，完成 Day 1 的真实模式验收，再开始 Day 2 的检索优化。

# SupportMind · 企业智能售后助手

面向消费电子产品的 AI 应用开发实践项目。结合知识库检索、结构化业务数据与可审批的 Agent，将产品咨询、故障排查、售后工单申请串联为完整的用户流程。

> 独立开发的本机演示项目；产品型号、规格、FAQ 和联系信息均为虚构示例，不代表任何真实品牌。系统未实现身份认证与生产级权限隔离，不应公开部署。

## 1. 核心功能

- **知识库问答：** Markdown 章节分块、BGE-M3 向量化、Milvus 检索、回答引用与证据展示；支持 Dense 和 Hybrid 策略切换。
- **检索优化：** 中文 bigram + BM25、加权 RRF（Dense 0.7 / BM25 0.3）；保留等权方案用于实验对照。
- **智能售后 Agent：** LangChain `create_agent()` + Middleware，自动选择知识库检索、产品查询、工单查询与创建工具。
- **人工审批：** 多轮会话、HITL 暂停与恢复，明确批准后才能写入 MySQL；一次性审批 ID、服务端锁、唯一请求键与数据库事务防止同一批准重复写入。
- **效果评估：** 标注问答集、检索 Hit@K / Recall@K / MRR@K、生成回答与证据核对、真实响应耗时及聊天模型 Token 记录。

## 2. 技术栈与架构

| 层级 | 技术 |
|---|---|
| 前端 | Vue 3、Vite、JavaScript |
| 后端 | Python 3.12、FastAPI、Pydantic、Uvicorn |
| AI | LangChain、OpenAI 兼容聊天/Embedding API、Tool Calling、Middleware |
| 检索 | BGE-M3、Milvus、BM25、RRF |
| 业务数据库 | MySQL 8.x、PyMySQL、参数化 SQL、事务 |
| 工程 | Pytest、Git、Python 依赖锁文件、npm 锁文件、单端口本机启动 |

```mermaid
graph TD
    V[Vue 3 工作台] --> F[FastAPI]
    F --> R[RAGService]
    F --> A[AgentSessionService]
    R --> H[Dense / Weighted Hybrid]
    A --> L[LangChain Agent + Middleware]
    L --> H
    H --> M[(Milvus 向量库)]
    H --> B[BM25 内存索引]
    R --> C[LLM]
    L --> C
    L --> T[产品 / 工单查询]
    L --> P[人工确认]
    T --> D[(MySQL)]
    P --> D
```

RAG 检索器实现统一的 `Retriever` 协议，避免生成逻辑与具体检索算法耦合。Agent 复用已初始化的 Hybrid 检索器，而不是为每次工具调用重新建库。

## 3. 实测效果

开发集 14 题（12 题有答案），留出集 6 题（5 题有答案）；18 个知识片段。无答案问题不计入检索指标。

| 策略 | 开发集 Hit@3 | 开发集 Recall@3 | 开发集 MRR@3 | 留出集 MRR@3 |
|---|---:|---:|---:|---:|
| Dense | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 等权 RRF | 1.0000 | 1.0000 | 0.9028 | 0.9000 |
| 加权 RRF (0.7/0.3) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

采用开发集调权后冻结参数，留出集 MRR@3 相比等权方案提高至 1.0；与 Dense 并列，未观察到相对 Dense 的提升。具体退化案例、两路原始排名及实验限制见 [检索评估记录](backend/evaluation/analysis_dev.md)。

生成阶段实测（加权 Hybrid、6 道留出题）：

| 指标 | 结果 |
|---|---:|
| 请求成功 | 6/6 |
| 可回答题包含引用 | 5/5 |
| 答案出现无效引用编号 | 0/6 |
| 核心答案正确（AI 辅助逐题核对） | 5/5 |
| 严格证据忠实（AI 辅助逐题二元核对） | 4/6 |
| 无答案问题正确拒答 | 1/1 |
| P50 / P95 端到端延迟 | 3.379 s / 5.771 s |
| 聊天模型总 Token | 4,607 |

详见 [生成评估记录](backend/evaluation/analysis_answers.md) 与 [原始实验结果](backend/evaluation/results/)。以上均来自小型人工构造数据集，不是生产准确率、并发性能或独立人工专家评估，Token 不包含 Embedding 调用。

## 4. 本地运行

### 环境

- Windows x64（开发验证 Python 3.12.10）；Node.js 20 或 22；Git。
- 已启动的 MySQL 8.0/8.4（本机 3306）和 Milvus Standalone（本机 19530）。数据库安装方式可参考官方 [MySQL 文档](https://dev.mysql.com/doc/refman/8.4/en/) 与 [Milvus 文档](https://milvus.io/docs)。
- 真实 RAG 需要一个支持 OpenAI 兼容 Chat Completions 的聊天模型服务，以及一个兼容 Embedding 服务；两者可以来自不同服务商。

### 4.1 Python 依赖与配置（首次环境）

在项目根目录打开 PowerShell：

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r backend\requirements.lock.txt
if (-not (Test-Path backend\.env)) { Copy-Item backend\.env.example backend\.env }
```

`requirements.lock.txt` 根据已安装 Windows / Python 3.12 环境解析并锁定完整项目依赖；其他 Python 或操作系统使用 `backend/requirements.txt` 重新解析。锁定文件不是跨平台 wheel 安装保证。已有环境不必重新创建虚拟环境。

编辑 `backend/.env`，按实际账户填写以下配置（仅为示例）：

```dotenv
RAG_MODE=milvus
TOP_K=3
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=你的聊天模型密钥
LLM_MODEL=deepseek-v4-flash
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_API_KEY=你的Embedding密钥
EMBEDDING_MODEL=Pro/BAAI/bge-m3
MILVUS_URI=http://localhost:19530
MILVUS_TOKEN=
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=supportmind
MYSQL_USER=supportmind_app
MYSQL_PASSWORD=你设置的项目账号密码
```

模型名称和服务权限以账户控制台为准，聊天与 Embedding 密钥可不同。DeepSeek 官方兼容接口在 Agent 工具调用模式下关闭 thinking，以兼容多轮工具消息。真实 Key、密码只保留在本地 `.env`，不提交 Git。也可设置 `RAG_MODE=demo` 进行无模型调用的词面检索演示，demo 不支持 Web Agent。

### 4.2 MySQL 业务库初始化

在 Navicat 管理员查询窗口执行 [backend/sql/bootstrap.sql](backend/sql/bootstrap.sql) 的建库语句，并按文件注释创建本机专用项目账号、授予该业务库 `SELECT、INSERT、UPDATE、CREATE、REFERENCES` 权限。将账号及密码写入 `.env`；已有账户只需补足缺失权限，不必重新创建。勿保存包含真实密码的 SQL 脚本。

随后运行（使用上一步 PowerShell 中的 `$py`，或已激活虚拟环境的 `python`）：

```powershell
cd backend
& $py -m app.database
& $py -m app.tickets
cd ..
```

初始化会创建 `products` 和 `tickets` 表，并写入五个示例产品。重复初始化不会重复插入同型号数据，也不会删除历史工单。真实模式首次启动会向量化知识片段并创建 Milvus collection；语料和模型不变时复用对应集合。

### 4.3 前端构建与单端口运行（推荐演示）

```powershell
cd frontend
npm ci
npm run build
cd ..
.\scripts\start.ps1
```

浏览器访问 **http://127.0.0.1:8000/**（Swagger：`http://127.0.0.1:8000/docs`）。FastAPI 在注册 API 后挂载 `frontend/dist`，无需启动 Vite，也无需额外 CORS。`start.ps1` 自动选择根目录或 backend 中的虚拟环境，检查配置信息与构建目录；MySQL 与 Milvus 需提前启动。

若 PowerShell 不允许执行脚本，可手动启动：

```powershell
cd backend
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 4.4 开发模式（前后端热更新）

后端终端在 `backend` 目录（已激活虚拟环境）：

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

前端另开终端，在 `frontend` 目录：

```powershell
npm ci
npm run dev
```

浏览器访问 `http://127.0.0.1:5173`。Vite 将 `/api` 转发到 FastAPI 8000 端口。

## 5. 功能演示与验收

1. 「知识库咨询」询问“我的 X7 扩展坞连接显示器后无画面”，切换 Dense / Hybrid 对照证据。
2. 「Agent 售后助手」询问“X7 和 X7 Pro 的 PD 输入上限分别是多少”，观察 `query_product` 返回 100W 与 140W。
3. 输入“普通 E3 怎样重新配对”，观察 `search_knowledge` 的原文证据。再输入“还是连不上”，验证多轮对话。
4. 输入“请为 X7 创建测试工单，故障显示器黑屏，已尝试更换 HDMI 线，测试联系方式 demo@example.com”。待审批时在 Navicat 查看尚未新增工单；点确认后记录 MySQL 返回的工单编号。另试取消，确认没有额外记录。
5. 点击实际工单编号旁的查询按钮，查看真实状态。已创建工单重启后端后仍保存在 MySQL。

接口概览：

| 方法 | 路径 | 功能 |
|---|---|---|
| GET | `/api/health` | 运行模式、片段数 |
| GET | `/api/documents` | 知识库目录 |
| POST | `/api/chat` | 单轮 RAG，指定 `retrieval_strategy`（dense/hybrid）与 Top-K |
| POST | `/api/agent/chat` | Agent 多轮对话，使用可选 `session_id` |
| POST | `/api/agent/approve` | 按 `session_id`、`approval_id`、`decision` 恢复审批 |

## 6. 测试与复现实验

在已激活虚拟环境的 backend 目录：

```powershell
python -m pytest -v
python -m app.evaluate --split dev --top-k 3
python -m app.evaluate --split holdout --top-k 3
python -m app.evaluate_answers --split holdout --strategy hybrid --top-k 3
```

- Pytest 使用 demo、模拟模型或数据库连接，无需真实模型密钥。覆盖检索、指标、API、MySQL 参数化操作、HITL、一次性审批和会话状态等。
- 检索对照每题只执行一次共享 Dense 候选检索，不调用聊天模型。`--dense-weight` 可在开发集测试其他权重，确定后再运行留出集。
- 生成评估会调用真实模型，保存答案、引用检查、延迟、Token 及待核对 CSV；不自动宣称回答准确率。
- 前端构建：在 frontend 执行 `npm run build`。

## 7. 代码目录

```text
SupportMind/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 路由、生命周期与静态前端
│   │   ├── config.py            # 环境变量与配置
│   │   ├── models.py            # 统一聊天模型构建
│   │   ├── knowledge.py         # 文档处理、Dense 检索
│   │   ├── bm25.py              # 词面检索
│   │   ├── hybrid.py            # 加权 RRF
│   │   ├── rag.py               # 问答、来源、性能记录
│   │   ├── database.py          # MySQL 产品数据
│   │   ├── tickets.py           # 工单校验、查询、事务及幂等创建
│   │   ├── agent_tools.py       # 知识库与业务工具
│   │   ├── agent.py             # LangChain Agent + Middleware
│   │   ├── agent_service.py     # 会话、审批、真实工具结果
│   │   ├── evaluate.py          # 检索评估
│   │   └── evaluate_answers.py  # 生成评估
│   ├── data/                    # 虚构知识库
│   ├── evaluation/              # 标注集、原始指标与分析报告
│   ├── sql/bootstrap.sql        # 业务库初始化说明
│   ├── tests/                   # 自动化测试
│   ├── .env.example
│   ├── requirements.txt
│   └── requirements.lock.txt
├── frontend/
│   ├── src/App.vue              # RAG 页面和导航
│   ├── src/AgentPanel.vue       # Agent 对话、审批与工具证据
│   ├── src/style.css
│   ├── package.json
│   └── package-lock.json
├── scripts/start.ps1            # 单端口本地启动
├── docs/五天开发记录.md
└── README.md
```

## 8. 工程边界与交付状态

- 会话和审批 checkpoint 仅保存在当前服务进程内，30 分钟有效、本机最多 50 个会话。重启会话丢失，但已写入的工单保持持久化；不支持多 Worker 或公开部署。
- 数据库写入只允许预定义工具、参数校验及明确人工审批，不向模型开放任意 SQL。一次性审批 ID 防重复恢复；数据库唯一请求键防止同一工具调用的重复插入。并非跨不同请求的通用业务去重系统。
- 模型输出和检索证据不等于已验证事实。尚未实现用户鉴权、持久化 checkpoint、并发压测、动态知识上传及生产监控。
- 开发者已在 Windows 跑通真实 RAG、检索对照、MySQL Tool Calling、Agent 网页工单流程，并确认整合阶段的全量测试及前端构建通过。整理后的本机单端口部署已由开发者成功启动。新增静态部署、生成评估及统一模型构建相关回归测试仍需最终全量重跑；不将静态检查误记为新版本全量通过。

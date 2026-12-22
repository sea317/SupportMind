# SupportMind | 企业智能售后助手

面向消费电子产品的 AI 应用开发求职项目。当前为 **Day 3 阶段：RAG + LangChain Agent + MySQL 工单审批**，仅供本机教学演示，非生产系统。

知识库咨询支持 Dense 与加权 Hybrid 检索、回答及引用；Agent 工作台支持多轮消息、知识库工具、产品与工单查询、经用户明确批准的工单创建。开发集与留出集检索对照结果已保存。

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
{"question":"X7 USB-C 扩展坞连接显示器没有画面，怎么解决？","top_k":3,"retrieval_strategy":"hybrid"}
```

`retrieval_strategy` 允许 `dense`（默认）或 `hybrid`。真实模式下可在网页下拉框切换两种策略，Hybrid 默认每路召回至少 10 个候选，再用加权 RRF（常数 60，Dense 0.7 / BM25 0.3）融合取最终 Top-K。网页和 API 均使用 `app/hybrid.py` 中的默认 Dense 权重。demo 模式仅支持原有本地词面检索，不能使用 Hybrid。

响应字段：`answer`（答案）、`sources`（候选文档片段，含编号、文件名、文本与得分）、`mode`（demo/milvus）、`retrieval_strategy`（实际执行：demo/dense/hybrid）、`latency_ms`（后端处理耗时）。Dense 得分是余弦相似度，Hybrid 得分是 RRF 排名融合分数，两者不能直接比较，更不代表回答正确率；候选证据也不一定全部被生成模型引用。

**测试命令**（另一个终端，位于 backend）：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖健康检查/文档列表、检索与引用、空检索、非法输入、BM25、RRF 和 API 策略切换。测试使用 demo 或模拟真实检索与生成客户端，不消耗模型 API Token。真实 Milvus + LLM 仍需手动联调。

可单独运行 BM25 观察排名（不访问网络）：

```powershell
python -m app.bm25 "E3 耳机单次续航多久？"
```

**当前验证状态：** Day 1 真实 RAG 网页已通过开发者本地联调；Day 2 加权 RRF 的开发集、留出集真实对照均已完成，详见 `backend/evaluation/analysis_dev.md`，开发者确认当时全量测试通过。Day 3 MySQL 产品查询及 LangChain Agent 只读工具调用已实测成功；开发者确认新版 Agent 网页全部功能正常。最新全量 pytest 和前端构建结果待确认。

**前端构建检查**（frontend）：

```powershell
npm run build
```

## 04 / 检索效果评估

知识库包含 X7、X7 Pro、E3、E3 Pro 等相似型号。`backend/evaluation/questions.json` 包含 20 条手工构建的带相关片段标注的问题，分为开发集（dev）14 条和留出集（holdout）6 条，其中 3 条无答案问题单独用于拒答测试。

在 backend 目录、已激活 Python 虚拟环境并配置真实 Milvus 与 Embedding 服务时执行：

```powershell
python -m app.evaluate --split dev --top-k 3
```

每题仅执行一次真实 Dense 候选查询（消耗 Embedding 调用，不使用聊天模型），对照三种方案：`dense`（取共享结果前 K）、`hybrid_equal`（旧版等权 RRF，权重 1/1）、`hybrid_weighted`（默认 0.7/0.3 加权 RRF，与网页一致）。使用同一组 Dense/BM25 候选，输出 Hit@K、Recall@K、MRR@K、平均检索耗时及两路原始排名与逐题结果，并保存到 `backend/evaluation/results/`。耗时包含共有的候选查询，两个 Hybrid 分别额外计入 BM25 与自己的 RRF；不等于网页端到端响应时间。无答案问题不计入检索指标。

可用 `--dense-weight 0.8` 在开发集上测试其他权重（BM25 权重自动为 0.2），仅影响本次评估，不修改网页默认配置。初次等权实验真实记录见 `backend/evaluation/analysis_dev.md`。调参仅使用 dev，确定策略和权重后再执行 `python -m app.evaluate --split holdout --top-k 3`（必要时传入已选权重）观察留出集结果。不要预设混合检索一定更好。

## 05 / MySQL 与只读 Tool Calling 教学实验

使用 MySQL 8.0/8.4 和 PyMySQL 保存结构化产品、后续工单数据；Milvus 仍负责知识库向量检索。

1. 在 Navicat 使用管理员连接运行 `backend/sql/bootstrap.sql` 中的建库语句，并按注释创建一个本机专用账户、授权 `supportmind.*`（使用自行设置的密码）；不要保存或提交包含真实密码的 SQL 文本。
2. 在 PyCharm 已激活虚拟环境的 backend 目录执行 `python -m pip install -r requirements.txt`。MySQL 8.x 默认认证需支持 RSA，依赖使用 `PyMySQL[rsa]`。
3. 在原有 `backend/.env` **追加** `MYSQL_HOST=127.0.0.1`、`MYSQL_PORT=3306`、`MYSQL_DATABASE=supportmind`、`MYSQL_USER=你的项目账户`、`MYSQL_PASSWORD=你的本地密码`，不要用模板覆盖原先模型和 Milvus 配置。
4. 执行 `python -m app.database`，创建 products 表并幂等写入 5 个虚构产品。刷新 Navicat 查看数据。
5. 执行 `python -m app.tool_demo "X7 Pro 扩展坞的 PD 输入功率上限是多少瓦？"`。观察模型返回 `tool_calls`、Python 查询 MySQL 的 JSON 结果、模型根据工具结果生成的自然语言答案。此演示不使用 Milvus，通常发起两次聊天模型调用；尚未接入网页或工单写入。

数据库和工具的自动化测试使用模拟连接/函数，不连接真实数据库：`python -m pytest tests/test_database.py tests/test_agent_tools.py -v`。真实 MySQL 连库与单轮 DeepSeek Tool Calling 已在开发者电脑验收。DeepSeek 官方兼容 API 的教学工具调用使用非思考模式，避免多轮工具调用时需要额外回传 `reasoning_content`。

**LangChain Agent 主实现：** 安装更新后的 requirements 后，执行 `python -m app.agent "X7 和 X7 Pro 的 PD 输入功率上限分别是多少？"`。使用 `create_agent()` 自动编排模型和工具循环，通过 `ModelCallLimitMiddleware`（每次最多 5 次模型调用）、`ToolCallLimitMiddleware`（每次最多 8 个工具调用）及自定义 `handle_tool_error` 限制调用并隐藏内部错误。测试命令：`python -m pytest tests/test_langchain_agent.py -v`。此只读 Agent 已在开发者电脑通过运行及测试。

**人工确认工单实验：** 对于此前创建的项目专用 MySQL 账户，在 Navicat 管理员连接补授 `GRANT REFERENCES ON supportmind.* TO 'supportmind_app'@'127.0.0.1';`（外键依赖 products 表；若使用其他账户则替换对应名称和主机）。在 backend 执行 `python -m app.tickets` 创建工单表，随后运行：

```powershell
python -m app.agent --tickets "请为X7创建测试工单，故障：显示器黑屏，已尝试更换HDMI线，测试联系方式：demo@example.com"
```

`HumanInTheLoopMiddleware` 会在 `create_ticket` 调用前暂停，终端展示实际草稿参数。输入 `yes` 才批准写入，其余输入取消。`InMemorySaver` 保存本次运行状态，`Command(resume=...)` 使用相同 thread_id 恢复。只读查询不用审批；工单写入具有参数校验、产品外键、唯一请求键和事务，避免同一批准工具调用重试时重复插入。单次终端命令至多批准一次写入，未完成的审批在退出进程后不会保留。项目仅供本机教学演示，请使用虚构联系方式，不用于公共生产系统。测试：`python -m pytest tests/test_tickets.py tests/test_ticket_approval.py -v`；真实 MySQL 工单及 HITL 联调待确认。

## 06 / Web Agent 与会话审批

完成 MySQL 初始化，运行 `python -m app.tickets` 建表（若专用账号缺少外键创建权限，按 05 节补授 REFERENCES）。重启后端与前端，打开 `http://127.0.0.1:5173`，左侧选择「Agent 售后助手」。原有「知识库咨询」工作台独立保留。

| 接口 | 作用 |
|---|---|
| `POST /api/agent/chat` | 发送问题（可选 session_id），返回最终回答或待审批草稿 |
| `POST /api/agent/approve` | 发送 session_id、approval_id、decision（approve/reject），恢复被暂停的 Agent |

Agent 通过 `search_knowledge` 复用已有加权 Hybrid Retriever，通过 `query_product`、`query_ticket` 读取 MySQL；`create_ticket` 必须经过 HITL。网页展示服务器返回的实际知识证据、工具记录、工单编号；审批仅传递决定和服务器签发的审批 ID，不传递新的草稿字段。服务端锁与一次性审批 ID 防止重复批准，同一工具调用的数据库唯一请求键防止重复插入。一个用户回合最多允许审批一个工单。

会话采用进程内 checkpoint，30 分钟有效、本机最多 50 个会话；重启后端会清除聊天和未完成审批状态，已创建工单仍在 MySQL。非生产环境，不提供身份认证或跨用户权限系统；仅在本机 127.0.0.1 使用，不部署到公共网络。使用虚构产品和虚构联系方式。

测试 `python -m pytest -v`，前端在 frontend 执行 `npm run build`。Agent 会话测试通过假模型验证停在确认前不写库、拒绝不写库、重复审批被拒、知识证据和多轮状态；真实模型/数据库/网页联调仍需开发者验收。

## 07 / 代码地图

```text
SupportMind/
├─ backend/
│  ├─ app/
│  │  ├─ config.py        # .env 读取、参数校验
│  │  ├─ knowledge.py     # 分块；demo 词面检索；真实 Milvus 向量检索
│  │  ├─ bm25.py          # BM25 词面检索
│  │  ├─ hybrid.py        # RRF 融合与混合检索
│  │  ├─ evaluate.py      # 检索对照评估与指标计算
│  │  ├─ database.py      # MySQL 连接、产品表初始化、参数化 SQL
│  │  ├─ tickets.py       # 工单数据校验、查询、幂等创建
│  │  ├─ agent_tools.py   # 产品查询、工单查询和创建工具
│  │  ├─ tool_demo.py     # Tool Calling 独立教学实验
│  │  ├─ agent.py         # LangChain create_agent + Middleware 主实现
│  │  ├─ agent_service.py # Web 会话、审批、工具记录及知识证据
│  │  ├─ rag.py           # 策略选择、Prompt、证据格式化、LLM 调用
│  │  └─ main.py          # FastAPI 路由、应用生命周期
│  ├─ data/               # 虚构产品及售后 Markdown 文档
│  ├─ evaluation/         # 标注问题集与实测结果
│  ├─ sql/bootstrap.sql   # MySQL 新建业务库与账户说明
│  ├─ tests/              # API、检索、指标、数据库与工具测试
│  ├─ .env.example
│  └─ requirements.txt
├─ frontend/
│  ├─ src/App.vue         # Vue 知识库问答及工作台切换
│  ├─ src/AgentPanel.vue  # 多轮对话、工单确认、工具证据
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
启动：Markdown -> Chunk -> Embedding -> Milvus；Chunk -> BM25 词频统计
请求：Vue -> FastAPI -> Dense：Milvus Top-K
                      或 Hybrid：Milvus 候选 + BM25 候选 -> RRF Top-K
                      -> 证据组装 + Prompt -> Chat LLM
                      -> 答案和候选引用 -> Vue
```

Agent 请求：Vue -> FastAPI -> create_agent + Middleware -> 查询知识库 / MySQL -> 必要时暂停审批 -> 用户确认或拒绝 -> 返回答案及实际工具结果。

当前有意不包含动态上传知识库、持久化聊天历史、SSE、用户鉴权和评估面板。先验证业务闭环再考虑增强。

下一步：按 [五天开发任务.md](五天开发任务.md) 完成 Agent 网页联调、生成效果核对和项目交付检查。

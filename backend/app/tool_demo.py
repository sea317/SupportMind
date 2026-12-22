"""Tool Calling 教学实验：模型提出工具请求，Python 查询 MySQL，再把结果交回模型。"""
import json  # 用于序列化工具返回值、以 JSON 格式打印调试信息
import sys  # 用于读取命令行参数，作为演示用的用户问题
from urllib.parse import urlparse  # 解析 base_url 的主机名，判断是否为 DeepSeek 官方接口

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage  # 对话消息类型：系统提示 / 用户提问 / 工具结果
from langchain_openai import ChatOpenAI  # OpenAI 兼容协议的聊天模型客户端（DeepSeek 也通过它调用）

from .agent_tools import query_product  # 已用 @tool 装饰好的只读产品查询工具
from .config import Settings  # 从环境变量 / .env 读取的配置对象


# 系统提示词：规定模型身份、可用工具以及回答边界
SYSTEM_PROMPT = """你是 SupportMind 的产品信息助手。
用户询问产品规格时，应查询 query_product 工具，严格区分普通版和 Pro 版。
工具返回的产品规格为唯一事实来源。不知道的型号或规格，明确说明无法确认，不要编造。
本实验只有只读产品查询能力，不能创建工单或修改数据。"""


def build_model(settings: Settings) -> ChatOpenAI:
    """根据配置创建聊天模型客户端。"""
    # DeepSeek 官方接口启用非思考工具调用模式，避免多轮工具调用时需要额外回传推理字段。
    options = {}  # 存放按服务商差异追加的额外请求参数
    if urlparse(settings.llm_base_url).hostname == "api.deepseek.com":  # 仅 DeepSeek 官方接口需要特殊处理
        options["extra_body"] = {"thinking": {"type": "disabled"}}  # 关闭 thinking，切换到非思考模式

    # 返回 LangChain 的 ChatOpenAI 客户端（温度 0 让输出尽量稳定，便于教学演示）
    return ChatOpenAI(
        model=settings.llm_model,  # 模型名称，例如 deepseek-chat
        api_key=settings.llm_api_key,  # 接口密钥
        base_url=settings.llm_base_url,  # 接口地址（OpenAI 兼容协议）
        temperature=0,  # 温度为 0，减少随机性
        max_tokens=1024,  # 单次回答的最大 token 数，控制输出长度与成本
        timeout=45,  # 单次请求超时时间（秒）
        max_retries=1,  # 请求失败时最多重试 1 次
        **options,  # 展开前面按服务商追加的参数（如 extra_body）
    )


def run_demo(question: str) -> str:
    """执行一次完整的工具调用演示：模型请求工具 → Python 查询 → 模型生成答案。"""
    settings = Settings.from_env()  # 从 .env / 环境变量加载配置
    if not settings.llm_api_key or not settings.llm_base_url or not settings.llm_model:  # 三项配置缺一不可
        raise ValueError("请先完成 backend/.env 中的聊天模型配置")  # 缺少配置时尽早给出明确报错
    model = build_model(settings)  # 用配置构建聊天模型客户端

    # 第一步：将工具名称、描述和参数 JSON Schema 提供给大模型。
    # auto 让模型自行决定是否调用工具，而不是由 Python 强行指定。
    model_with_tools = model.bind_tools([query_product], tool_choice="auto")  # 绑定工具，模型可自主决定是否调用
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]  # 初始对话：系统提示 + 用户问题

    # 第二步：第一次调用模型，它可能返回 tool_calls，而非最终答案。
    response = model_with_tools.invoke(messages)  # 发起第一次模型调用
    print("\n第一次模型返回的工具请求：")  # 打印分隔标题
    print(json.dumps(response.tool_calls, indent=2, ensure_ascii=False))  # 打印模型提出的工具调用请求（中文不转义）
    if not response.tool_calls:  # 模型没有请求工具，说明问题不适合本实验
        raise RuntimeError("模型没有请求查询工具；请用明确包含产品型号的规格问题重试。")  # 直接提示换问法重试
    if len(response.tool_calls) > 4:  # 限制一次最多四次只读查询，防止滥用
        raise RuntimeError("工具请求数量过多，本实验最多允许四次只读查询。")  # 超出上限直接报错

    # 保存模型请求，以便下一轮能知道 ToolMessage 对应哪一次调用。
    messages.append(response)  # 把带 tool_calls 的 AIMessage 加入对话历史

    # 第三步：由 Python 验证工具名、真正执行查询，模型本身并没有连接 MySQL。
    for call in response.tool_calls:  # 逐个处理模型提出的工具调用
        if call["name"] != query_product.name:  # 校验工具名，防止模型请求不存在的工具
            raise ValueError(f"Unexpected tool: {call['name']}")  # 工具名不匹配直接报错
        product_data = query_product.invoke(call["args"])  # 用模型给出的参数真正执行只读查询
        content = json.dumps(product_data, ensure_ascii=False)  # 把查询结果转成字符串，准备回传给模型
        print("\nPython 执行 MySQL 查询后的结果：")  # 打印分隔标题
        print(json.dumps(product_data, indent=2, ensure_ascii=False))  # 打印查询结果，方便观察实际数据

        # 工具结果通过 tool_call_id 与第一次返回的具体工具请求进行配对。
        messages.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))  # 按调用 ID 回填工具结果

    # 第四步：第二次调用模型，使用真实工具结果生成自然语言答案。
    # 仍提供工具描述，但禁止继续调用，教学实验只演示一轮计划与执行。
    final = model.bind_tools([query_product], tool_choice="none").invoke(messages)  # 第二次调用，禁止再调用工具
    if not isinstance(final.content, str) or not final.content.strip():  # 校验模型返回的是非空文字答案
        raise RuntimeError("模型未返回有效的文字答案")  # 答案无效时报错
    print("\nDeepSeek 最终回答：")  # 打印分隔标题
    print(final.content)  # 输出模型的最终自然语言答案
    return final.content  # 返回答案供调用方使用


if __name__ == "__main__":  # 仅在作为脚本直接运行时执行
    user_question = sys.argv[1] if len(sys.argv) > 1 else "X7 Pro 扩展坞的 PD 输入功率上限是多少瓦？"  # 优先用命令行参数，否则用默认演示问题
    run_demo(user_question)  # 运行一次完整的工具调用演示

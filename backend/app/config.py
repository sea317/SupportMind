# 导入 dataclass 装饰器，用于定义不可变配置对象
from dataclasses import dataclass
# 导入 Path，用于跨平台的路径操作
from pathlib import Path
# 导入 os，用于读取环境变量
import os

# 导入 dotenv 的 load_dotenv，用于加载 .env 文件到环境变量
from dotenv import load_dotenv

# 后端根目录：当前文件位于 backend/app/，向上两级即 backend/
BACKEND_DIR = Path(__file__).resolve().parents[1]
# 知识库数据目录：backend/data
DATA_DIR = BACKEND_DIR / "data"
# 加载 backend/.env 中的配置项；文件不存在时不会报错
load_dotenv(BACKEND_DIR / ".env")


# 配置数据类；frozen=True 表示实例创建后不可修改
@dataclass(frozen=True)
class Settings:
    # 运行模式：demo（本地演示）/ milvus（真实向量检索），默认 demo
    mode: str = "demo"
    # 默认检索条数，默认 3
    top_k: int = 3
    # 大模型服务地址（OpenAI 兼容接口）
    llm_base_url: str = ""
    # 大模型服务的 API Key
    llm_api_key: str = ""
    # 调用的大模型名称
    llm_model: str = ""
    # 嵌入模型服务地址
    embedding_base_url: str = ""
    # 嵌入模型服务的 API Key
    embedding_api_key: str = ""
    # 使用的嵌入模型名称
    embedding_model: str = ""
    # Milvus 向量库地址，默认本地默认端口
    milvus_uri: str = "http://localhost:19530"
    # Milvus 访问令牌（无鉴权时为空）
    milvus_token: str = ""

    # 类方法：从环境变量构造配置实例并做合法性校验
    @classmethod
    def from_env(cls) -> "Settings":
        # 逐个读取环境变量并构造配置对象（未设置时使用默认值）
        settings = cls(
            # 运行模式：去空白并转小写，默认 demo
            mode=os.getenv("RAG_MODE", "demo").strip().lower(),
            # 检索条数：从字符串转为整数，默认 3
            top_k=int(os.getenv("TOP_K", "3")),
            # 大模型服务地址
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            # 大模型 API Key
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            # 大模型名称
            llm_model=os.getenv("LLM_MODEL", ""),
            # 嵌入服务地址
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", ""),
            # 嵌入服务 API Key
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
            # 嵌入模型名称
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            # Milvus 地址，默认本地 19530 端口
            milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
            # Milvus 令牌
            milvus_token=os.getenv("MILVUS_TOKEN", ""),
        )
        # 校验模式取值只能是 demo 或 milvus
        if settings.mode not in {"demo", "milvus"}:
            # 取值非法时直接报错，避免后续出现难以排查的问题
            raise ValueError("RAG_MODE must be demo or milvus")
        # 校验检索条数在 1~10 之间
        if not 1 <= settings.top_k <= 10:
            # 超出范围时报错
            raise ValueError("TOP_K must be between 1 and 10")
        # 仅 milvus 模式需要检查模型相关配置是否齐全
        if settings.mode == "milvus":
            # 收集 milvus 模式必需的环境变量名与对应值
            required = {
                # 大模型服务地址（必填）
                "LLM_BASE_URL": settings.llm_base_url,
                # 大模型 API Key（必填）
                "LLM_API_KEY": settings.llm_api_key,
                # 大模型名称（必填）
                "LLM_MODEL": settings.llm_model,
                # 嵌入服务地址（必填）
                "EMBEDDING_BASE_URL": settings.embedding_base_url,
                # 嵌入服务 API Key（必填）
                "EMBEDDING_API_KEY": settings.embedding_api_key,
                # 嵌入模型名称（必填）
                "EMBEDDING_MODEL": settings.embedding_model,
            }
            # 找出值为空（或仅空白）的必填项名称列表
            missing = [name for name, value in required.items() if not value.strip()]
            # 存在缺失项则一次性报告全部缺失变量名
            if missing:
                # 抛出包含缺失变量名的错误，便于用户对照填写 .env
                raise ValueError("Missing configuration: " + ", ".join(missing))
        # 所有校验通过后返回配置实例
        return settings

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
load_dotenv(BACKEND_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    mode: str = "demo"
    top_k: int = 3
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            mode=os.getenv("RAG_MODE", "demo").strip().lower(),
            top_k=int(os.getenv("TOP_K", "3")),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", ""),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
            milvus_token=os.getenv("MILVUS_TOKEN", ""),
        )
        if settings.mode not in {"demo", "milvus"}:
            raise ValueError("RAG_MODE must be demo or milvus")
        if not 1 <= settings.top_k <= 10:
            raise ValueError("TOP_K must be between 1 and 10")
        if settings.mode == "milvus":
            required = {
                "LLM_BASE_URL": settings.llm_base_url,
                "LLM_API_KEY": settings.llm_api_key,
                "LLM_MODEL": settings.llm_model,
                "EMBEDDING_BASE_URL": settings.embedding_base_url,
                "EMBEDDING_API_KEY": settings.embedding_api_key,
                "EMBEDDING_MODEL": settings.embedding_model,
            }
            missing = [name for name, value in required.items() if not value.strip()]
            if missing:
                raise ValueError("Missing configuration: " + ", ".join(missing))
        return settings

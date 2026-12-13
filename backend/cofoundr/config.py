"""Central settings: YAML config + environment overrides."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


class Settings:
    def __init__(self) -> None:
        cfg_path = Path(env("COFOUNDR_CONFIG", str(ROOT / "configs" / "config.yaml")))
        self.cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        self.data_dir = Path(env("DATA_DIR", str(ROOT / "data")))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Infrastructure (PostgreSQL / Qdrant server in Docker, SQLite / local Qdrant otherwise)
        self.database_url = env("DATABASE_URL", f"sqlite:///{self.data_dir / 'nexaflow.db'}")
        self.qdrant_url = env("QDRANT_URL", "")
        self.qdrant_path = str(self.data_dir / "qdrant")
        self.mlflow_uri = env("MLFLOW_TRACKING_URI", f"sqlite:///{self.data_dir / 'mlflow.db'}")
        self.mlflow_artifacts = env("MLFLOW_ARTIFACTS", str(self.data_dir / "mlartifacts"))

        # LLM: any OpenAI-compatible endpoint (OpenAI, Mistral, Groq, Ollama...)
        self.llm_api_key = env("LLM_API_KEY", "")
        self.llm_base_url = env("LLM_BASE_URL", "")
        self.llm_model = env("LLM_MODEL", "gpt-4o-mini")
        self.llm_temperature = float(env("LLM_TEMPERATURE", "0"))

        # Retrieval models
        self.embedding_backend = env("EMBEDDING_BACKEND", "sentence-transformers")  # or "hashing"
        self.embedding_model = env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
        self.reranker_model = env("RERANKER_MODEL", "")  # e.g. BAAI/bge-reranker-v2-m3 ; empty = disabled

        # Observability
        self.langfuse_public_key = env("LANGFUSE_PUBLIC_KEY", "")
        self.langfuse_secret_key = env("LANGFUSE_SECRET_KEY", "")
        self.langfuse_host = env("LANGFUSE_HOST", "")

        self.prompt_version = env("PROMPT_VERSION", "v1")

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key) or "localhost" in self.llm_base_url or "ollama" in self.llm_base_url

    @property
    def company_id(self) -> str:
        return self.cfg["company"]["id"]

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.cfg
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    # Paths
    @property
    def docs_dir(self) -> Path:
        p = self.data_dir / "docs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def results_dir(self) -> Path:
        p = self.data_dir / "results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        p = self.data_dir / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()

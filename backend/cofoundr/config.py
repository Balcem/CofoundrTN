"""Central settings: YAML config + environment overrides."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def parse_dotenv(text: str) -> dict[str, str]:
    """KEY=value lines. Inline comments (`KEY=value   # note`) are removed unless the value is quoted,
    and keys with an empty value are left out, so `DATABASE_URL=` in .env means "use the default"."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in ("'", '"') and value[:1] in value[1:]:
            value = value[1:value.index(value[0], 1)]
        else:
            value = "" if value.startswith("#") else re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if value:
            out[key.strip()] = value
    return out


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for key, value in parse_dotenv(env_file.read_text(encoding="utf-8")).items():
        os.environ.setdefault(key, value)


_load_dotenv()


def sqlite_uri(path) -> str:
    """sqlite:///<absolute path> with forward slashes (also valid on Windows: sqlite:///C:/Users/...)."""
    return "sqlite:///" + Path(path).resolve().as_posix()


def default_mlflow_uri() -> str:
    """Local MLflow store, the one `mlflow ui --backend-store-uri sqlite:///data/mlflow.db` opens. Never the
    ./mlruns file store, which MLflow 3 has put in maintenance mode."""
    return sqlite_uri(Path(env("DATA_DIR", str(ROOT / "data"))) / "mlflow.db")


def env(key: str, default=""):
    """Environment variable; an empty or blank value counts as unset (e.g. `DATABASE_URL=` copied from .env.example)."""
    value = os.environ.get(key)
    return default if value is None or not value.strip() else value.strip()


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
        self.mlflow_uri = env("MLFLOW_TRACKING_URI", "") or sqlite_uri(self.data_dir / "mlflow.db")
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

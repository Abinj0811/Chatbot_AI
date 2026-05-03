from pydantic_settings import BaseSettings, SettingsConfigDict
import os


class Settings(BaseSettings):
    GROQ_API_KEY: str = ""

    # ── Embedding model ────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"

    # ── Generation model ───────────────────────────────────────────────────────
    # Groq-hosted models — pick one:
    #   "llama-3.3-70b-versatile"   — best quality
    #   "llama-3.1-8b-instant"      — fastest / lowest latency
    #   "mixtral-8x7b-32768"        — large context window (32k tokens)
    GENERATION_MODEL: str = "llama-3.3-70b-versatile"

    # ── Chunking ───────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # ── Storage ────────────────────────────────────────────────────────────────
    INDEX_PATH: str = "data/faiss_index.bin"
    DATA_DIR: str = "data"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


os.makedirs("data", exist_ok=True)

settings = Settings()
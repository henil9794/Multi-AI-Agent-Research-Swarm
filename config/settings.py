"""Central configuration for the Research Swarm.

All settings are loaded from environment variables (or a local ``.env`` file)
using ``pydantic-settings``. Import the singleton ``settings`` object anywhere
in the codebase::

    from config.settings import settings
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings sourced from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # OpenRouter -----------------------------------------------------------
    openrouter_api_key: str = Field(..., validation_alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "anthropic/claude-sonnet-4.5"          # primary model
    openrouter_fast_model: str = "anthropic/claude-3.5-haiku"      # for quick tasks
    openrouter_embed_model: str = "openai/text-embedding-3-small"  # for embeddings

    # Tavily ---------------------------------------------------------------
    tavily_api_key: str = Field(..., validation_alias="TAVILY_API_KEY")
    tavily_max_results: int = 8

    # PostgreSQL -----------------------------------------------------------
    postgres_url: str = Field(
        default="postgresql://postgres:password@localhost:5432/research_swarm",
        validation_alias="DATABASE_URL",
    )

    # Redis ----------------------------------------------------------------
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    redis_ttl_seconds: int = 3600

    # ChromaDB -------------------------------------------------------------
    chromadb_path: str = "./chroma_store"
    chromadb_collection: str = "research_papers"
    chromadb_similarity_threshold: float = 0.72

    # Retrieval ------------------------------------------------------------
    max_docs_per_query: int = 10
    retrieval_timeout_seconds: int = 30

    # Agent behaviour ------------------------------------------------------
    max_synthesis_tokens: int = 2000
    audit_confidence_threshold: float = 0.75

    # Embeddings -----------------------------------------------------------
    # Provider used by utils.embeddings.get_embedding for Tier-1 vector search:
    #   "chromadb"              -> ChromaDB built-in ONNX all-MiniLM-L6-v2 (384d, local, no key)
    #   "openrouter"            -> OpenRouter embeddings endpoint (often unavailable)
    #   "openai"                -> OpenAI embeddings (needs OPENAI_API_KEY)
    #   "sentence_transformers" -> local SentenceTransformer model (needs torch)
    embedding_provider: str = "chromadb"
    embedding_dim: int = 384  # all-MiniLM-L6-v2 dim; the local fallback matches this
    embedding_use_local_fallback: bool = True

    # Optional embedding providers
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    sentence_transformer_model: str = "all-mpnet-base-v2"


settings = Settings()

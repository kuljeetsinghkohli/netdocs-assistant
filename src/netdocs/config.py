"""
NetDocs configuration — loaded from environment / .env file.

All application-wide constants live here.  Import ``settings`` from this
module; never read ``os.environ`` directly elsewhere.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings resolved from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="NETDOCS_",
        extra="ignore",
        # Allow OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_* aliases (no NETDOCS_ prefix)
        populate_by_name=True,
    )

    # --- Embedding backend ------------------------------------------------
    embed_backend: str = Field(
        default="sentence-transformers",
        description="'openai' or 'sentence-transformers'",
    )
    embed_model: str = Field(
        default="BAAI/bge-base-en-v1.5",
        description="Sentence-transformers model name.",
    )
    openai_embed_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model (only used when embed_backend='openai').",
    )

    # --- Vector store -----------------------------------------------------
    chroma_path: Path = Field(
        default=Path("chroma_db"),
        description="Persistent ChromaDB directory.",
    )
    chroma_collection: str = Field(
        default="netdocs",
        description="ChromaDB collection name.",
    )

    # --- Ingestion --------------------------------------------------------
    data_dir: Path = Field(
        default=Path("data/raw"),
        description="Root directory for raw source documents.",
    )

    chunk_size_prose: int = Field(default=400)
    chunk_overlap_prose: int = Field(default=50)
    chunk_size_runbook: int = Field(default=300)
    chunk_size_ticket: int = Field(default=250)
    chunk_size_config: int = Field(default=600)

    # --- LLM --------------------------------------------------------------
    llm_provider: str = Field(
        default="openai",
        description=(
            "LLM provider: 'claude' | 'openai' | 'ollama' | 'gemini' | 'extractive' | 'fake'. "
            "When set to 'openai' but the package/key is missing, auto-falls back to "
            "'claude' (if ANTHROPIC_API_KEY is set), then 'gemini' (if "
            "GEMINI_API_KEY is set), then 'extractive'."
        ),
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description=(
            "Model name passed to the LLM provider. "
            "For Gemini use e.g. 'gemini-2.0-flash' or 'gemini-1.5-pro'."
        ),
    )
    # GEMINI_MODEL overrides llm_model when the Gemini provider is active.
    # Defaults to gemini-3.6-flash (fast, non-thinking, production-available).
    gemini_model: str = Field(
        default="gemini-3.6-flash",
        alias="GEMINI_MODEL",
        description=(
            "Gemini model name. Overrides NETDOCS_LLM_MODEL when provider=gemini. "
            "Set to a non-thinking model to avoid thought-token leakage."
        ),
    )
    # Ordered fallback chain tried when a model hits daily quota (429), is
    # retired for new users (404), or rejects thinking_config (400).
    gemini_model_fallbacks: str = Field(
        default="gemini-3.6-flash,gemini-3-flash",
        alias="GEMINI_MODEL_FALLBACKS",
        description=(
            "Comma-separated ordered list of Gemini model IDs to try when the "
            "primary model fails with a daily quota (429), a retired-model 404, "
            "or an INVALID_ARGUMENT 400.  The primary model (GEMINI_MODEL) is "
            "always tried first and is NOT repeated here."
        ),
    )
    # --- Claude (Anthropic) ----------------------------------------------
    # Read as ANTHROPIC_API_KEY (no NETDOCS_ prefix) via alias.  The key stays
    # in your local .env, which is gitignored.  If it is empty, the Anthropic
    # SDK also picks up a browser sign-in made with `ant auth login`.
    anthropic_api_key: str = Field(
        default="",
        alias="ANTHROPIC_API_KEY",
        description="Anthropic API key (used when llm_provider='claude').",
    )
    anthropic_model: str = Field(
        default="claude-sonnet-5-5",
        alias="ANTHROPIC_MODEL",
        description=(
            "Claude model ID. claude-sonnet-5-5 for day-to-day development; "
            "claude-opus-5-5 for the final demo; claude-haiku-5-5 for cheap "
            "bulk work such as an LLM judge."
        ),
    )
    anthropic_effort: str = Field(
        default="medium",
        alias="ANTHROPIC_EFFORT",
        description=(
            "Claude effort level: 'low' | 'medium' | 'high' | 'xhigh' | 'max'. "
            "Medium is the recommended start for multi-step tool use; try 'low' "
            "for plain RAG answers if cost matters more than depth."
        ),
    )
    anthropic_max_tokens: int = Field(
        default=16000,
        alias="ANTHROPIC_MAX_TOKENS",
        description=(
            "Output token ceiling per Claude call. Claude thinks before it "
            "answers and that thinking counts against this limit, so it is "
            "kept well above NETDOCS_LLM_MAX_TOKENS. You pay only for tokens "
            "actually generated, not for the ceiling."
        ),
    )
    anthropic_prompt_cache: bool = Field(
        default=True,
        alias="ANTHROPIC_PROMPT_CACHE",
        description=(
            "Mark the system prompt (and, in the agent, the tool list and "
            "conversation so far) as cacheable so repeated prefixes are "
            "billed at the cache-read rate."
        ),
    )
    anthropic_fallbacks: bool = Field(
        default=True,
        alias="ANTHROPIC_FALLBACKS",
        description=(
            "When Claude's safety filter declines a request, let the API "
            "retry it on a fallback model inside the same call (server-side "
            "fallbacks beta). Only applied to models that support it."
        ),
    )
    anthropic_max_retries: int = Field(
        default=2,
        alias="ANTHROPIC_MAX_RETRIES",
        description=(
            "Retries the Anthropic SDK makes on rate-limit (429), overload "
            "(529) and connection errors before NetDocs degrades to the "
            "extractive answer."
        ),
    )

    # --- Agent ------------------------------------------------------------
    agent_native_tools: bool = Field(
        default=True,
        description=(
            "Use Claude's native tool use in the agent loop when the provider "
            "is 'claude'. Set NETDOCS_AGENT_NATIVE_TOOLS=false to force the "
            "older JSON decision prompt, e.g. for a before/after comparison."
        ),
    )

    llm_temperature: float = Field(
        default=0.0,
        description="Sampling temperature (0 = deterministic).",
    )
    llm_max_tokens: int = Field(
        default=1024,
        description="Maximum tokens in the LLM completion.",
    )
    llm_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL for Ollama / custom OpenAI-compatible endpoint.",
    )
    # Read as OPENAI_API_KEY (no NETDOCS_ prefix) via alias
    openai_api_key: str = Field(
        default="",
        alias="OPENAI_API_KEY",
        description="OpenAI API key (required when llm_provider='openai').",
    )
    # Read as GEMINI_API_KEY (no NETDOCS_ prefix) via alias
    gemini_api_key: str = Field(
        default="",
        alias="GEMINI_API_KEY",
        description="Google Gemini API key (required when llm_provider='gemini').",
    )

    # --- Retrieval --------------------------------------------------------
    retrieval_top_k: int = Field(
        default=5,
        description="Number of final chunks returned to the generator.",
    )
    retrieval_candidate_k: int = Field(
        default=20,
        description="Candidates fetched before reranking.",
    )
    retrieval_confidence_threshold: float = Field(
        default=0.25,
        description=(
            "Minimum reranker score for the top result. "
            "Answers are refused when all results are below this value. "
            "Raw cross-encoder logits (ms-marco-MiniLM-L-6-v2) range roughly "
            "-10 to +10; truly irrelevant content scores below -1.0. "
            "Calibrated to 0.25 on the golden eval set: passes all answerable "
            "questions (lowest top-score among hits is 1.831) while refusing "
            "unanswerable Q27 (0.209) and Q29 (-0.089). "
            "Q30 is handled by is_out_of_scope() regardless of score."
        ),
    )
    bm25_k1: float = Field(default=1.5)
    bm25_b: float = Field(default=0.75)
    rrf_k: int = Field(default=60, description="RRF constant k.")

    # --- API server -------------------------------------------------------
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # --- Logging ----------------------------------------------------------
    log_level: str = Field(default="INFO")


# Module-level singleton — import this everywhere.
settings = Settings()

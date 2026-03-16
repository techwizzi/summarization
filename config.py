"""
config.py – Central configuration constants for the summarization pipeline.
"""

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_TOKEN_TARGET: int = 1200       # Target tokens per chunk
CHUNK_OVERLAP_TOKENS: int = 150      # Overlap tokens between consecutive chunks
AVG_CHARS_PER_TOKEN: int = 4         # Fallback chars-per-token estimate

# ── OpenAI / Azure OpenAI ─────────────────────────────────────────────────────
OPENAI_MODEL_DEFAULT: str = "gpt-4o"
AZURE_API_VERSION_DEFAULT: str = "2024-02-01"

# ── Retry / Back-off ──────────────────────────────────────────────────────────
MAX_RETRIES: int = 3
RETRY_BASE_DELAY: float = 2.0        # seconds (doubles each attempt)

# ── Output ────────────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR: str = "./out"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL: str = "INFO"

"""Application configuration and environment settings."""

import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


class Settings:
    """Centralised configuration loaded from environment variables."""

    # ── API Keys ──────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    SERPAPI_API_KEY: str = os.getenv("SERPAPI_API_KEY", "")

    # ── Model ─────────────────────────────────────────────────────────────────
    MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4.1-mini")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "4096"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))

    # ── App metadata ──────────────────────────────────────────────────────────
    APP_NAME: str = "Viral Content Generator"
    APP_VERSION: str = "0.1.0"
    APP_ICON: str = "🚀"

    # ── Paths ─────────────────────────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    OUTPUTS_DIR: Path = BASE_DIR / "outputs"

    # ── Agent behaviour ───────────────────────────────────────────────────────
    MAX_ROUNDS: int = int(os.getenv("MAX_ROUNDS", "15"))
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))
    RETRY_DELAY: float = float(os.getenv("RETRY_DELAY", "2.0"))

    # ── SERP defaults ─────────────────────────────────────────────────────────
    SERP_NUM_RESULTS: int = int(os.getenv("SERP_NUM_RESULTS", "10"))
    SERP_LANGUAGE: str = os.getenv("SERP_LANGUAGE", "en")
    SERP_COUNTRY: str = os.getenv("SERP_COUNTRY", "us")

    # ── Content defaults ──────────────────────────────────────────────────────
    DEFAULT_CONTENT_TYPE: str = "blog_article"
    SUPPORTED_CONTENT_TYPES: list[str] = [
        "blog_article",
        "youtube_script",
        "linkedin_post",
        "twitter_thread",
        "instagram_caption",
    ]
    SUPPORTED_LANGUAGES: list[str] = [
        "English",
        "Spanish",
        "French",
        "German",
        "Portuguese",
        "Hindi",
    ]

    @classmethod
    def validate(cls) -> bool:
        """Validate that required API keys are present."""
        missing: list[str] = []
        if not cls.OPENAI_API_KEY:
            missing.append("OPENAI_API_KEY")
        if not cls.SERPAPI_API_KEY:
            logger.warning("SERPAPI_API_KEY not set – search will use fallback mock data")
        if missing:
            logger.error(f"Missing required environment variables: {', '.join(missing)}")
            return False
        return True

    @classmethod
    def ensure_output_dir(cls) -> None:
        """Create outputs/ directory if absent."""
        cls.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()

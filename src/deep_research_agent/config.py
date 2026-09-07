"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the local research service."""

    model_config = SettingsConfigDict(
        env_prefix="DRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str | None = None
    tavily_api_key: str = ""
    max_page_characters: int = Field(default=16_000, ge=1_000, le=100_000)
    request_timeout_seconds: float = Field(default=25.0, ge=2.0, le=120.0)
    run_directory: Path = Path("data/runs")

    @property
    def is_configured(self) -> bool:
        """Return whether the minimum credentials for a real run are present."""

        return bool(self.openai_api_key and self.tavily_api_key)

"""Application configuration loaded from environment variables."""

from pathlib import Path
from typing import Literal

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
    snapshot_directory: Path = Path("data/snapshots")
    snapshot_max_characters: int = Field(default=120_000, ge=16_000, le=1_000_000)
    context_window_tokens: int = Field(default=0, ge=0)
    context_safety_tokens: int = Field(default=256, ge=0)
    request_timeout_seconds: float = Field(default=25.0, ge=2.0, le=120.0)
    run_directory: Path = Path("data/runs")
    job_directory: Path = Path("data/jobs")
    checkpoint_database: Path = Path("data/checkpoints.sqlite")
    search_credits_per_query: int = Field(default=2, ge=0, le=100)
    input_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0)
    output_cost_per_million_tokens_usd: float = Field(default=0.0, ge=0)
    plan_max_output_tokens: int = Field(default=2_048, ge=256, le=32_768)
    analysis_max_output_tokens: int = Field(default=2_048, ge=256, le=32_768)
    report_max_output_tokens: int = Field(default=3_000, ge=256, le=32_768)
    verification_max_output_tokens: int = Field(default=4_000, ge=256, le=32_768)
    analysis_evidence_characters: int = Field(default=8_000, ge=1_000, le=100_000)
    report_evidence_characters: int = Field(default=14_000, ge=1_000, le=100_000)
    verification_evidence_characters: int = Field(default=16_000, ge=1_000, le=100_000)
    per_source_evidence_characters: int = Field(default=4_000, ge=500, le=20_000)
    reasoning_effort: Literal["none", "low", "high", "max"] = "none"

    @property
    def is_configured(self) -> bool:
        """Return whether the minimum credentials for a real run are present."""

        return bool(self.openai_api_key and self.tavily_api_key)

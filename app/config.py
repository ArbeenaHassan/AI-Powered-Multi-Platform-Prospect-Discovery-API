from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr = SecretStr("")
    brave_search_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    tavily_api_key: SecretStr = SecretStr("")
    # Optional: official YouTube Data API v3 for channel discovery (free daily quota).
    youtube_api_key: SecretStr = SecretStr("")
    llm_provider: Literal["gemini", "openai"] = "gemini"
    search_provider: Literal["tavily", "brave"] = "tavily"
    gemini_model: str = Field(default="gemini-3.5-flash-lite", pattern=r"^gemini-[a-z0-9.-]+$")
    # Same-provider fallback for failed/invalid responses; blank disables it.
    gemini_fallback_model: str = Field(
        default="gemini-3.6-flash", pattern=r"^(gemini-[a-z0-9.-]+)?$"
    )
    brave_storage_allowed: bool = False
    discovery_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-6.1-terra"
    openai_fallback_model: str = ""
    environment: Literal["development", "production"] = "development"
    allowed_hosts: str = "localhost,127.0.0.1,testserver"
    search_requests_per_second: float = Field(default=1, gt=0, le=20)
    results_per_search: int = Field(default=10, ge=1, le=20)
    max_candidates: int = Field(default=60, ge=1, le=100)
    max_prospects: int = Field(default=25, ge=1, le=100)
    request_timeout_seconds: float = Field(default=120, ge=5, le=300)
    cache_ttl_seconds: int = Field(default=300, ge=0, le=3600)
    cache_max_entries: int = Field(default=100, ge=1, le=1000)
    # Validated prospects enriched with one extra search each (0 disables enrichment).
    enrichment_prospects: int = Field(default=5, ge=0, le=10)
    rate_limit_per_minute: int = Field(default=10, ge=1, le=1000)
    max_active_requests: int = Field(default=2, ge=1, le=20)

    @model_validator(mode="after")
    def production_secrets(self) -> "Settings":
        if self.environment == "production":
            if len(self.discovery_api_key.get_secret_value()) < 32:
                raise ValueError("Production DISCOVERY_API_KEY must contain at least 32 characters")
            if not self.providers_configured:
                raise ValueError("Production requires selected LLM and search credentials")
            if "*" in self.allowed_hosts:
                raise ValueError("Production ALLOWED_HOSTS must not contain wildcards")
        return self

    @property
    def providers_configured(self) -> bool:
        llm_key = self.gemini_api_key if self.llm_provider == "gemini" else self.openai_api_key
        search_key = (
            self.tavily_api_key if self.search_provider == "tavily" else (self.brave_search_api_key)
        )
        return bool(llm_key.get_secret_value() and search_key.get_secret_value())

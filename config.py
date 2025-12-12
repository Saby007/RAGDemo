"""Configuration management."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """App settings from environment."""
    
    # Azure OpenAI
    azure_openai_endpoint: str
    azure_openai_deployment: str
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    
    # Azure AI Search
    azure_search_endpoint: str
    azure_search_index: str
    
    # Optional: Azure Key Vault
    azure_key_vault_url: str | None = None
    
    # Optional: Redis Cache
    redis_host: str | None = None
    redis_port: int = 6380
    redis_ssl: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

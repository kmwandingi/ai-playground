from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    ollama_base_url: str = Field(default="http://127.0.0.1:11434/v1", alias="OLLAMA_BASE_URL")
    default_model: str = Field(default="mistral:7b", alias="DEFAULT_MODEL")
    default_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", 
        alias="DEFAULT_EMBEDDING_MODEL"
    )
    default_top_k: int = Field(default=3, alias="DEFAULT_TOP_K")
    default_temperature: float = Field(default=0.2, alias="DEFAULT_TEMPERATURE")
    default_retriever_strategy: str = Field(default="mmr", alias="DEFAULT_RETRIEVER_STRATEGY")

    class Config:
        env_file = ".env"
        protected_namespaces = ('settings_',)


settings = Settings()

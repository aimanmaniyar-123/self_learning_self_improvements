
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import List


class Settings(BaseSettings):
    """Application settings"""
    
    # Application
    APP_NAME: str = "Self-Evolving-Agent"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # CORS
    CORS_ORIGINS: List[str] = ["*"]
    
    # Database
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "evolving_agent"
    
    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
    
    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    @property
    def REDIS_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
    
    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    
    # Groq API Configuration (UPDATED)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"  # Options: llama-3.3-70b-versatile, llama-3.1-8b-instant, mixtral-8x7b-32768, gemma-7b-it
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Local sentence-transformers model
    EMBEDDING_DIMENSION: int = 384  # Dimension for all-MiniLM-L6-v2
    
    # Agent Configuration
    AGENT_LEARNING_RATE: float = 0.001
    AGENT_EXPLORATION_RATE: float = 0.2
    AGENT_DISCOUNT_FACTOR: float = 0.99
    AGENT_TEMPERATURE: float = 0.0  # For deterministic responses
    
    # Training Configuration
    BATCH_SIZE: int = 32
    MAX_EPOCHS: int = 100
    EARLY_STOPPING_PATIENCE: int = 10
    
    # Evolution Configuration
    NAS_ENABLED: bool = True
    EVOLUTION_FREQUENCY: int = 100
    ARCHITECTURE_SEARCH_SPACE: str = "mobilenet_v3"
    
    # Memory Configuration
    SHORT_TERM_MEMORY_SIZE: int = 1000
    LONG_TERM_MEMORY_ENABLED: bool = True
    VECTOR_DIMENSION: int = 384
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
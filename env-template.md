# Environment Configuration Template
# Copy this file to .env and fill in your actual values

# Application Settings
APP_NAME=Self-Evolving-Agent
VERSION=1.0.0
DEBUG=True
HOST=0.0.0.0
PORT=8000

# Database Configuration
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password_here
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=evolving_agent

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0

# Celery Configuration
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0

# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

# Agent Configuration
AGENT_LEARNING_RATE=0.001
AGENT_EXPLORATION_RATE=0.2
AGENT_DISCOUNT_FACTOR=0.99

# Training Configuration
BATCH_SIZE=32
MAX_EPOCHS=100
EARLY_STOPPING_PATIENCE=10

# Evolution Configuration
NAS_ENABLED=True
EVOLUTION_FREQUENCY=100
ARCHITECTURE_SEARCH_SPACE=mobilenet_v3

# Memory Configuration
SHORT_TERM_MEMORY_SIZE=1000
LONG_TERM_MEMORY_ENABLED=True
VECTOR_DIMENSION=1536

# CORS Configuration (comma-separated list)
CORS_ORIGINS=http://localhost:3000,http://localhost:8501

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json

# Security (generate secure keys in production)
SECRET_KEY=your_secret_key_here_change_in_production
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# Monitoring
PROMETHEUS_ENABLED=True
METRICS_PORT=9090

# Production Settings (set to True in production)
PRODUCTION=False
SSL_ENABLED=False
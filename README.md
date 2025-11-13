# Self-Learning and Self-Evolving AI Agent

A production-ready AI agent system capable of autonomous learning, continuous improvement, and self-evolution without manual intervention. Built with FastAPI, LangChain, LangGraph, and modern MLOps practices.

## 🌟 Features

### Core Learning Module
- **Continuous Learning**: Real-time learning from new data and interactions
- **Multi-paradigm Support**: Supervised, unsupervised, and reinforcement learning
- **Automated Retraining**: Performance-based model updates and fine-tuning
- **Meta-Learning (MAML)**: Fast adaptation to new tasks with minimal data

### Self-Evolution Engine
- **Neural Architecture Search (NAS)**: Automatic architecture optimization
- **Dynamic Hyperparameter Tuning**: Real-time parameter optimization
- **Strategy Evolution**: Learning strategy adaptation based on performance
- **Model Selection**: Automatic selection of best-performing architectures

### Data Processing & Feedback Loop
- **Real-time Data Ingestion**: Async data pipeline with Celery
- **Performance Monitoring**: Continuous metrics tracking and analysis
- **Anomaly Detection**: Data drift and model degradation detection
- **Experience Replay**: Efficient storage and retrieval of past experiences

### Memory Management
- **Short-term Memory**: Session-based context preservation
- **Long-term Memory**: Persistent storage with PostgreSQL + pgvector
- **Vector Embeddings**: Semantic search and retrieval
- **LangChain Integration**: Memory-augmented chains for context retention

### Autonomy & Decision-Making
- **LangGraph Workflows**: Graph-based decision pipelines
- **Goal Setting**: Autonomous objective definition and pursuit
- **Exploration vs Exploitation**: Balanced learning strategies
- **Multi-agent Orchestration**: Coordinated agent interactions

### Performance Monitoring
- **Real-time Dashboard**: Streamlit-based visualization
- **Metrics Collection**: Prometheus integration
- **Structured Logging**: Comprehensive event tracking
- **Model Versioning**: MLflow-style model registry

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI REST API                        │
│  (Agent Interaction, Training Control, Performance Query)    │
└────────────────┬────────────────────────────────────────────┘
                 │
    ┌────────────┴──────────────┐
    │                           │
┌───▼────────┐          ┌──────▼─────────┐
│ LangGraph  │          │ Celery Workers │
│  Workflow  │◄────────►│ (Background    │
│  Engine    │          │  Training)     │
└───┬────────┘          └──────┬─────────┘
    │                          │
    ├──────────┬───────────────┴────────┬──────────────┐
    │          │                        │              │
┌───▼───┐  ┌──▼──────┐  ┌─────────────▼───┐  ┌──────▼────────┐
│ Agent │  │Learning │  │Self-Evolution   │  │  Memory       │
│ Core  │  │ Module  │  │    Engine       │  │  System       │
└───┬───┘  └──┬──────┘  └─────────────┬───┘  └──────┬────────┘
    │         │                        │              │
    └─────────┴────────────┬───────────┴──────────────┘
                           │
              ┌────────────▼───────────────┐
              │  PostgreSQL + pgvector     │
              │  (State, Metrics, Vectors) │
              └────────────────────────────┘
```

## 📁 Project Structure

```
self-evolving-agent/
├── app/                          # FastAPI application
│   ├── main.py                   # Entry point
│   ├── config.py                 # Configuration
│   └── api/                      # API routes
├── core/                         # Core agent logic
│   ├── agent/                    # Agent implementation
│   ├── learning/                 # Learning algorithms
│   ├── evolution/                # Evolution engine
│   ├── memory/                   # Memory management
│   └── feedback/                 # Feedback system
├── infrastructure/               # Infrastructure
│   ├── database/                 # PostgreSQL + pgvector
│   ├── tasks/                    # Celery tasks
│   └── storage/                  # Model storage
├── langchain_integration/        # LangChain components
├── langgraph_integration/        # LangGraph workflows
├── monitoring/                   # Monitoring & dashboard
├── tests/                        # Unit & integration tests
├── docker/                       # Docker configuration
└── configs/                      # YAML configurations
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL 14+ with pgvector extension
- Redis 7+
- Docker & Docker Compose (optional)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/self-evolving-agent.git
cd self-evolving-agent
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. **Initialize database**
```bash
python scripts/setup_database.py
```

### Running with Docker Compose

```bash
docker-compose up -d
```

This starts:
- FastAPI application (port 8000)
- PostgreSQL with pgvector (port 5432)
- Redis (port 6379)
- Celery worker
- Flower dashboard (port 5555)
- Streamlit dashboard (port 8501)

### Running Locally

**Terminal 1: Start FastAPI**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2: Start Celery Worker**
```bash
celery -A infrastructure.tasks.celery_app worker --loglevel=info
```

**Terminal 3: Start Celery Beat (Scheduler)**
```bash
celery -A infrastructure.tasks.celery_app beat --loglevel=info
```

**Terminal 4: Start Streamlit Dashboard**
```bash
streamlit run monitoring/dashboard/streamlit_dashboard.py
```

## 📚 Usage

### Agent Interaction

```python
import httpx

# Initialize agent with a task
response = httpx.post(
    "http://localhost:8000/api/agent/initialize",
    json={
        "task_type": "classification",
        "initial_data": [...],
        "config": {...}
    }
)

# Interact with agent
response = httpx.post(
    "http://localhost:8000/api/agent/interact",
    json={
        "agent_id": "agent_123",
        "input": "Sample input data",
        "context": {...}
    }
)
```

### Trigger Training

```python
# Manual training trigger
response = httpx.post(
    "http://localhost:8000/api/training/trigger",
    json={
        "agent_id": "agent_123",
        "training_type": "incremental",
        "data_source": "recent_interactions"
    }
)

# Check training status
response = httpx.get(
    "http://localhost:8000/api/training/status/task_id_123"
)
```

### Monitor Performance

```python
# Get performance metrics
response = httpx.get(
    "http://localhost:8000/api/performance/metrics/agent_123"
)

# Get evolution history
response = httpx.get(
    "http://localhost:8000/api/evolution/history/agent_123"
)
```

### Using LangGraph Workflow

```python
from langgraph_integration.graphs.agent_graph import create_agent_graph
from langchain_core.messages import HumanMessage

# Create agent graph
graph = create_agent_graph()

# Run agent
result = graph.invoke({
    "messages": [HumanMessage(content="Analyze this data")],
    "agent_state": {...}
})
```

## 🔧 Configuration

### Agent Configuration (`configs/agent_config.yaml`)

```yaml
agent:
  name: "self_evolving_agent"
  version: "1.0.0"
  
learning:
  initial_strategy: "supervised"
  adaptation_threshold: 0.15
  exploration_rate: 0.2
  
evolution:
  nas_enabled: true
  search_space: "mobilenet_v3"
  evolution_frequency: 100  # episodes
  
memory:
  short_term_size: 1000
  long_term_enabled: true
  vector_dimension: 1536
```

### Learning Configuration (`configs/learning_config.yaml`)

```yaml
continuous_learning:
  enabled: true
  update_frequency: "real_time"
  batch_size: 32
  
reinforcement_learning:
  algorithm: "ppo"
  gamma: 0.99
  learning_rate: 0.0003
  
meta_learning:
  enabled: true
  inner_steps: 5
  inner_lr: 0.01
  meta_lr: 0.001
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test suite
pytest tests/unit/test_agent.py
pytest tests/integration/test_training_pipeline.py
```

## 📊 Monitoring

### Streamlit Dashboard
Access at `http://localhost:8501`
- Real-time performance metrics
- Training progress visualization
- Evolution history
- Model comparisons

### Flower (Celery Monitor)
Access at `http://localhost:5555`
- Task queue status
- Worker health
- Task history

### API Documentation
Access at `http://localhost:8000/docs`
- Interactive API documentation
- Request/response schemas
- Test endpoints

## 🔒 Security Considerations

- API authentication with JWT tokens
- Environment variable encryption
- Database connection pooling
- Rate limiting on API endpoints
- Input validation with Pydantic
- SQL injection prevention with SQLAlchemy

## 🚢 Deployment

### Production Deployment Checklist

- [ ] Set production environment variables
- [ ] Configure database backups
- [ ] Set up monitoring alerts
- [ ] Enable SSL/TLS
- [ ] Configure load balancer
- [ ] Set up CI/CD pipeline
- [ ] Enable auto-scaling for workers
- [ ] Configure log aggregation

### Deployment to Cloud Platforms

**Render:**
```bash
# See docker/Dockerfile for configuration
render.yaml provided for easy deployment
```

**AWS/GCP/Azure:**
- Use provided Docker Compose for container orchestration
- Configure managed PostgreSQL and Redis services
- Set up auto-scaling groups for workers

## 🤝 Contributing

Contributions welcome! Please read CONTRIBUTING.md for guidelines.

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- LangChain & LangGraph teams
- FastAPI community
- Celery project
- pgvector contributors

## 📧 Contact

For questions or support:
- GitHub Issues: [Create an issue](https://github.com/yourusername/self-evolving-agent/issues)
- Email: [email protected]

## 🗺️ Roadmap

- [ ] Multi-GPU training support
- [ ] Federated learning capabilities
- [ ] Advanced NAS algorithms (DARTS, ENAS)
- [ ] GraphQL API support
- [ ] Web-based configuration UI
- [ ] Integration with MLflow
- [ ] Kubernetes deployment templates
- [ ] Advanced anomaly detection with autoencoders

---

Built with ❤️ for the AI/ML community
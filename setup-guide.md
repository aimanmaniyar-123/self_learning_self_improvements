# Quick Setup Guide - Self-Evolving Agent with Groq API

## 🚀 Complete Setup in 5 Minutes

### Step 1: Get Your Groq API Key (FREE)

1. Visit: https://console.groq.com/
2. Sign up with email or GitHub
3. Navigate to **API Keys** section
4. Click **Create API Key**
5. Copy your key (starts with `gsk_`)

**Important**: Groq offers FREE tier with generous limits!

---

### Step 2: Clone/Download Project Files

Download all the files I provided:
- `requirements-groq.txt` - Python dependencies
- `groq-complete-code.md` - All source code
- `.env` template - Configuration

---

### Step 3: Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install all dependencies
pip install -r requirements-groq.txt
```

---

### Step 4: Configure Environment

Create `.env` file in project root:

```bash
# Copy this to your .env file

# Groq API Key (REQUIRED)
GROQ_API_KEY=gsk_your_actual_groq_api_key_here

# Choose Your Model (Optional - default is llama-3.3-70b-versatile)
GROQ_MODEL=llama-3.3-70b-versatile

# Database (Optional - can skip for basic testing)
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=evolving_agent

# Redis (Optional - needed for Celery background tasks)
REDIS_HOST=localhost
REDIS_PORT=6379
```

---

### Step 5: Run the System

#### Option A: Basic Run (No Database/Redis)

Create a simple test file `test_agent.py`:

```python
import os
os.environ["GROQ_API_KEY"] = "gsk_your_key_here"

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Test the agent
response = llm.invoke([
    HumanMessage(content="Explain self-learning AI in simple terms")
])

print("Agent Response:", response.content)
```

Run it:
```bash
python test_agent.py
```

#### Option B: Full System with FastAPI

1. **Start FastAPI server:**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

2. **Access API Documentation:**
```
http://localhost:8000/docs
```

3. **Test API:**
```bash
curl -X POST "http://localhost:8000/api/agent/initialize" \
  -H "Content-Type: application/json" \
  -d '{"task_type": "learning", "config": {}}'
```

#### Option C: Full Stack with Docker (Recommended)

```bash
# Make sure Docker is installed
docker --version

# Set your Groq API key in .env
echo "GROQ_API_KEY=gsk_your_key_here" >> .env

# Start all services (FastAPI, PostgreSQL, Redis, Celery)
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f api

# Access services:
# - API: http://localhost:8000/docs
# - Dashboard: http://localhost:8501
# - Flower (Celery): http://localhost:5555
```

---

## 📋 Available Groq Models

Choose one for `GROQ_MODEL` in `.env`:

| Model | Speed | Quality | Best For |
|-------|-------|---------|----------|
| `llama-3.3-70b-versatile` | ⚡⚡ | ⭐⭐⭐⭐⭐ | **General purpose (Recommended)** |
| `llama-3.1-8b-instant` | ⚡⚡⚡⚡⚡ | ⭐⭐⭐ | Fast responses |
| `mixtral-8x7b-32768` | ⚡⚡ | ⭐⭐⭐⭐ | Long contexts (32K tokens) |
| `gemma-7b-it` | ⚡⚡⚡ | ⭐⭐⭐ | Lightweight tasks |
| `llama-3-groq-70b-tool-use` | ⚡⚡ | ⭐⭐⭐⭐⭐ | Function calling, APIs |

---

## 🧪 Quick Test Examples

### Test 1: Simple Agent Interaction

```python
import httpx

# Initialize agent
response = httpx.post(
    "http://localhost:8000/api/agent/initialize",
    json={"task_type": "classification"}
)
agent_id = response.json()["agent_id"]
print(f"Agent created: {agent_id}")

# Interact with agent
response = httpx.post(
    "http://localhost:8000/api/agent/interact",
    json={
        "agent_id": agent_id,
        "input": "Teach me about reinforcement learning"
    }
)
print(response.json()["response"])
```

### Test 2: Check Agent Status

```python
import httpx

response = httpx.get(f"http://localhost:8000/api/agent/status/{agent_id}")
print(response.json())
```

### Test 3: Trigger Training

```python
import httpx

response = httpx.post(
    "http://localhost:8000/api/training/trigger",
    json={
        "agent_id": agent_id,
        "training_type": "incremental",
        "epochs": 10
    }
)
task_id = response.json()["task_id"]
print(f"Training started: {task_id}")
```

---

## 🔧 Troubleshooting

### Error: "GROQ_API_KEY not found"
**Solution**: Make sure `.env` file exists in project root with `GROQ_API_KEY=gsk_...`

### Error: "ModuleNotFoundError: No module named 'langchain_groq'"
**Solution**: 
```bash
pip install langchain-groq
```

### Error: "Connection refused" (PostgreSQL)
**Solution**: Either:
1. Install and start PostgreSQL locally
2. Use Docker Compose (includes PostgreSQL)
3. Comment out database code for basic testing

### Error: "Connection refused" (Redis)
**Solution**: Either:
1. Install and start Redis locally
2. Use Docker Compose (includes Redis)
3. Skip Celery tasks for basic testing

---

## 📊 System Requirements

### Minimal (Basic Testing)
- Python 3.11+
- 2GB RAM
- Groq API Key (FREE)

### Recommended (Full Features)
- Python 3.11+
- 8GB RAM
- Docker & Docker Compose
- Groq API Key (FREE)
- PostgreSQL 14+
- Redis 7+

---

## 🎯 What You Can Do

✅ **Create Self-Learning Agents** - Agents that improve from experience
✅ **Continuous Learning** - Real-time learning from interactions
✅ **Reinforcement Learning** - PPO-based training
✅ **Meta-Learning** - Fast adaptation with MAML
✅ **Neural Architecture Search** - Auto-optimize model architectures
✅ **Memory Management** - Store and retrieve experiences
✅ **Background Training** - Non-blocking model updates
✅ **Performance Monitoring** - Track agent improvement
✅ **API Integration** - RESTful API for all operations

---

## 🆓 Cost Analysis

### Using Groq (Recommended)
- **Free Tier**: Generous limits for development
- **Speed**: 10-100x faster than alternatives
- **Cost**: Much cheaper than OpenAI

### Using OpenAI (Previous Version)
- Required paid API key
- Slower inference
- Higher costs per token

**Groq saves you money and gives faster responses!**

---

## 📚 Next Steps

1. ✅ Get Groq API key
2. ✅ Install dependencies
3. ✅ Run basic test
4. ✅ Try FastAPI endpoints
5. ✅ Explore LangGraph workflows
6. ✅ Customize for your use case
7. ✅ Deploy to production

---

## 🤝 Support

If you encounter issues:

1. **Check Groq Console**: https://console.groq.com/
2. **Verify API Key**: Make sure it starts with `gsk_`
3. **Check Dependencies**: Run `pip list | grep groq`
4. **Review Logs**: Check terminal output for errors
5. **Test API**: Visit `http://localhost:8000/docs`

---

## 🎉 You're Ready!

Your self-evolving AI agent system is now configured with:
- ✅ Groq API for fast LLM inference
- ✅ LangChain for orchestration
- ✅ LangGraph for workflows
- ✅ FastAPI for REST API
- ✅ Optional PostgreSQL for persistence
- ✅ Optional Celery for background tasks

Start building autonomous AI agents! 🚀
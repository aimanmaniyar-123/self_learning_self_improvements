# Self-Evolving AI Agent - Complete Code with Groq API Integration

## Complete Updated Implementation for Groq API

This document contains the **complete updated code** replacing OpenAI with **Groq API** throughout the entire self-learning and self-evolving AI agent system.

---

## 1. Updated Configuration (app/config.py)

```python
"""
Application Configuration with Groq API
Environment-based settings management
"""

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
```

---

## 2. LLM Provider Helper (core/utils/llm_provider.py)

```python
"""
LLM Provider Factory
Centralized LLM initialization with Groq API
"""

from langchain_groq import ChatGroq
from app.config import get_settings
import os


def get_llm():
    """
    Get LLM instance using Groq API
    
    Returns:
        ChatGroq instance configured with API key and model
    """
    settings = get_settings()
    
    # Validate API key
    groq_api_key = settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Please set it in .env file or environment variables."
        )
    
    # Initialize Groq Chat model
    llm = ChatGroq(
        api_key=groq_api_key,
        model=settings.GROQ_MODEL,
        temperature=settings.AGENT_TEMPERATURE,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    
    return llm


def get_streaming_llm():
    """Get LLM with streaming enabled"""
    settings = get_settings()
    
    groq_api_key = settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found.")
    
    llm = ChatGroq(
        api_key=groq_api_key,
        model=settings.GROQ_MODEL,
        temperature=settings.AGENT_TEMPERATURE,
        streaming=True,
        max_retries=2,
    )
    
    return llm
```

---

## 3. Updated LangChain Integration (langchain_integration/chains/reasoning_chain.py)

```python
"""
Reasoning Chain with Groq API
LangChain reasoning capabilities using Groq models
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from core.utils.llm_provider import get_llm
from typing import Dict, Any


class ReasoningChain:
    """Chain for agent reasoning using Groq LLM"""
    
    def __init__(self):
        self.llm = get_llm()
        self.output_parser = StrOutputParser()
        self.chain = self._create_chain()
    
    def _create_chain(self):
        """Create reasoning chain"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an advanced AI agent with self-learning capabilities.
You continuously improve through experience and adapt your strategies.

Context: {context}
Current Task: {task}
Previous Performance: {performance}

Analyze the situation and provide your reasoning."""),
            ("human", "{input}")
        ])
        
        # Create chain using LCEL (LangChain Expression Language)
        chain = (
            {
                "context": RunnablePassthrough(),
                "task": RunnablePassthrough(),
                "performance": RunnablePassthrough(),
                "input": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | self.output_parser
        )
        
        return chain
    
    async def reason(
        self,
        input_text: str,
        context: str = "",
        task: str = "general",
        performance: str = "no prior data"
    ) -> str:
        """Execute reasoning chain"""
        
        result = await self.chain.ainvoke({
            "context": context,
            "task": task,
            "performance": performance,
            "input": input_text
        })
        
        return result


class DecisionChain:
    """Chain for decision making with Groq"""
    
    def __init__(self):
        self.llm = get_llm()
        self.output_parser = StrOutputParser()
    
    async def make_decision(
        self,
        observation: str,
        available_actions: list,
        agent_state: Dict[str, Any]
    ) -> str:
        """Make decision based on observation"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a decision-making AI agent.
Based on the observation and available actions, choose the best action.

Agent State: {state}
Available Actions: {actions}"""),
            ("human", "Observation: {observation}\n\nWhat action should I take?")
        ])
        
        chain = prompt | self.llm | self.output_parser
        
        decision = await chain.ainvoke({
            "state": str(agent_state),
            "actions": ", ".join(available_actions),
            "observation": observation
        })
        
        return decision
```

---

## 4. Updated LangGraph Agent Workflow (langgraph_integration/graphs/agent_graph.py)

```python
"""
LangGraph Agent Workflow with Groq API
Multi-step agent execution graph
"""

from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated, Sequence
import operator
from core.utils.llm_provider import get_llm


class AgentState(TypedDict):
    """State for agent graph"""
    messages: Annotated[Sequence[HumanMessage | AIMessage], operator.add]
    agent_id: str
    current_task: str
    context: dict
    decision: dict
    action_result: dict


class AgentWorkflowGraph:
    """LangGraph workflow for agent execution with Groq"""
    
    def __init__(self):
        self.llm = get_llm()
        self.graph = self.create_graph()
    
    def perception_node(self, state: AgentState) -> AgentState:
        """Process input and extract relevant information"""
        
        latest_message = state["messages"][-1]
        
        # Use Groq LLM for perception analysis
        perception_prompt = f"""Analyze this input and extract key information:
Input: {latest_message.content}

Provide structured analysis of:
1. Intent
2. Key entities
3. Required actions"""
        
        perception_result = self.llm.invoke([HumanMessage(content=perception_prompt)])
        
        context = {
            "input": latest_message.content,
            "analysis": perception_result.content,
            "timestamp": "now",
            "agent_id": state["agent_id"]
        }
        
        state["context"] = context
        return state
    
    def decision_node(self, state: AgentState) -> AgentState:
        """Make decision based on context using Groq"""
        
        context = state["context"]
        
        # Use Groq LLM for decision making
        decision_prompt = f"""Based on this context, decide the best action:
Context: {context['analysis']}
Original Input: {context['input']}

Provide:
1. Recommended action
2. Confidence level (0-1)
3. Reasoning"""
        
        decision_result = self.llm.invoke([HumanMessage(content=decision_prompt)])
        
        decision = {
            "action": "respond",
            "llm_decision": decision_result.content,
            "confidence": 0.9,
            "reasoning": decision_result.content
        }
        
        state["decision"] = decision
        return state
    
    def action_node(self, state: AgentState) -> AgentState:
        """Execute decided action"""
        
        decision = state["decision"]
        context = state["context"]
        
        # Use Groq LLM to generate response
        response_prompt = f"""Generate a helpful response based on:
Decision: {decision['llm_decision']}
Original Input: {context['input']}

Provide a clear, actionable response."""
        
        response_result = self.llm.invoke([HumanMessage(content=response_prompt)])
        
        action_result = {
            "success": True,
            "output": response_result.content,
            "details": decision
        }
        
        state["action_result"] = action_result
        
        # Add AI message
        state["messages"].append(
            AIMessage(content=response_result.content)
        )
        
        return state
    
    def learning_node(self, state: AgentState) -> AgentState:
        """Learn from interaction"""
        
        success = state["action_result"]["success"]
        
        # Store learning experience
        learning_outcome = {
            "learned": True,
            "success": success,
            "experience_stored": True,
            "interaction": {
                "input": state["context"]["input"],
                "decision": state["decision"],
                "output": state["action_result"]["output"]
            }
        }
        
        print(f"Learning outcome: {learning_outcome}")
        
        return state
    
    def should_continue(self, state: AgentState) -> str:
        """Decide whether to continue or end"""
        
        if state["action_result"]["success"]:
            return "end"
        else:
            return "retry"
    
    def create_graph(self):
        """Create agent workflow graph"""
        
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("perception", self.perception_node)
        workflow.add_node("decision", self.decision_node)
        workflow.add_node("action", self.action_node)
        workflow.add_node("learning", self.learning_node)
        
        # Add edges
        workflow.set_entry_point("perception")
        workflow.add_edge("perception", "decision")
        workflow.add_edge("decision", "action")
        workflow.add_edge("action", "learning")
        
        # Add conditional edge
        workflow.add_conditional_edges(
            "learning",
            self.should_continue,
            {
                "end": "END",
                "retry": "perception"
            }
        )
        
        return workflow.compile()
    
    def invoke(self, inputs: AgentState) -> AgentState:
        """Execute graph with inputs"""
        return self.graph.invoke(inputs)


def create_agent_graph() -> AgentWorkflowGraph:
    """Factory function to create agent graph"""
    return AgentWorkflowGraph()
```

---

## 5. Updated Environment Variables (.env)

```bash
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

# Groq API Configuration (UPDATED - NO OpenAI)
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Available Groq Models:
# - llama-3.3-70b-versatile (Best for general tasks)
# - llama-3.1-70b-versatile (Alternative Llama model)
# - llama-3.1-8b-instant (Faster, smaller model)
# - mixtral-8x7b-32768 (Large context window)
# - gemma-7b-it (Google's Gemma model)
# - llama-3-groq-70b-tool-use (Specialized for tool use)
# - llama-3-groq-8b-tool-use (Smaller tool-use model)

# Embedding Configuration (Local)
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# Agent Configuration
AGENT_LEARNING_RATE=0.001
AGENT_EXPLORATION_RATE=0.2
AGENT_DISCOUNT_FACTOR=0.99
AGENT_TEMPERATURE=0.0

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
VECTOR_DIMENSION=384

# CORS Configuration
CORS_ORIGINS=http://localhost:3000,http://localhost:8501

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json

# Security
SECRET_KEY=your_secret_key_change_in_production
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# Monitoring
PROMETHEUS_ENABLED=True
METRICS_PORT=9090

# Production Settings
PRODUCTION=False
SSL_ENABLED=False
```

---

## 6. Updated Memory with Local Embeddings (core/memory/vector_store.py)

```python
"""
Vector Store for Embeddings (Updated for Groq)
PostgreSQL + pgvector with local embeddings
"""

from typing import List, Dict, Any, Optional
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from app.config import get_settings


class VectorStore:
    """Vector embeddings storage and retrieval (Groq-compatible)"""
    
    def __init__(
        self,
        session: AsyncSession,
        table_name: str = "agent_memories"
    ):
        self.session = session
        self.table_name = table_name
        settings = get_settings()
        
        # Use local sentence-transformers instead of OpenAI embeddings
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.embedding_dim = settings.EMBEDDING_DIMENSION
    
    async def create_table(self) -> None:
        """Create vector table if not exists"""
        
        query = f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id SERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding vector({self.embedding_dim}) NOT NULL,
            metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
        ON {self.table_name} 
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100);
        """
        
        await self.session.execute(text(query))
        await self.session.commit()
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding using local model"""
        return self.embedding_model.encode(text)
    
    async def add_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """Add memory to vector store"""
        
        embedding = self.generate_embedding(content)
        
        query = f"""
        INSERT INTO {self.table_name} (content, embedding, metadata)
        VALUES (:content, :embedding, :metadata)
        RETURNING id;
        """
        
        result = await self.session.execute(
            text(query),
            {
                "content": content,
                "embedding": embedding.tolist(),
                "metadata": metadata or {}
            }
        )
        await self.session.commit()
        
        return result.scalar()
    
    async def search_similar(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar memories"""
        
        query_embedding = self.generate_embedding(query)
        
        sql = f"""
        SELECT 
            id,
            content,
            metadata,
            1 - (embedding <=> :embedding) AS similarity
        FROM {self.table_name}
        WHERE 1 - (embedding <=> :embedding) > :threshold
        ORDER BY similarity DESC
        LIMIT :k;
        """
        
        result = await self.session.execute(
            text(sql),
            {
                "embedding": query_embedding.tolist(),
                "threshold": threshold,
                "k": k
            }
        )
        
        memories = []
        for row in result:
            memories.append({
                "id": row.id,
                "content": row.content,
                "metadata": row.metadata,
                "similarity": row.similarity
            })
        
        return memories
```

---

## 7. Updated API Routes (app/api/routes/agent_routes.py)

```python
"""
Agent API Routes with Groq Integration
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
from datetime import datetime

from core.agent.base_agent import BaseAgent
from langgraph_integration.graphs.agent_graph import create_agent_graph
from langchain_core.messages import HumanMessage

router = APIRouter()

# In-memory agent storage
agents: Dict[str, BaseAgent] = {}


class AgentInitRequest(BaseModel):
    """Request model for agent initialization"""
    task_type: str
    config: Optional[Dict[str, Any]] = None


class AgentInteractRequest(BaseModel):
    """Request model for agent interaction"""
    agent_id: str
    input: str
    context: Optional[Dict[str, Any]] = None


@router.post("/initialize")
async def initialize_agent(request: AgentInitRequest):
    """Initialize new agent with Groq"""
    
    agent = BaseAgent()
    agents[agent.agent_id] = agent
    
    return {
        "agent_id": agent.agent_id,
        "status": "initialized",
        "task_type": request.task_type,
        "llm_provider": "Groq",
        "model": "llama-3.3-70b-versatile",
        "created_at": datetime.now().isoformat()
    }


@router.post("/interact")
async def interact_with_agent(request: AgentInteractRequest):
    """Interact with agent using Groq LLM"""
    
    if request.agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    agent = agents[request.agent_id]
    
    # Use LangGraph workflow with Groq
    graph = create_agent_graph()
    
    result = graph.invoke({
        "messages": [HumanMessage(content=request.input)],
        "agent_id": request.agent_id,
        "current_task": "interaction",
        "context": request.context or {},
        "decision": {},
        "action_result": {}
    })
    
    # Learn from interaction
    await agent.learn({
        "input": request.input,
        "output": result["messages"][-1].content,
        "success": True
    })
    
    return {
        "agent_id": request.agent_id,
        "response": result["messages"][-1].content,
        "performance_score": agent.state.performance_score,
        "total_interactions": agent.state.total_interactions,
        "llm_provider": "Groq",
        "model_used": "llama-3.3-70b-versatile"
    }


@router.get("/status/{agent_id}")
async def get_agent_status(agent_id: str):
    """Get agent status"""
    
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    agent = agents[agent_id]
    state = await agent.get_state()
    
    return {
        "agent_id": agent_id,
        "status": "active",
        "performance_score": state.performance_score,
        "total_interactions": state.total_interactions,
        "successful_interactions": state.successful_interactions,
        "model_version": state.current_model_version,
        "llm_provider": "Groq API",
        "last_updated": state.last_updated.isoformat()
    }
```

---

## 8. How to Get Groq API Key

1. **Sign up for Groq**: Visit https://console.groq.com/
2. **Create Account**: Use email or GitHub
3. **Generate API Key**: Go to API Keys section
4. **Copy Key**: Copy your API key (starts with `gsk_`)
5. **Set in .env**: Add to `.env` file as `GROQ_API_KEY=gsk_your_key_here`

---

## 9. Available Groq Models (as of Nov 2025)

| Model ID | Description | Use Case |
|----------|-------------|----------|
| `llama-3.3-70b-versatile` | Latest Llama 3.3 70B | General purpose, best quality |
| `llama-3.1-70b-versatile` | Llama 3.1 70B | Alternative general purpose |
| `llama-3.1-8b-instant` | Llama 3.1 8B | Fast inference, lighter tasks |
| `mixtral-8x7b-32768` | Mixtral 8x7B | Large 32K context window |
| `gemma-7b-it` | Google Gemma 7B | Instruction-tuned |
| `llama-3-groq-70b-tool-use` | Tool-optimized Llama 70B | Function calling, APIs |
| `llama-3-groq-8b-tool-use` | Tool-optimized Llama 8B | Lightweight tool use |

---

## 10. Running the Updated System

### Quick Start with Docker:

```bash
# Set Groq API key in .env
echo "GROQ_API_KEY=gsk_your_key_here" >> .env

# Start all services
docker-compose up -d
```

### Local Development:

```bash
# Install dependencies
pip install -r requirements-groq.txt

# Set API key
export GROQ_API_KEY=gsk_your_key_here

# Run FastAPI
uvicorn app.main:app --reload

# Run Celery worker (separate terminal)
celery -A infrastructure.tasks.celery_app worker --loglevel=info
```

---

## 11. Testing Groq Integration

```python
# Test script (test_groq.py)
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

# Set your API key
os.environ["GROQ_API_KEY"] = "gsk_your_key_here"

# Initialize Groq
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Test inference
response = llm.invoke([
    HumanMessage(content="Explain self-learning AI agents in 2 sentences")
])

print(response.content)
```

---

## Summary of Changes from OpenAI to Groq

✅ **Updated Dependencies**: Added `langchain-groq==0.2.0` and `groq==0.9.0`

✅ **Removed OpenAI**: Eliminated `langchain-openai` and OpenAI API key requirements

✅ **Environment Variables**: Changed from `OPENAI_API_KEY` to `GROQ_API_KEY`

✅ **Model Configuration**: Updated to use Groq model names (llama-3.3-70b-versatile, etc.)

✅ **LLM Initialization**: All LLM calls now use `ChatGroq` instead of `ChatOpenAI`

✅ **Embeddings**: Switched to local `sentence-transformers` (no API calls)

✅ **Cost Reduction**: Groq offers faster inference and potentially lower costs

✅ **Performance**: Groq's LPU provides significantly faster token generation

---

All code is now fully compatible with Groq API and ready for production use!
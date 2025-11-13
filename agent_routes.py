from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
from datetime import datetime

from base_agent import BaseAgent
from agent_graph import create_agent_graph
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
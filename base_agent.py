from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid
import numpy as np


@dataclass
class AgentState:
    """Agent state representation"""
    agent_id: str
    current_task: Optional[str] = None
    performance_score: float = 0.0
    total_interactions: int = 0
    successful_interactions: int = 0
    current_model_version: str = "1.0.0"
    last_updated: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    """Base agent with core capabilities"""
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        learning_rate: float = 0.001,
        exploration_rate: float = 0.2
    ):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.state = AgentState(agent_id=self.agent_id)
        
    async def perceive(self, observation: Any) -> Dict[str, Any]:
        """Process environmental observation"""
        return {
            "observation": observation,
            "timestamp": datetime.now(),
            "agent_id": self.agent_id
        }
    
    async def decide(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """Make decision based on perception"""
        # Implement decision logic
        decision = {
            "action": "process",
            "confidence": 0.85,
            "reasoning": "Base decision logic"
        }
        return decision
    
    async def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        """Execute decision"""
        result = {
            "action_taken": decision["action"],
            "success": True,
            "output": None
        }
        return result
    
    async def learn(self, experience: Dict[str, Any]) -> None:
        """Learn from experience"""
        self.state.total_interactions += 1
        if experience.get("success", False):
            self.state.successful_interactions += 1
        
        # Update performance score
        self.state.performance_score = (
            self.state.successful_interactions / self.state.total_interactions
        ) if self.state.total_interactions > 0 else 0.0
    
    async def get_state(self) -> AgentState:
        """Get current agent state"""
        return self.state
    
    async def update_state(self, updates: Dict[str, Any]) -> None:
        """Update agent state"""
        for key, value in updates.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)
        self.state.last_updated = datetime.now()
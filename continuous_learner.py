from typing import Any, Dict, List, Optional
import numpy as np
from collections import deque
import asyncio


class ContinuousLearner:
    """Continuous learning implementation"""
    
    def __init__(
        self,
        buffer_size: int = 10000,
        batch_size: int = 32,
        update_frequency: int = 10
    ):
        self.experience_buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.update_counter = 0
        
    async def add_experience(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool
    ) -> None:
        """Add experience to buffer"""
        experience = {
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done
        }
        self.experience_buffer.append(experience)
        
        # Trigger learning if enough experiences
        self.update_counter += 1
        if self.update_counter >= self.update_frequency:
            await self.learn_from_buffer()
            self.update_counter = 0
    
    async def learn_from_buffer(self) -> Dict[str, float]:
        """Learn from experience buffer"""
        if len(self.experience_buffer) < self.batch_size:
            return {"status": "insufficient_data"}
        
        # Sample batch
        batch_indices = np.random.choice(
            len(self.experience_buffer),
            self.batch_size,
            replace=False
        )
        batch = [self.experience_buffer[i] for i in batch_indices]
        
        # Compute updates (simplified)
        total_reward = sum(exp["reward"] for exp in batch)
        avg_reward = total_reward / len(batch)
        
        return {
            "batch_size": len(batch),
            "avg_reward": avg_reward,
            "buffer_size": len(self.experience_buffer)
        }
    
    async def get_buffer_stats(self) -> Dict[str, Any]:
        """Get buffer statistics"""
        if not self.experience_buffer:
            return {"size": 0, "avg_reward": 0.0}
        
        rewards = [exp["reward"] for exp in self.experience_buffer]
        return {
            "size": len(self.experience_buffer),
            "avg_reward": np.mean(rewards),
            "max_reward": np.max(rewards),
            "min_reward": np.min(rewards)
        }
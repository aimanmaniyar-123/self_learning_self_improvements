import torch
import torch.nn as nn
from typing import List, Dict, Tuple
import copy


class MAMLModel(nn.Module):
    """Simple neural network for MAML"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.layers(x)


class MAML:
    """Model-Agnostic Meta-Learning"""
    
    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        meta_lr: float = 0.001,
        inner_steps: int = 5
    ):
        self.model = model
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        self.inner_steps = inner_steps
        self.meta_optimizer = torch.optim.Adam(self.model.parameters(), lr=meta_lr)
    
    def inner_loop(
        self,
        task_data: Dict[str, torch.Tensor],
        task_model: nn.Module
    ) -> nn.Module:
        """Perform inner loop adaptation for a task"""
        
        criterion = nn.MSELoss()
        
        for _ in range(self.inner_steps):
            # Forward pass
            predictions = task_model(task_data["x_train"])
            loss = criterion(predictions, task_data["y_train"])
            
            # Compute gradients
            grads = torch.autograd.grad(
                loss,
                task_model.parameters(),
                create_graph=True
            )
            
            # Update model parameters
            for param, grad in zip(task_model.parameters(), grads):
                param.data = param.data - self.inner_lr * grad
        
        return task_model
    
    def meta_train_step(
        self,
        tasks: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, float]:
        """Perform one meta-training step"""
        
        meta_loss = 0.0
        criterion = nn.MSELoss()
        
        for task in tasks:
            # Clone model for task-specific adaptation
            task_model = copy.deepcopy(self.model)
            
            # Inner loop: adapt to task
            adapted_model = self.inner_loop(task, task_model)
            
            # Evaluate on test data
            test_predictions = adapted_model(task["x_test"])
            task_loss = criterion(test_predictions, task["y_test"])
            meta_loss += task_loss
        
        # Meta-optimization step
        meta_loss = meta_loss / len(tasks)
        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        self.meta_optimizer.step()
        
        return {"meta_loss": meta_loss.item()}
    
    def adapt_to_new_task(
        self,
        task_data: Dict[str, torch.Tensor],
        num_steps: int = 5
    ) -> nn.Module:
        """Quickly adapt to a new task"""
        
        adapted_model = copy.deepcopy(self.model)
        adapted_model = self.inner_loop(task_data, adapted_model)
        
        return adapted_model
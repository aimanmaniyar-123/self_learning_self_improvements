from typing import List, Dict, Any, Tuple
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass


@dataclass
class SearchSpace:
    """Define architecture search space"""
    layer_types: List[str] = None
    num_layers_range: Tuple[int, int] = (2, 10)
    hidden_dims: List[int] = None
    activations: List[str] = None
    
    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = ["linear", "conv", "residual"]
        if self.hidden_dims is None:
            self.hidden_dims = [64, 128, 256, 512]
        if self.activations is None:
            self.activations = ["relu", "tanh", "sigmoid"]


class ArchitectureSearcher:
    """Neural Architecture Search implementation"""
    
    def __init__(self, search_space: SearchSpace):
        self.search_space = search_space
        self.architecture_history = []
        self.performance_history = []
    
    def generate_architecture(self) -> Dict[str, Any]:
        """Generate random architecture from search space"""
        
        num_layers = np.random.randint(
            self.search_space.num_layers_range[0],
            self.search_space.num_layers_range[1]
        )
        
        layers = []
        for i in range(num_layers):
            layer = {
                "type": np.random.choice(self.search_space.layer_types),
                "hidden_dim": np.random.choice(self.search_space.hidden_dims),
                "activation": np.random.choice(self.search_space.activations)
            }
            layers.append(layer)
        
        return {
            "num_layers": num_layers,
            "layers": layers,
            "architecture_id": len(self.architecture_history)
        }
    
    def build_model(self, architecture: Dict[str, Any], input_dim: int, output_dim: int) -> nn.Module:
        """Build PyTorch model from architecture specification"""
        
        layers = []
        current_dim = input_dim
        
        for layer_spec in architecture["layers"]:
            hidden_dim = layer_spec["hidden_dim"]
            
            # Add layer
            layers.append(nn.Linear(current_dim, hidden_dim))
            
            # Add activation
            if layer_spec["activation"] == "relu":
                layers.append(nn.ReLU())
            elif layer_spec["activation"] == "tanh":
                layers.append(nn.Tanh())
            elif layer_spec["activation"] == "sigmoid":
                layers.append(nn.Sigmoid())
            
            current_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(current_dim, output_dim))
        
        return nn.Sequential(*layers)
    
    def evaluate_architecture(
        self,
        architecture: Dict[str, Any],
        train_data: Tuple[torch.Tensor, torch.Tensor],
        val_data: Tuple[torch.Tensor, torch.Tensor],
        epochs: int = 10
    ) -> float:
        """Train and evaluate an architecture"""
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Build model
        model = self.build_model(architecture, X_train.shape[1], y_train.shape[1])
        
        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            predictions = model(X_train)
            loss = criterion(predictions, y_train)
            loss.backward()
            optimizer.step()
        
        # Evaluation
        with torch.no_grad():
            val_predictions = model(X_val)
            val_loss = criterion(val_predictions, y_val)
        
        performance = -val_loss.item()  # Negative loss as performance score
        
        # Store results
        self.architecture_history.append(architecture)
        self.performance_history.append(performance)
        
        return performance
    
    def search(
        self,
        train_data: Tuple[torch.Tensor, torch.Tensor],
        val_data: Tuple[torch.Tensor, torch.Tensor],
        num_architectures: int = 50,
        epochs_per_architecture: int = 10
    ) -> Dict[str, Any]:
        """Perform architecture search"""
        
        best_architecture = None
        best_performance = float('-inf')
        
        for i in range(num_architectures):
            # Generate and evaluate architecture
            architecture = self.generate_architecture()
            performance = self.evaluate_architecture(
                architecture,
                train_data,
                val_data,
                epochs_per_architecture
            )
            
            # Track best
            if performance > best_performance:
                best_performance = performance
                best_architecture = architecture
            
            print(f"Architecture {i+1}/{num_architectures}: Performance = {performance:.4f}")
        
        return {
            "best_architecture": best_architecture,
            "best_performance": best_performance,
            "search_history": {
                "architectures": self.architecture_history,
                "performances": self.performance_history
            }
        }
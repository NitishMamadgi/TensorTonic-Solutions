import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.hidden_size = hidden_size
        self.out_features = out_features

        self.h1 = nn.Linear(self.in_features, self.hidden_size, bias=True)
        self.h2 = nn.Linear(self.hidden_size, self.out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, out_features).
        """
        x = self.h1(x)
        x = torch.relu(x)
        x = self.h2(x)
        return x 
        

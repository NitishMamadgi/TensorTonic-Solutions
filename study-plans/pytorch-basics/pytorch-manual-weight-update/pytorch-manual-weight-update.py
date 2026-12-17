import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float: 
    """
    Returns the pre-update batch loss as a Python float.
    """
    model.train()
    y_hat = model(X)
    loss = criterion(y_hat, y)

    loss.backward()
    
    with torch.no_grad():
        for i in model.parameters():
            i -= lr * i.grad
    
        model.zero_grad()

    return loss.item()
    
    

import torch

def compute_gradient(values: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 gradient tensor with the same shape as values.
    """
    x = values.requires_grad_()
    y = torch.sum(x**3 + 2*x) 
    y.backward()

    return x.grad.to(torch.float32)


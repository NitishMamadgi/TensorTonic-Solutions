import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    if method=="relu":
        result = torch.clamp(x, 0)

    elif method=="sigmoid":
        result = 1/(1 + torch.exp(-1*x))

    elif method=="tanh":
        z = torch.exp(-2.0 * torch.abs(x))
        result = torch.sign(x) * (1.0 - z) / (1.0 + z)

    elif method=="leaky_relu":
        result = torch.where(x>0, x, 0.01*x)

    return result.to(torch.float32)

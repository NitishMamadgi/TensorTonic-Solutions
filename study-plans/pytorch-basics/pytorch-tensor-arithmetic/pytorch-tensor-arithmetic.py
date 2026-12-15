import torch

def tensor_op(x: torch.Tensor, y: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the operation result as a float32 tensor.
    """
    if op=="add":
        return torch.add(x, y).to(torch.float32)

    elif op=="multiply":
        return (x*y).to(torch.float32)

    elif op=="power":
        return (x**y).to(torch.float32)

    elif op=="max":
        return torch.maximum(x,y).to(torch.float32)

    elif op=="matmul":
        return (x@y).to(torch.float32)

    else:
        raise ValueError()

        

import torch

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> torch.Tensor:
    """
    Returns a scalar float32 loss tensor connected to pred.
    """
    if method == "mse":
        return torch.mean((target - pred) ** 2)

    if method=="cross_entropy":
        #pred shape -> (N, C)   target shape -> (N,)
        pred = pred - torch.max(pred, dim=1, keepdim=True).values
        exps = torch.log(torch.sum(torch.exp(pred), dim=1))   #(N,)
        correct_logits = pred[torch.arange(pred.shape[0]), target] #(N,)
        return torch.mean(exps - correct_logits)

    if method=="huber":
        error = pred - target  #(N,)
        L = torch.where(torch.abs(error)<=delta, 0.5 * (error ** 2), delta * (torch.abs(error) - (0.5 * delta)))
        return torch.mean(L)
    

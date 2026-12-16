import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    mx = torch.max(logits, dim=1, keepdim=True).values
    logits = logits - mx   #finite
    num = torch.exp(logits)
    den = torch.sum(num, dim=1, keepdim=True)
    softmax = num/den
    return softmax

import torch

def ones(n: int) -> torch.Tensor:
    """Return a length-n float vector of ones without calling torch.ones."""
    ls = []
    for i in range(n):
        ls.append(1)
    
    return torch.tensor(ls) 

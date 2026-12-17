import torch

def vector_sum(a: torch.Tensor):
    """Sum elements of a via a dot product with a ones vector (no torch.sum)."""
    ones = (torch.arange(a.shape[0]) >= 0).to(a.dtype)
    return torch.dot(a, ones)

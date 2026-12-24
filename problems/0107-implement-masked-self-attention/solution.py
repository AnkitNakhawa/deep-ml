import torch
import math

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked self-attention.
    """
    d_k = K.shape[1]
    K_T = torch.transpose(K, 0, 1)
    attention = (torch.matmul(Q, K_T) / math.sqrt(d_k))

    masked_attention = attention + mask
    output = torch.matmul(torch.softmax(masked_attention, axis=1), V)

    return output


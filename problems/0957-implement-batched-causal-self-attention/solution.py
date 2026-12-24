import numpy as np

def batched_causal_self_attention(X, W_query, W_key, W_value):
    """
    Batched causal self-attention.

    Args:
        X: nested list of shape (B, T, d_in)
        W_query, W_key, W_value: nested lists of shape (d_in, d_out)

    Returns:
        Nested list of shape (B, T, d_out) -- the context vectors.
    """
    X = np.array(X, dtype=float)
    W_query = np.array(W_query, dtype=float)
    W_key = np.array(W_key, dtype=float)
    W_value = np.array(W_value, dtype=float)


    Q = X @ W_query # --> (B, T, d_out)
    K = X @ W_key
    V = X @ W_value

    K_T = np.transpose(K, axes=(0, 2, 1)) # --> (B, d_out, T)
    d_out = Q.shape[2]

    dp_attention = Q @ K_T / np.sqrt(d_out) # --> (B, T, T)
    mask = np.triu(np.ones((dp_attention.shape[1], dp_attention.shape[2])), k=1)
    mask_attention = np.where(mask == 1, -np.inf, dp_attention)

    softmax_attention = np.exp(mask_attention) / np.sum(np.exp(mask_attention), axis=-1, keepdims=True)

    return softmax_attention @ V


import torch

def gradient_descent(X: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, 
                    learning_rate: float, n_epochs: int, 
                    batch_size: int = 1, method: str = 'batch') -> torch.Tensor:
    """
    Implements three variants of gradient descent: Batch, Stochastic, and Mini-Batch.
    Uses Mean Squared Error (MSE) as the loss function.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights as a tensor
    """
    X_T = torch.transpose(X, 0, 1)
    w = weights

    if method == 'batch':
        for _ in range(n_epochs):
            pred = torch.matmul(X, w)
            g = (2/X.shape[0]) * torch.matmul(X_T, (pred - y))
            w = w - (g * learning_rate)

    if method == 'stochastic':
        for _ in range(n_epochs):
            for i in range(X.shape[0]):
                cur_row = X[i]
                pred = torch.matmul(cur_row, w)
                g = 2 * X_T[:, i] * (pred - y[i])
                w = w - (g * learning_rate)

    if method == 'mini_batch':
        for _ in range(n_epochs):
            for batch in range(0, X.shape[0], batch_size):
                cur_rows = X[batch: batch+batch_size]
                pred = torch.matmul(cur_rows, w)
                g = (2/cur_rows.shape[0]) * torch.matmul(X_T[:, batch: batch+batch_size], pred - y[batch: batch+batch_size]) 
                w = w - (g * learning_rate)
    
    return w

    
                
             
    

        

    
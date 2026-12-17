import math

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    def sig(x_t):
        return 1 / (1 + math.exp(-x_t))


    return {
        "sigmoid" : (1 - sig(x)) * (sig(x)),
        "tanh" : 1 - math.tanh(x) ** 2,
        "relu" : 0 if x <= 0 else 1
    }
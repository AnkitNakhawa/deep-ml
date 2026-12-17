import numpy as np

def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.reshape(a.shape[0], 1) * b
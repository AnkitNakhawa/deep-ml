import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    exp_score = np.exp(scores - np.max(scores))
    return exp_score / np.sum(exp_score)
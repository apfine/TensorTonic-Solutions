import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    N , D = X.shape
    w = np.zeros(D)
    b = 0.0
    XT = np.ascontiguousarray(X.T)
    for _ in range(steps):
        p = _sigmoid( X@ w + b )
        error = p - y 
        scale = lr/N
        w = w - scale * (XT @ error)
        b = b - scale * float(error.sum())

    return (w , float(b))
        
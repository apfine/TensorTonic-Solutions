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
        dw = 1/N * XT @ error
        db = np.sum(1/N * error)
        w = w - lr*dw 
        b = b - lr * db 

    return (w , float(b))
        
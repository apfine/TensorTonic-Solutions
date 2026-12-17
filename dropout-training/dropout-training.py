import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x = np.asarray(x  , dtype = float)
    keep_prob = 1.0 - p 
    rand_vals = rng.random(x.shape) if rng is not None else np.random.random(x.shape)
    dropout_pattern = (rand_vals<keep_prob).astype(float)/keep_prob
    output = x * dropout_pattern
    return (output , dropout_pattern)
    
import numpy as np


def adagrad_step(
    w: list,
    g: list,
    G: list,
    lr: float = 0.01,
    eps: float = 1e-8,
) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    # Convert inputs to float NumPy arrays
    w = np.asarray(w, dtype=float)
    g = np.asarray(g, dtype=float)
    G = np.asarray(G, dtype=float)

    # 1. Accumulate the elementwise squared gradient
    new_G = G + g ** 2

    # 2. Update each parameter using the accumulated scaling
    new_w = w - lr * g / np.sqrt(new_G + eps)

    return {
        "new_w": new_w,
        "new_G": new_G,
    }
"""NumPy reference helpers shared by the test files."""

import numpy as np


def numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of the scalar function f at the array x."""
    grad = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[idx] += eps
        down[idx] -= eps
        grad[idx] = (f(up) - f(down)) / (2 * eps)
    return grad


def sum_to_shape(g, shape):
    """Independent reference for unbroadcast: sum the stretched axes, then fit the shape."""
    padded = (1,) * (g.ndim - len(shape)) + tuple(shape)
    axes = tuple(i for i, (p, s) in enumerate(zip(padded, g.shape)) if p == 1 and s != 1)
    return g.sum(axis=axes, keepdims=True).reshape(shape)

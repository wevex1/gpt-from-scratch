import numpy as np
from numpy.typing import ArrayLike

from autograd.tensor import Operand, Tensor


def _shift_by_max(logits: Operand, axis: int) -> Tensor:
    """Validate logits and subtract their max along `axis`, so exp cannot overflow."""
    if logits is None:
        raise TypeError("logits must not be None")

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)

    if logits.ndim < 1:
        raise ValueError("logits must have at least one dimension")

    return logits - np.max(logits.data, axis, keepdims=True)


def softmax(logits: Operand, axis: int = -1) -> Tensor:
    """Probabilities that sum to 1 along `axis`."""
    tensor = _shift_by_max(logits, axis)
    exp = tensor.exp()
    total = exp.sum(axis, keepdims=True)
    prob = exp / total

    return prob


def log_softmax(logits: Operand, axis: int = -1) -> Tensor:
    """Log of softmax along `axis`, computed without taking the log of a probability."""
    tensor = _shift_by_max(logits, axis)
    total = tensor.exp().sum(axis, keepdims=True)

    return tensor - total.log()


def mse_loss(pred: Operand, target: Operand) -> Tensor:
    """Mean squared error over all elements. `target` never receives a gradient."""
    if pred is None or target is None:
        raise TypeError("pred and target must not be None")

    if not isinstance(pred, Tensor):
        pred = Tensor(pred)

    if isinstance(target, Tensor):
        target = target.data

    target = Tensor(target)

    if pred.shape != target.shape or pred.data.size == 0:
        raise ValueError("pred and target must have the same non-empty shape")

    square = (pred - target) ** 2

    return square.mean()


def cross_entropy(logits: Operand, targets: ArrayLike) -> Tensor:
    """Mean negative log-probability of the target class; logits (N, C), targets (N,)."""
    if logits is None or targets is None:
        raise TypeError("logits and targets must not be None")

    targets = np.asarray(targets)
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("expected integers")

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)

    if logits.ndim != 2 or targets.shape != (logits.shape[0],) or logits.shape[0] == 0:
        raise ValueError("expected logits of shape (N, C) and targets of shape (N,) with N > 0")

    if np.any((targets < 0) | (targets >= logits.shape[1])):
        raise ValueError("targets must be in the range [0, C)")

    matrix = np.zeros(logits.shape)
    matrix[np.arange(len(targets)), targets] = 1

    entropy = -(matrix * log_softmax(logits)).sum() / len(targets)

    return entropy

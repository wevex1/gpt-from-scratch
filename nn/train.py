import gc

import numpy as np


def train_step(model, loss_fn, optimizer, x, y) -> float:
    """Do one full-batch update and return the loss measured before it."""
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()

    return float(loss.data)


def fit(model, loss_fn, optimizer, x, y, epochs) -> list[float]:
    """Run `epochs` training steps and return the loss of each, in order."""
    if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool):
        raise TypeError("epochs must be an integer")

    if epochs < 0:
        raise ValueError("epochs must not be negative")

    losses = []
    for _ in range(epochs):
        losses.append(train_step(model, loss_fn, optimizer, x, y))
        gc.collect()

    return losses

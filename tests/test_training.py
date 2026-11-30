"""Layer 2 tests, step 5: training loops (integration).

Contract
--------
There is no training function in the library. These tests build tiny models
from the Layer 2 pieces and write their own loops:

    from nn.module import Module
    from nn.linear import Linear
    from nn.losses import mse_loss, cross_entropy
    from nn.optim import SGD, Adam

Each loop iteration is: forward, loss, optimizer.zero_grad(), backward(),
optimizer.step(), gc.collect() (the repo's rule: the cyclic garbage
collector frees each finished graph).

Covered:
  1. XOR with Linear(2, 8) -> tanh -> Linear(8, 1), mse_loss and Adam: the
     loss falls below a safe threshold and all four predictions round to the
     right label.
  2. Linear regression with SGD (plain and with momentum) recovers a known
     W and b to tight tolerance.
  3. 3-class cross_entropy on well-separated blobs reaches 100% accuracy with
     Adam, and the loss decreases.
  4. The same seed twice gives identical final weights.
  5. Without zero_grad, param grads accumulate across backward() calls;
     Module.zero_grad() and optimizer.zero_grad() restart them.

All data and initial weights come from fixed seeds, and thresholds are loose
enough that the tests are not flaky.
"""

import gc

import numpy as np
import pytest

from nn.linear import Linear
from nn.losses import cross_entropy, mse_loss
from nn.module import Module
from nn.optim import SGD, Adam


# ------------------------------------------------------------------ helpers


@pytest.fixture(autouse=True)
def cheap_gc():
    """Freeze the objects that exist before the test so gc.collect() only scans
    what the training loop creates. Without this a full collection walks the
    whole pytest session on every iteration and takes tens of milliseconds.
    """
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


class MLP(Module):
    """Linear(in, hidden) -> tanh -> Linear(hidden, out)."""

    def __init__(self, n_in, n_hidden, n_out, rng):
        super().__init__()
        self.hidden = Linear(n_in, n_hidden, rng=rng)
        self.out = Linear(n_hidden, n_out, rng=rng)

    def forward(self, x):
        return self.out(self.hidden(x).tanh())


def train(model, optimizer, loss_fn, x, y, steps):
    """Run a standard loop and return the loss value at every step."""
    losses = []
    for _ in range(steps):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.data))
        gc.collect()
    return losses


X_XOR = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y_XOR = np.array([[0.0], [1.0], [1.0], [0.0]])


def make_blobs(seed, per_class=10):
    rng = np.random.default_rng(seed)
    centers = np.array([[4.0, 0.0], [-4.0, 4.0], [-4.0, -4.0]])
    x = np.concatenate([c + rng.normal(scale=0.5, size=(per_class, 2)) for c in centers])
    y = np.repeat(np.arange(3), per_class)
    return x, y


# ------------------------------------------------------------------ XOR


def test_mlp_learns_xor_with_adam():
    model = MLP(2, 8, 1, rng=np.random.default_rng(0))
    optimizer = Adam(model.parameters(), lr=0.05)

    losses = train(model, optimizer, mse_loss, X_XOR, Y_XOR, steps=300)
    predictions = model(X_XOR).data

    assert predictions.shape == (4, 1)
    assert losses[-1] < 0.02
    np.testing.assert_array_equal(np.round(predictions), Y_XOR)


# ------------------------------------------------------------------ linear regression


@pytest.mark.parametrize("momentum, steps", [(0.0, 400), (0.5, 150)])
def test_sgd_recovers_known_linear_map(momentum, steps):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(64, 3))
    true_w = np.array([[1.5, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    true_b = np.array([0.7, -1.3])
    y = x @ true_w + true_b
    model = Linear(3, 2, rng=np.random.default_rng(2))
    optimizer = SGD(model.parameters(), lr=0.1, momentum=momentum)

    losses = train(model, optimizer, mse_loss, x, y, steps=steps)

    assert losses[-1] < 1e-10
    np.testing.assert_allclose(model.weight.data, true_w, atol=1e-5)
    np.testing.assert_allclose(model.bias.data, true_b, atol=1e-5)


# ------------------------------------------------------------------ classification


def test_cross_entropy_classifier_separates_three_blobs():
    x, y = make_blobs(seed=3)
    model = Linear(2, 3, rng=np.random.default_rng(4))
    optimizer = Adam(model.parameters(), lr=0.1)

    losses = train(model, optimizer, cross_entropy, x, y, steps=60)
    predicted = np.argmax(model(x).data, axis=1)

    assert losses[-1] < 0.5 * losses[0]
    assert losses[-1] < 0.1
    np.testing.assert_array_equal(predicted, y)


# ------------------------------------------------------------------ determinism


def test_same_seed_gives_identical_final_weights():
    def run():
        model = MLP(2, 4, 1, rng=np.random.default_rng(5))
        train(model, Adam(model.parameters(), lr=0.05), mse_loss, X_XOR, Y_XOR, steps=20)
        return [p.data.copy() for p in model.parameters()]

    first, second = run(), run()

    assert len(first) == len(second) == 4
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ zero_grad in a loop


def single_step_grads(seed):
    """Param grads after exactly one backward() on a fresh model, as a reference."""
    model = MLP(2, 3, 1, rng=np.random.default_rng(seed))
    mse_loss(model(X_XOR), Y_XOR).backward()
    return [p.grad.copy() for p in model.parameters()]


def test_forgetting_zero_grad_accumulates_grads_across_iterations():
    model = MLP(2, 3, 1, rng=np.random.default_rng(6))
    optimizer = SGD(model.parameters(), lr=0.0)  # lr 0: the params never move

    for _ in range(3):
        mse_loss(model(X_XOR), Y_XOR).backward()
        optimizer.step()
        gc.collect()

    for p, g in zip(model.parameters(), single_step_grads(6)):
        assert p.grad.shape == g.shape
        np.testing.assert_allclose(p.grad, 3 * g)


@pytest.mark.parametrize("clear", ["module", "optimizer"])
def test_zero_grad_each_iteration_keeps_a_single_gradient(clear):
    model = MLP(2, 3, 1, rng=np.random.default_rng(6))
    optimizer = SGD(model.parameters(), lr=0.0)
    zero_grad = model.zero_grad if clear == "module" else optimizer.zero_grad

    for _ in range(3):
        zero_grad()
        mse_loss(model(X_XOR), Y_XOR).backward()
        optimizer.step()
        gc.collect()

    for p, g in zip(model.parameters(), single_step_grads(6)):
        np.testing.assert_allclose(p.grad, g)

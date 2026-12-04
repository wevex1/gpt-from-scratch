"""Layer 2 tests, step 5: the training loop.

Contract
--------
    from nn.train import train_step, fit

train_step(model, loss_fn, optimizer, x, y) -> float
  - One full-batch update, in this order:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
  - Returns the loss as a plain Python float (type float, not np.float64),
    i.e. the value from BEFORE the update.
  - x and y are passed through unchanged: model receives the same x object and
    loss_fn the same y object. y may be a float array (mse_loss) or an integer
    class array (cross_entropy).
  - Stale grads left on the params beforehand must not affect the update.
  - Errors from the model, the loss or backward() propagate, and then no
    param data changes.

fit(model, loss_fn, optimizer, x, y, epochs) -> list[float]
  - Calls the same step `epochs` times and returns the losses, one float per
    epoch, in order.
  - epochs: an int or a numpy integer >= 0. A bool or a non-integer raises
    TypeError, a negative value raises ValueError, both before anything is
    touched: no forward call, no param data or grad change.
  - epochs=0 returns [] and changes nothing.
  - Calls gc.collect() once per iteration, so finished graphs do not pile up
    (see the Tensor docstring). Where in the iteration is not specified.

The model is any Module. This file defines its own tiny MLP (Linear, tanh,
Linear); no Sequential or activation modules are needed. Expected values come
from a plain-NumPy forward / backward / SGD update written in this file, and
from end-to-end learning of XOR. No call raises a RuntimeWarning: this file
turns every RuntimeWarning into a failure.

Not covered by this contract (and not tested): mini-batches and shuffling,
validation data, callbacks or logging, early stopping, what is left in .grad
after an error, errors raised inside fit after validation, and a model whose
forward does not return a Tensor.
"""

import gc
import weakref

import numpy as np
import pytest

from nn.linear import Linear
from nn.losses import cross_entropy, mse_loss
from nn.module import Module
from nn.optim import SGD, Adam
from nn.train import fit, train_step

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

# ------------------------------------------------------------------ model and data


class MLP(Module):
    """Linear -> tanh -> Linear, seeded. Counts its forward calls."""

    def __init__(self, n_in, hidden, n_out, seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.hidden = Linear(n_in, hidden, rng=rng)
        self.out = Linear(hidden, n_out, rng=rng)
        self.forward_calls = 0

    def forward(self, x):
        self.forward_calls += 1
        return self.out(self.hidden(x).tanh())


# N, in, hidden and out all differ, so a wrong transpose or count shows.
N, IN, HIDDEN, OUT = 5, 3, 4, 2
X = np.random.default_rng(1).normal(size=(N, IN))
Y = np.random.default_rng(2).normal(size=(N, OUT))
CLASSES = np.array([1, 0, 1, 1, 0])

LOSSES = [
    pytest.param(mse_loss, Y, id="mse"),
    pytest.param(cross_entropy, CLASSES, id="cross-entropy"),
]


def make_model(seed=0):
    return MLP(IN, HIDDEN, OUT, seed)


def plant_stale_grads(model):
    """Give every param a large non-None grad. Returns the grad arrays, in param order."""
    grads = []
    for k, p in enumerate(model.parameters()):
        p.grad = np.full(p.shape, 100.0 * (k + 1))
        grads.append(p.grad)
    return grads


def snapshot(model):
    return [p.data.copy() for p in model.parameters()]


def numpy_sgd_step(params, x, y, loss_fn, lr):
    """Plain-NumPy loss and SGD update for the MLP. Returns (loss, new params)."""
    w1, b1, w2, b2 = params
    h = np.tanh(x @ w1 + b1)
    z = h @ w2 + b2
    if loss_fn is mse_loss:
        diff = z - y
        loss = np.mean(diff**2)
        dz = 2 * diff / diff.size
    else:
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(p[np.arange(len(y)), y]))
        dz = (p - np.eye(z.shape[1])[y]) / len(y)
    da = (dz @ w2.T) * (1 - h**2)
    grads = [x.T @ da, da.sum(axis=0), h.T @ dz, dz.sum(axis=0)]
    return loss, [param - lr * g for param, g in zip(params, grads)]


# ------------------------------------------------------------------ train_step


@pytest.mark.parametrize("loss_fn, y", LOSSES)
def test_train_step_matches_a_numpy_update_over_two_calls(loss_fn, y):
    model = make_model()
    params = snapshot(model)
    opt = SGD(model.parameters(), lr=0.5)
    plant_stale_grads(model)

    for _ in range(2):
        expected_loss, params = numpy_sgd_step(params, X, y, loss_fn, lr=0.5)

        loss = train_step(model, loss_fn, opt, X, y)

        assert type(loss) is float
        assert loss == pytest.approx(expected_loss, rel=1e-12)
        for p, expected in zip(model.parameters(), params):
            assert p.shape == expected.shape
            np.testing.assert_allclose(p.data, expected, rtol=1e-12)


def test_train_step_passes_x_and_y_through_unchanged():
    received = {}

    class Spy(MLP):
        def forward(self, x):
            received["x"] = x
            return super().forward(x)

    def loss_fn(pred, y):
        received["y"] = y
        return cross_entropy(pred, y)

    model = Spy(IN, HIDDEN, OUT, seed=0)

    train_step(model, loss_fn, SGD(model.parameters(), lr=0.1), X, CLASSES)

    assert received["x"] is X
    assert received["y"] is CLASSES
    assert model.forward_calls == 1


class LossError(Exception):
    pass


def raising_loss(pred, y):
    raise LossError("from the loss")


@pytest.mark.parametrize(
    "x, loss_fn, y, error",
    [
        pytest.param(np.ones((N, IN + 1)), mse_loss, Y, ValueError, id="model"),
        pytest.param(X, raising_loss, Y, LossError, id="loss"),
        pytest.param(X, lambda pred, y: pred, Y, ValueError, id="backward-non-scalar"),
    ],
)
def test_train_step_errors_propagate_and_leave_param_data_unchanged(x, loss_fn, y, error):
    model = make_model()
    before = snapshot(model)
    opt = SGD(model.parameters(), lr=0.5)
    plant_stale_grads(model)

    with pytest.raises(error):
        train_step(model, loss_fn, opt, x, y)

    for p, expected in zip(model.parameters(), before):
        np.testing.assert_array_equal(p.data, expected)


# ------------------------------------------------------------------ fit


@pytest.mark.parametrize("epochs", [3, np.int64(3)], ids=["int", "numpy-int"])
def test_fit_matches_repeated_train_step(epochs):
    fitted, stepped = make_model(), make_model()
    fit_opt = Adam(fitted.parameters(), lr=0.05)
    step_opt = Adam(stepped.parameters(), lr=0.05)

    losses = fit(fitted, mse_loss, fit_opt, X, Y, epochs)
    expected = [train_step(stepped, mse_loss, step_opt, X, Y) for _ in range(3)]

    assert type(losses) is list
    assert all(type(loss) is float for loss in losses)
    assert losses == expected
    assert losses[0] != losses[1] != losses[2]
    for p, q in zip(fitted.parameters(), stepped.parameters()):
        np.testing.assert_array_equal(p.data, q.data)


@pytest.mark.parametrize(
    "epochs, error",
    [
        pytest.param(0, None, id="zero"),
        pytest.param(True, TypeError, id="true"),
        pytest.param(False, TypeError, id="false"),
        pytest.param(2.0, TypeError, id="float"),
        pytest.param(np.float64(2.0), TypeError, id="numpy-float"),
        pytest.param("2", TypeError, id="str"),
        pytest.param(None, TypeError, id="none"),
        pytest.param(-1, ValueError, id="negative"),
        pytest.param(np.int64(-1), ValueError, id="numpy-negative"),
    ],
)
def test_fit_with_zero_or_invalid_epochs_touches_nothing(epochs, error):
    model = make_model()
    before = snapshot(model)
    data = [p.data for p in model.parameters()]
    opt = SGD(model.parameters(), lr=0.5)
    grads = plant_stale_grads(model)

    if error is None:
        assert fit(model, mse_loss, opt, X, Y, epochs) == []
    else:
        with pytest.raises(error):
            fit(model, mse_loss, opt, X, Y, epochs)

    assert model.forward_calls == 0
    for p, d, expected, g in zip(model.parameters(), data, before, grads):
        assert p.data is d
        np.testing.assert_array_equal(p.data, expected)
        assert p.grad is g
    assert all(np.all(g == 100.0 * (k + 1)) for k, g in enumerate(grads))


def test_fit_frees_finished_graphs_without_automatic_gc():
    # Each graph is a reference cycle, so with automatic gc off only an explicit
    # gc.collect() frees it. Weak references see which losses are still alive.
    model = make_model()
    refs, alive_at_call = [], []

    def loss_fn(pred, y):
        alive_at_call.append(sum(ref() is not None for ref in refs))
        loss = mse_loss(pred, y)
        refs.append(weakref.ref(loss))
        return loss

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        fit(model, loss_fn, SGD(model.parameters(), lr=0.1), X, Y, 6)
    finally:
        if was_enabled:
            gc.enable()

    assert len(alive_at_call) == 6
    assert max(alive_at_call) <= 1


# ------------------------------------------------------------------ end to end: XOR

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_CLASSES = np.array([0, 1, 1, 0])


@pytest.mark.parametrize(
    "loss_fn, y, make_opt, epochs, threshold",
    [
        pytest.param(
            cross_entropy,
            XOR_CLASSES,
            lambda ps: Adam(ps, lr=0.1),
            40,
            0.02,
            id="cross-entropy-adam",
        ),
        pytest.param(
            mse_loss,
            XOR_CLASSES.reshape(4, 1).astype(np.float64),
            lambda ps: SGD(ps, lr=0.5, momentum=0.9),
            60,
            0.02,
            id="mse-sgd-momentum",
        ),
    ],
)
def test_fit_learns_xor(loss_fn, y, make_opt, epochs, threshold):
    model = MLP(2, 8, 2 if loss_fn is cross_entropy else 1, seed=0)

    losses = fit(model, loss_fn, make_opt(model.parameters()), XOR_X, y, epochs)

    assert len(losses) == epochs
    assert losses[-1] < threshold < losses[0]
    out = model(XOR_X).data
    predicted = out.argmax(axis=1) if loss_fn is cross_entropy else (out[:, 0] > 0.5)
    np.testing.assert_array_equal(predicted, XOR_CLASSES)

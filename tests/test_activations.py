"""Layer 1 tests, step 5: activations relu, tanh, exp, log.

Contract
--------
Four new methods on Tensor in autograd/tensor.py, none takes an argument:

    Tensor.relu() -> Tensor
    Tensor.tanh() -> Tensor
    Tensor.exp()  -> Tensor
    Tensor.log()  -> Tensor

Forward
  - Elementwise, for any shape: 0-d, 1-d, n-d and zero-size (e.g. (0, 3)).
  - out.data equals np.maximum(x, 0), np.tanh(x), np.exp(x), np.log(x).
  - out.shape equals the input shape, and out is a new Tensor.
  - The input data is never modified, and out.data does not share memory with
    it.
  - out.requires_grad equals the input's requires_grad.
  - out is wired into the graph like every other op: the input is in
    out._prev, and out._backward is set.

Backward, for incoming gradient g = out.grad:
  - relu: dx = g * (x > 0). At exactly x == 0 the gradient is 0 (the
    convention PyTorch uses as well).
  - tanh: dx = g * (1 - tanh(x)**2)
  - exp:  dx = g * exp(x)
  - log:  dx = g / x
  - log is only tested on strictly positive inputs; what it does for x <= 0
    is not part of this contract.
  - Only an input with requires_grad=True receives a gradient, and that
    gradient has exactly the input's shape.
  - Gradients accumulate when the same tensor goes through the op more than
    once, or when the op's output is used more than once.
  - Repo convention (tests/test_tensor.py): calling backward() again on the
    same graph adds one more full gradient to every tracked leaf, while
    intermediate grads are rebuilt from scratch; zero_grad() then backward()
    gives a single gradient.
  - tanh stays finite for large |x| (tanh(+-20) is +-1 and its gradient is
    about 0, never nan). exp is only checked up to moderate inputs (30).

Backward tests weight the output by a constant array W before summing, so the
incoming gradient is not all ones. Expected values come from three sources:
literal numbers worked out by hand for small cases, an independent NumPy
reference, and a central-difference numerical gradient.

The numerical gradient of relu is meaningless at its kink (x == 0), so relu
data for numerical checks is kept at least 0.1 away from 0; the value at
exactly 0 is checked by separate hand-computed tests.
"""
import numpy as np
import pytest

from autograd.tensor import Tensor


# ------------------------------------------------------------------ helpers

def weights(shape):
    """Distinct constant weights; a 0-d shape gives 0.5 (not 1)."""
    size = int(np.prod(shape))
    return np.linspace(0.5, 2.0, size).reshape(shape)


def numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of the scalar function f at the array x."""
    grad = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[idx] += eps
        down[idx] -= eps
        grad[idx] = (f(up) - f(down)) / (2 * eps)
    return grad


def relu_safe_data(shape, seed):
    """Mixed signs, every |x| in [0.1, 1]: far from the kink at 0."""
    rng = np.random.default_rng(seed)
    magnitude = rng.uniform(0.1, 1.0, size=shape)
    sign = rng.choice([-1.0, 1.0], size=shape)
    return np.array(magnitude * sign)


def symmetric_data(shape, seed):
    """Values in [-2, 2]."""
    rng = np.random.default_rng(seed)
    return np.array(rng.uniform(-2.0, 2.0, size=shape))


def positive_data(shape, seed):
    """Values in [0.5, 3]: strictly positive, safe for log."""
    rng = np.random.default_rng(seed)
    return np.array(rng.uniform(0.5, 3.0, size=shape))


# name -> (NumPy forward, NumPy derivative d out / d x, safe input generator)
OPS = {
    "relu": (lambda x: np.maximum(x, 0.0), lambda x: (x > 0).astype(np.float64), relu_safe_data),
    "tanh": (np.tanh, lambda x: 1.0 - np.tanh(x) ** 2, symmetric_data),
    "exp": (np.exp, np.exp, symmetric_data),
    "log": (np.log, lambda x: 1.0 / x, positive_data),
}
OP_NAMES = list(OPS)

SHAPES = [
    pytest.param((), id="0d"),
    pytest.param((5,), id="1d"),
    pytest.param((2, 3), id="2d"),
    pytest.param((2, 3, 4), id="3d"),
]

ZERO_SIZE_SHAPES = [
    pytest.param((0,), id="empty-1d"),
    pytest.param((0, 3), id="empty-rows"),
    pytest.param((2, 0), id="empty-cols"),
]


def apply(name, t):
    """Call the activation method called `name` on the Tensor t."""
    return getattr(t, name)()


def make_input(name, shape, seed=0):
    return OPS[name][2](shape, seed)


def reference_forward(name, x):
    return OPS[name][0](x)


def reference_derivative(name, x):
    return OPS[name][1](x)


def run_weighted(name, X, W):
    """Backward through (op(x) * W).sum(); returns the leaf x."""
    x = Tensor(X.copy(), requires_grad=True)
    (apply(name, x) * Tensor(W)).sum().backward()
    return x


# ================================================================== forward

@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_forward_matches_numpy(name, shape):
    X = make_input(name, shape)

    out = apply(name, Tensor(X))

    assert out.shape == shape
    np.testing.assert_allclose(out.data, reference_forward(name, X))


@pytest.mark.parametrize("name", OP_NAMES)
def test_returns_a_new_tensor(name):
    x = Tensor(make_input(name, (2, 3)))

    out = apply(name, x)

    assert isinstance(out, Tensor)
    assert out is not x


@pytest.mark.parametrize("name", OP_NAMES)
def test_does_not_modify_input_in_forward(name):
    X = make_input(name, (2, 3))
    x = Tensor(X.copy())

    apply(name, x)

    np.testing.assert_array_equal(x.data, X)


@pytest.mark.parametrize("name", OP_NAMES)
def test_does_not_modify_input_in_backward(name):
    X = make_input(name, (2, 3))

    x = run_weighted(name, X, weights((2, 3)))

    np.testing.assert_array_equal(x.data, X)


@pytest.mark.parametrize("name", OP_NAMES)
def test_output_does_not_share_memory_with_input(name):
    x = Tensor(make_input(name, (2, 3)))

    out = apply(name, x)

    assert not np.shares_memory(out.data, x.data)


@pytest.mark.parametrize("shape", ZERO_SIZE_SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_zero_size_forward_keeps_the_shape(name, shape):
    out = apply(name, Tensor(np.ones(shape)))

    assert out.shape == shape
    assert out.data.size == 0


# ================================================================== graph wiring

@pytest.mark.parametrize("requires_grad", [True, False], ids=["tracked", "untracked"])
@pytest.mark.parametrize("name", OP_NAMES)
def test_requires_grad_follows_input(name, requires_grad):
    x = Tensor(make_input(name, (2, 3)), requires_grad=requires_grad)

    out = apply(name, x)

    assert out.requires_grad is requires_grad


@pytest.mark.parametrize("name", OP_NAMES)
def test_is_wired_into_graph(name):
    x = Tensor(make_input(name, (2, 3)), requires_grad=True)

    out = apply(name, x)

    assert x in out._prev
    assert out._backward is not None


# ================================================================== backward: shapes and reference

@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_grad_shape_equals_input_shape(name, shape):
    x = run_weighted(name, make_input(name, shape), weights(shape))

    assert x.grad.shape == shape


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_weighted_grad_matches_reference_derivative(name, shape):
    X = make_input(name, shape)
    W = weights(shape)

    x = run_weighted(name, X, W)

    np.testing.assert_allclose(x.grad, W * reference_derivative(name, X))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_weighted_grad_matches_numeric_gradient(name, shape):
    X = make_input(name, shape)
    W = weights(shape)

    x = run_weighted(name, X, W)

    numeric = numeric_grad(lambda t: float((reference_forward(name, t) * W).sum()), X)
    np.testing.assert_allclose(x.grad, numeric, atol=1e-5)


@pytest.mark.parametrize("name", OP_NAMES)
def test_zero_dim_output_can_call_backward_directly(name):
    X = make_input(name, ())
    x = Tensor(X.copy(), requires_grad=True)

    apply(name, x).backward()

    assert x.grad.shape == ()
    np.testing.assert_allclose(x.grad, reference_derivative(name, X))


@pytest.mark.parametrize("shape", ZERO_SIZE_SHAPES)
@pytest.mark.parametrize("name", OP_NAMES)
def test_zero_size_grad_has_input_shape(name, shape):
    x = Tensor(np.ones(shape), requires_grad=True)

    (apply(name, x) * Tensor(weights(shape))).sum().backward()

    assert x.grad is not None
    assert x.grad.shape == shape


# ================================================================== backward: hand computed

def test_relu_hand_computed():
    # x = [-2, -0.5, 0, 0.5, 3] -> relu = [0, 0, 0, 0.5, 3].
    # Slope is 1 where x > 0 and 0 elsewhere (including x == 0), so with
    # W = [1, 2, 3, 4, 5] the gradient is [0, 0, 0, 4, 5].
    x = Tensor([-2.0, -0.5, 0.0, 0.5, 3.0], requires_grad=True)

    out = x.relu()
    (out * Tensor([1.0, 2.0, 3.0, 4.0, 5.0])).sum().backward()

    np.testing.assert_array_equal(out.data, [0.0, 0.0, 0.0, 0.5, 3.0])
    np.testing.assert_array_equal(x.grad, [0.0, 0.0, 0.0, 4.0, 5.0])


def test_tanh_hand_computed():
    # tanh(ln 2) = (e^(2 ln 2) - 1) / (e^(2 ln 2) + 1) = (4 - 1) / (4 + 1) = 0.6.
    # tanh is odd, so tanh(-ln 2) = -0.6, and tanh(0) = 0.
    # Slope 1 - tanh^2: 1 - 0.36 = 0.64 at +-ln 2, and 1 at 0.
    # With W = [1, 2, 3]: grad = [0.64, 2, 1.92].
    x = Tensor([-np.log(2.0), 0.0, np.log(2.0)], requires_grad=True)

    out = x.tanh()
    (out * Tensor([1.0, 2.0, 3.0])).sum().backward()

    np.testing.assert_allclose(out.data, [-0.6, 0.0, 0.6])
    np.testing.assert_allclose(x.grad, [0.64, 2.0, 1.92])


def test_exp_hand_computed():
    # exp(0) = 1, exp(ln 2) = 2, exp(ln 3) = 3. exp is its own derivative,
    # so with W = [1, 2, 3]: grad = [1*1, 2*2, 3*3] = [1, 4, 9].
    x = Tensor([0.0, np.log(2.0), np.log(3.0)], requires_grad=True)

    out = x.exp()
    (out * Tensor([1.0, 2.0, 3.0])).sum().backward()

    np.testing.assert_allclose(out.data, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(x.grad, [1.0, 4.0, 9.0])


def test_log_hand_computed():
    # log(1) = 0, log(2), log(4) = 2 log(2). Slope 1/x = [1, 0.5, 0.25],
    # so with W = [1, 2, 3]: grad = [1, 1, 0.75].
    x = Tensor([1.0, 2.0, 4.0], requires_grad=True)

    out = x.log()
    (out * Tensor([1.0, 2.0, 3.0])).sum().backward()

    np.testing.assert_allclose(out.data, [0.0, np.log(2.0), 2.0 * np.log(2.0)])
    np.testing.assert_allclose(x.grad, [1.0, 1.0, 0.75])


def test_hand_computed_2d_exp():
    # Same idea on a matrix: exp([[0, ln 2], [ln 4, 0]]) = [[1, 2], [4, 1]];
    # W = [[1, 2], [3, 4]] gives grad = W * exp(x) = [[1, 4], [12, 4]].
    x = Tensor([[0.0, np.log(2.0)], [np.log(4.0), 0.0]], requires_grad=True)

    (x.exp() * Tensor([[1.0, 2.0], [3.0, 4.0]])).sum().backward()

    np.testing.assert_allclose(x.grad, [[1.0, 4.0], [12.0, 4.0]])


# ================================================================== backward: which input gets a grad

@pytest.mark.parametrize("name", OP_NAMES)
def test_untracked_input_gets_no_grad(name):
    # c does not require grad; the tracked weight w still gets its gradient,
    # which is op(c) because loss = sum(op(c) * w).
    C = make_input(name, (2, 3))
    c = Tensor(C.copy(), requires_grad=False)
    w = Tensor(weights((2, 3)), requires_grad=True)

    (apply(name, c) * w).sum().backward()

    assert c.grad is None
    np.testing.assert_allclose(w.grad, reference_forward(name, C))


# ================================================================== backward: reuse and accumulation

@pytest.mark.parametrize("name", OP_NAMES)
def test_same_input_through_the_op_twice_accumulates(name):
    # Two separate op nodes share the leaf x, so each adds W * derivative.
    X = make_input(name, (2, 3))
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    ((apply(name, x) + apply(name, x)) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(x.grad, 2.0 * W * reference_derivative(name, X))


@pytest.mark.parametrize("name", OP_NAMES)
def test_output_used_twice_accumulates(name):
    # loss = sum(y * W + y * y) with y = op(x), so dloss/dy = W + 2y and
    # dloss/dx = (W + 2y) * derivative.
    X = make_input(name, (2, 3))
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    y = apply(name, x)
    (y * Tensor(W) + y * y).sum().backward()

    Y = reference_forward(name, X)
    np.testing.assert_allclose(x.grad, (W + 2.0 * Y) * reference_derivative(name, X))


@pytest.mark.parametrize("name", OP_NAMES)
def test_backward_twice_accumulates_at_leaf_without_over_counting_the_output(name):
    # Repo convention: leaf grads add up across backward() calls, the grad of
    # the intermediate y is rebuilt each time (so it stays equal to W).
    X = make_input(name, (2, 3))
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)
    y = apply(name, x)
    loss = (y * Tensor(W)).sum()

    loss.backward()
    loss.backward()

    np.testing.assert_allclose(x.grad, 2.0 * W * reference_derivative(name, X))
    np.testing.assert_allclose(y.grad, W)


@pytest.mark.parametrize("name", OP_NAMES)
def test_backward_after_zero_grad_gives_a_single_gradient(name):
    X = make_input(name, (2, 3))
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)
    loss = (apply(name, x) * Tensor(W)).sum()

    loss.backward()
    loss.zero_grad()
    loss.backward()

    np.testing.assert_allclose(x.grad, W * reference_derivative(name, X))


# ================================================================== relu specifics

def test_relu_at_exactly_zero_has_zero_gradient():
    x = Tensor(0.0, requires_grad=True)

    out = x.relu()
    out.backward()

    assert out.data == 0.0
    assert x.grad == 0.0


def test_relu_gradient_is_the_positive_mask_on_data_with_exact_zeros():
    # Integers in [-2, 2] include many exact zeros; the gradient must be W
    # where x > 0 and exactly 0 everywhere else.
    X = np.random.default_rng(3).integers(-2, 3, size=(4, 5)).astype(np.float64)
    assert np.any(X == 0) and np.any(X > 0) and np.any(X < 0)
    W = weights((4, 5))
    x = Tensor(X.copy(), requires_grad=True)

    out = x.relu()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_array_equal(out.data, np.maximum(X, 0.0))
    np.testing.assert_array_equal(x.grad, np.where(X > 0, W, 0.0))
    np.testing.assert_array_equal(x.grad[X == 0], 0.0)


def test_relu_on_all_negative_input_gives_zero_gradient_not_none():
    x = Tensor([[-1.0, -2.0], [-0.5, -3.0]], requires_grad=True)

    (x.relu() * Tensor([[1.0, 2.0], [3.0, 4.0]])).sum().backward()

    np.testing.assert_array_equal(x.grad, np.zeros((2, 2)))


def test_relu_minus_relu_of_negative_is_identity():
    # relu(x) - relu(-x) == x for every x, so away from 0 the gradient is W.
    X = relu_safe_data((3, 4), seed=4)
    W = weights((3, 4))
    x = Tensor(X.copy(), requires_grad=True)

    out = x.relu() - (-x).relu()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, X)
    np.testing.assert_allclose(x.grad, W)


# ================================================================== tanh specifics

def test_tanh_saturates_for_large_inputs_without_nan():
    # tanh(+-20) rounds to +-1 in float64, so the slope 1 - tanh^2 is ~0.
    x = Tensor([-20.0, 20.0], requires_grad=True)

    out = x.tanh()
    (out * Tensor([1.0, 2.0])).sum().backward()

    assert np.all(np.isfinite(out.data))
    np.testing.assert_allclose(out.data, [-1.0, 1.0], atol=1e-15)
    assert np.all(np.isfinite(x.grad))
    np.testing.assert_allclose(x.grad, [0.0, 0.0], atol=1e-12)


def test_tanh_matches_its_exp_formula_forward_and_backward():
    # tanh(x) = (e^(2x) - 1) / (e^(2x) + 1); building it from exp, sub, add
    # and div must give the same values and the same gradient.
    X = symmetric_data((2, 3), seed=5)
    W = weights((2, 3))
    a = Tensor(X.copy(), requires_grad=True)
    b = Tensor(X.copy(), requires_grad=True)

    direct = a.tanh()
    e2 = (b * 2.0).exp()
    formula = (e2 - 1.0) / (e2 + 1.0)
    (direct * Tensor(W)).sum().backward()
    (formula * Tensor(W)).sum().backward()

    np.testing.assert_allclose(direct.data, formula.data)
    np.testing.assert_allclose(a.grad, b.grad)


def test_tanh_is_odd_and_its_gradient_through_neg_is_flipped():
    # y = tanh(-x) = -tanh(x), so dy/dx = -(1 - tanh(x)^2).
    X = symmetric_data((5,), seed=6)
    W = weights((5,))
    x = Tensor(X.copy(), requires_grad=True)

    out = (-x).tanh()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, -np.tanh(X))
    np.testing.assert_allclose(x.grad, -W * (1.0 - np.tanh(X) ** 2))


# ================================================================== exp and log specifics

def test_log_of_exp_is_identity_with_unit_slope():
    X = symmetric_data((2, 3), seed=7)
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    out = x.exp().log()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, X)
    np.testing.assert_allclose(x.grad, W)


def test_exp_of_log_is_identity_with_unit_slope():
    X = positive_data((2, 3), seed=8)
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    out = x.log().exp()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, X)
    np.testing.assert_allclose(x.grad, W)


def test_exp_of_moderately_large_input():
    # exp(30) is about 1.07e13: large but nowhere near float64 overflow.
    x = Tensor([10.0, 30.0], requires_grad=True)

    out = x.exp()
    (out * Tensor([1.0, 2.0])).sum().backward()

    np.testing.assert_allclose(out.data, np.exp([10.0, 30.0]))
    np.testing.assert_allclose(x.grad, [np.exp(10.0), 2.0 * np.exp(30.0)])


def test_log_of_small_positive_input_has_large_slope():
    # d log(x) / dx = 1 / x: at x = 1e-3 the slope is 1000.
    x = Tensor(1e-3, requires_grad=True)

    x.log().backward()

    np.testing.assert_allclose(x.grad, 1000.0)


def test_softplus_gradient_is_the_sigmoid():
    # softplus(x) = log(1 + e^x), d/dx = e^x / (1 + e^x) = sigmoid(x).
    X = symmetric_data((2, 3), seed=9)
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    out = (1.0 + x.exp()).log()
    (out * Tensor(W)).sum().backward()

    sigmoid = 1.0 / (1.0 + np.exp(-X))
    np.testing.assert_allclose(out.data, np.log1p(np.exp(X)))
    np.testing.assert_allclose(x.grad, W * sigmoid)


def test_log_sum_exp_gradient_is_the_softmax():
    # loss = 2.5 * log(sum(e^x)); d/dx = 2.5 * e^x / sum(e^x) = 2.5 * softmax(x).
    X = symmetric_data((5,), seed=10)
    x = Tensor(X.copy(), requires_grad=True)

    (x.exp().sum().log() * Tensor(2.5)).backward()

    softmax = np.exp(X) / np.exp(X).sum()
    np.testing.assert_allclose(x.grad, 2.5 * softmax)


def test_row_wise_log_sum_exp_gradient_is_the_row_softmax():
    # Each row i has its own log-sum-exp weighted by W[i], so row i of the
    # gradient is W[i] * softmax(row i).
    X = symmetric_data((3, 4), seed=11)
    W = np.array([1.0, 2.0, 3.0])
    x = Tensor(X.copy(), requires_grad=True)

    (x.exp().sum(axis=1).log() * Tensor(W)).sum().backward()

    softmax = np.exp(X) / np.exp(X).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(x.grad, W[:, None] * softmax)


# ================================================================== chained with other ops

@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_two_layer_mlp_matches_numeric_gradient(act):
    # y = act(x @ w1 + bias) @ w2, with a broadcast bias.
    X = symmetric_data((4, 3), seed=12)
    W1 = symmetric_data((3, 5), seed=13)
    BIAS = symmetric_data((5,), seed=14)
    W2 = symmetric_data((5, 2), seed=15)
    W = weights((4, 2))
    forward = OPS[act][0]
    # Guard for relu: the numerical gradient is only valid if no
    # pre-activation sits on the kink.
    assert np.min(np.abs(X @ W1 + BIAS)) > 1e-3

    def loss(x, w1, bias, w2):
        return float((forward(x @ w1 + bias) @ w2 * W).sum())

    x = Tensor(X.copy(), requires_grad=True)
    w1 = Tensor(W1.copy(), requires_grad=True)
    bias = Tensor(BIAS.copy(), requires_grad=True)
    w2 = Tensor(W2.copy(), requires_grad=True)
    h = apply(act, x @ w1 + bias)
    ((h @ w2) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(x.grad, numeric_grad(lambda t: loss(t, W1, BIAS, W2), X), atol=1e-5)
    np.testing.assert_allclose(w1.grad, numeric_grad(lambda t: loss(X, t, BIAS, W2), W1), atol=1e-5)
    np.testing.assert_allclose(bias.grad, numeric_grad(lambda t: loss(X, W1, t, W2), BIAS), atol=1e-5)
    np.testing.assert_allclose(w2.grad, numeric_grad(lambda t: loss(X, W1, BIAS, t), W2), atol=1e-5)


def test_stacked_activations_match_numeric_gradient():
    # loss = sum(log(1 + exp(tanh(relu(x)))) * W): every activation in one chain.
    X = relu_safe_data((3, 4), seed=16)
    W = weights((3, 4))

    def loss(t):
        return float((np.log(1.0 + np.exp(np.tanh(np.maximum(t, 0.0)))) * W).sum())

    x = Tensor(X.copy(), requires_grad=True)
    ((1.0 + x.relu().tanh().exp()).log() * Tensor(W)).sum().backward()

    np.testing.assert_allclose(x.grad, numeric_grad(loss, X), atol=1e-5)


def test_exp_with_broadcast_bias():
    # out = exp(x + b), b of shape (3,) broadcast over 2 rows.
    # dx = W * exp(x + b); db sums that over the rows.
    X = symmetric_data((2, 3), seed=17)
    B = symmetric_data((3,), seed=18)
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    ((x + b).exp() * Tensor(W)).sum().backward()

    expected = W * np.exp(X + B)
    np.testing.assert_allclose(x.grad, expected)
    np.testing.assert_allclose(b.grad, expected.sum(axis=0))


def test_tanh_between_reshape_and_transpose():
    # x (6,) -> reshape (2, 3) -> tanh -> transpose (3, 2), weighted by W (3, 2).
    # The grad of the reshaped tanh input is W^T * (1 - tanh^2), then
    # flattened back to (6,).
    X = symmetric_data((6,), seed=19)
    W = weights((3, 2))
    x = Tensor(X.copy(), requires_grad=True)

    (x.reshape((2, 3)).tanh().transpose() * Tensor(W)).sum().backward()

    T = np.tanh(X.reshape(2, 3))
    assert x.grad.shape == (6,)
    np.testing.assert_allclose(x.grad, (W.T * (1.0 - T ** 2)).reshape(6))


def test_mean_of_exp():
    # loss = mean(exp(x)) over 6 elements: dx = exp(x) / 6.
    X = symmetric_data((2, 3), seed=20)
    x = Tensor(X.copy(), requires_grad=True)

    x.exp().mean().backward()

    np.testing.assert_allclose(x.grad, np.exp(X) / 6.0)


def test_square_of_tanh():
    # loss = sum(tanh(x)^2 * W): dx = W * 2 tanh(x) * (1 - tanh(x)^2).
    X = symmetric_data((2, 3), seed=21)
    W = weights((2, 3))
    x = Tensor(X.copy(), requires_grad=True)

    ((x.tanh() ** 2) * Tensor(W)).sum().backward()

    T = np.tanh(X)
    np.testing.assert_allclose(x.grad, W * 2.0 * T * (1.0 - T ** 2))


def test_log_of_a_product_is_a_sum_of_logs():
    # log(a * b) = log(a) + log(b): d/da = 1/a and d/db = 1/b.
    A = positive_data((2, 3), seed=22)
    B = positive_data((2, 3), seed=23)
    W = weights((2, 3))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    out = (a * b).log()
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, np.log(A) + np.log(B))
    np.testing.assert_allclose(a.grad, W / A)
    np.testing.assert_allclose(b.grad, W / B)


# ------------------------------------------------ coverage gaps (Layer 1 review)
# The contract leaves exp overflow, log of x <= 0 and nan/inf inputs open. The
# tests below pin what NumPy defines for the forward pass and what the backward
# formulas give, so a change in behaviour shows up. They are characterization
# tests: if you decide to guard these inputs, update them with the decision.

NUMPY_FORWARD = {
    "relu": lambda d: np.maximum(d, 0.0),
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
}


def test_relu_at_negative_zero_and_positive_zero_has_zero_gradient():
    x = Tensor([-0.0, 0.0], requires_grad=True)
    (x.relu() * Tensor([3.0, 5.0])).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.0, 0.0])


def test_relu_just_above_zero_passes_the_full_upstream_gradient():
    x = Tensor([1e-300, -1e-300], requires_grad=True)
    (x.relu() * Tensor([3.0, 5.0])).sum().backward()
    np.testing.assert_array_equal(x.grad, [3.0, 0.0])


def test_tanh_saturates_without_nan_for_huge_and_infinite_inputs():
    data = [40.0, -40.0, 1000.0, -1000.0, np.inf, -np.inf]
    x = Tensor(data, requires_grad=True)
    out = x.tanh()
    np.testing.assert_array_equal(out.data, [1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    (out * Tensor(np.arange(1.0, 7.0))).sum().backward()
    assert np.all(np.isfinite(x.grad))
    np.testing.assert_array_equal(x.grad, np.zeros(6))


def test_tanh_gradient_is_one_for_a_tiny_input():
    x = Tensor(1e-10, requires_grad=True)
    x.tanh().backward()
    assert x.grad == pytest.approx(1.0)


def test_exp_underflow_gives_zero_value_and_zero_gradient():
    x = Tensor(-1000.0, requires_grad=True)
    out = x.exp()
    out.backward()
    assert out.data == 0.0
    assert x.grad == 0.0


def test_exp_overflow_gives_inf_value_and_inf_gradient():
    x = Tensor(710.0, requires_grad=True)
    with np.errstate(over="ignore"):
        out = x.exp()
        out.backward()
    assert np.isinf(out.data)
    assert np.isinf(x.grad)


def test_log_of_zero_is_minus_infinity_with_an_infinite_gradient():
    x = Tensor(0.0, requires_grad=True)
    with np.errstate(divide="ignore"):
        out = x.log()
        out.backward()
    assert out.data == -np.inf
    assert x.grad == np.inf


def test_log_of_a_negative_number_is_nan_in_the_forward_pass():
    x = Tensor(-1.0, requires_grad=True)
    with np.errstate(invalid="ignore"):
        out = x.log()
    assert np.isnan(out.data)


def test_log_of_a_tiny_positive_number_stays_finite():
    x = Tensor(1e-300, requires_grad=True)
    out = x.log()
    out.backward()
    assert out.data == pytest.approx(np.log(1e-300))
    assert x.grad == pytest.approx(1e300)


@pytest.mark.parametrize("name", ["relu", "tanh", "exp", "log"])
def test_forward_matches_numpy_for_nan_and_infinite_inputs(name):
    data = np.array([np.nan, np.inf, -np.inf])
    with np.errstate(all="ignore"):
        out = getattr(Tensor(data), name)()
        expected = NUMPY_FORWARD[name](data)
    np.testing.assert_array_equal(out.data, expected)


def test_relu_gradient_at_nan_is_silently_zero_and_infinities_follow_the_sign():
    # Documented quirk: the mask is (x > 0), which is False for nan, so a nan
    # input hides behind a zero gradient instead of propagating.
    x = Tensor([np.nan, np.inf, -np.inf], requires_grad=True)
    (x.relu() * Tensor([2.0, 3.0, 4.0])).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.0, 3.0, 0.0])


def test_tracked_and_untracked_branches_together():
    x = Tensor([-1.0, 2.0], requires_grad=True)
    c = Tensor([1.0, 2.0])                         # untracked leaf
    (x.relu() + c.exp()).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.0, 1.0])
    assert c.grad is None


def test_different_activations_on_the_same_leaf_add_their_gradients():
    x = Tensor(0.5, requires_grad=True)
    (x.tanh() * x.exp()).backward()
    t, e = np.tanh(0.5), np.exp(0.5)
    assert x.grad == pytest.approx((1.0 - t * t) * e + t * e)


def test_relu_of_relu_equals_relu_with_the_same_gradient():
    data = np.array([-1.0, 2.0, 0.5])
    W = np.array([3.0, 5.0, 7.0])
    x = Tensor(data.copy(), requires_grad=True)
    out = x.relu().relu()
    np.testing.assert_array_equal(out.data, np.maximum(data, 0.0))
    (out * Tensor(W)).sum().backward()
    np.testing.assert_array_equal(x.grad, W * (data > 0))


def test_tanh_of_tanh_gradient_is_the_chain_rule_product():
    data = np.array([-1.0, 0.3, 2.0])
    W = np.array([1.0, 2.0, 3.0])
    x = Tensor(data.copy(), requires_grad=True)
    (x.tanh().tanh() * Tensor(W)).sum().backward()
    inner = np.tanh(data)
    expected = W * (1.0 - np.tanh(inner) ** 2) * (1.0 - inner ** 2)
    np.testing.assert_allclose(x.grad, expected)


@pytest.mark.parametrize("name", ["relu", "tanh", "exp"])
def test_integer_list_input_gives_float64_value_and_gradient(name):
    x = Tensor([1, 2, 3], requires_grad=True)
    out = getattr(x, name)()
    assert out.data.dtype == np.float64
    out.sum().backward()
    assert x.grad.dtype == np.float64


def test_zero_size_gradient_is_an_empty_float64_array():
    x = Tensor(np.ones((0, 3)), requires_grad=True)
    x.exp().sum().backward()
    assert x.grad.size == 0
    assert x.grad.dtype == np.float64

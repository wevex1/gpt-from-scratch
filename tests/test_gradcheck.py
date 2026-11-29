"""Layer 1 tests, step 6: gradient check against numerical gradients.

Contract
--------
A new module autograd/gradcheck.py with two functions:

    numerical_grad(f, inputs, eps=1e-6) -> list[np.ndarray]
    grad_check(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4) -> bool

The function under test
  - `inputs` is a list of Tensors. `f` is called as f(*inputs) and must return
    a Tensor with ndim 0 (a scalar). Both functions raise ValueError (the same
    exception Tensor.backward uses) when f returns a Tensor with ndim != 0,
    including shape (1,). The input data is unchanged after that error.
  - Inputs are leaf Tensors. The same Tensor object listed twice in `inputs`
    is not part of this contract.

numerical_grad
  - Central differences: for every element k of every input, in turn,
        grad[k] = (f(x with x[k] + eps) - f(x with x[k] - eps)) / (2 * eps)
    perturbing ONE element of ONE input's .data at a time, with every other
    element of every input at its original value.
  - Returns a list with one np.ndarray (float64) per input, in input order,
    each with exactly that input's shape (a 0-d input gives a shape-() array,
    not a Python float).
  - Afterwards every input's .data is bitwise identical to what it was before
    (save and write back the original value; x + eps - eps is not always x
    in floating point).
  - Never reads, writes or replaces .grad and never changes requires_grad: it
    only runs forward passes.

grad_check
  1. Sets requires_grad = True on every input BEFORE calling f (ops copy
     requires_grad at forward time, so setting it later is too late), and
     sets every input's .grad to None, so stale gradients from earlier
     backward calls can never leak into the check.
  2. Calls f(*inputs) once and calls backward() on the result.
  3. Takes each input's .grad as the analytic gradient. A .grad that is still
     None after backward means autograd found no path to that input, so it is
     treated as an array of zeros (sound: if f really depends on the input,
     the numerical gradient is not zero and the check fails).
  4. Computes numerical_grad(f, inputs, eps) with the same eps.
  5. For every input: if the analytic gradient's shape differs from the
     input's shape, that is a mismatch (np.allclose would broadcast a (1, 3)
     gradient against a (3,) input and hide the bug). Otherwise every element
     must satisfy
         |analytic - numeric| <= atol + rtol * |numeric|
     which is np.allclose(analytic, numeric, atol=atol, rtol=rtol): the
     tolerance is per element and relative to the NUMERICAL gradient. A nan
     anywhere is a mismatch.
  6. Returns True if every input matches, False otherwise. A mismatch never
     raises. The return value is a Python bool.
  7. Afterwards every input's .data is bitwise unchanged and its
     requires_grad flag is back to what it was before the call. Each input's
     .grad holds the analytic gradient of THIS call (None if backward never
     reached it), never one accumulated across calls.
  8. Exceptions raised by f or by backward propagate unchanged; only value
     mismatches turn into False.

Out of contract
  - relu exactly at its kink (x == 0) has no derivative, so central
    differences give 0.5 there while the analytic gradient is 0 by
    convention. Data for relu is kept at least 0.1 away from 0 and no test
    checks pass or fail at the kink.
  - log is only checked on strictly positive data, division only by data
    bounded away from 0.

How the tests work
  - Positive tests: grad_check must return True for correct gradients of
    every Tensor op, for broadcasting, 0-d tensors, reused inputs and a small
    MLP (the checker must not be too strict).
  - Negative tests: deliberately WRONG ops are built in this file with the
    public Tensor constructor and the _prev/_backward/accumulate_grad
    conventions of tensor.py. Each test first runs backward directly and
    asserts the gradient really is wrong (so a broken test fake cannot pass
    silently), then requires grad_check to return False (the checker must
    not be too lenient).
  - Tolerance tests use a linear function whose numerical gradient is exact
    up to about 1e-9 relative, with an analytic gradient off by a controlled amount
    at least 2x away from each boundary.
  - Expected numerical gradients come from closed forms worked out by hand,
    never from another numerical-gradient helper. Nothing is imported from
    other test files.
"""

import numpy as np
import pytest

from autograd.tensor import Tensor

try:
    from autograd.gradcheck import grad_check, numerical_grad
except ImportError as exc:  # reported once per test by the fixture below, not at collection
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@pytest.fixture(autouse=True)
def _require_gradcheck_module():
    """Fail every test with one clear message while autograd/gradcheck.py is missing.

    A failing module-level import would be a collection error, which stops
    `python -m pytest` before any other test file runs.
    """
    if _IMPORT_ERROR is not None:
        pytest.fail(
            "ImportError: could not import numerical_grad and grad_check from "
            f"autograd/gradcheck.py ({_IMPORT_ERROR}). Create that module with "
            "both functions.",
            pytrace=False,
        )


DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-4


# ------------------------------------------------------------------ data helpers


def weights(shape):
    """Distinct constant weights in [0.5, 2]; a 0-d shape gives 0.5 (not 1)."""
    size = int(np.prod(shape))
    return np.linspace(0.5, 2.0, size).reshape(shape)


def symmetric(shape, seed):
    """Values in [-2, 2]."""
    return np.array(np.random.default_rng(seed).uniform(-2.0, 2.0, size=shape))


def positive(shape, seed):
    """Values in [0.5, 2]: safe for log, division and fractional powers."""
    return np.array(np.random.default_rng(seed).uniform(0.5, 2.0, size=shape))


def relu_safe(shape, seed):
    """Mixed signs, every |x| in [0.1, 1]: far from the kink at 0."""
    rng = np.random.default_rng(seed)
    magnitude = rng.uniform(0.1, 1.0, size=shape)
    sign = rng.choice([-1.0, 1.0], size=shape)
    return np.array(magnitude * sign)


def mixed_magnitude(shape, seed):
    """Mixed signs, |x| from 1e-9 to 2. Tiny values lose bits when eps is
    added and subtracted, so a restore by arithmetic is caught bitwise."""
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=shape)
    return np.array(sign * 10.0 ** rng.uniform(-9.0, 0.3, size=shape))


def tensors(*arrays, requires_grad=False):
    """Fresh leaf Tensors holding copies of the arrays.

    requires_grad defaults to False on purpose: grad_check must set it itself.
    """
    return [Tensor(a.copy(), requires_grad=requires_grad) for a in arrays]


def snapshot(inputs):
    """Exact bytes, dtype and shape of every input's data, for bitwise checks."""
    return [(t.data.tobytes(), t.data.dtype, t.data.shape) for t in inputs]


def assert_data_unchanged(inputs, before, when):
    for i, (t, (raw, dtype, shape)) in enumerate(zip(inputs, before)):
        assert t.data.shape == shape and t.data.dtype == dtype, (
            f"input {i}: data shape/dtype changed {when}"
        )
        assert t.data.tobytes() == raw, (
            f"input {i}: data is not bitwise identical {when}. Save each "
            "original value and write it back; adding and subtracting eps can "
            "leave rounding errors."
        )


def assert_verdict(result, expected, what):
    assert isinstance(result, (bool, np.bool_)), (
        f"grad_check must return a bool, got {type(result).__name__}"
    )
    assert bool(result) is expected, f"grad_check returned {result}, expected {expected}: {what}"


# ------------------------------------------------------------------ fake op helpers


def custom_unary(x, forward, backward):
    """A one-input op with forward(x_data) and a hand-written backward.

    backward(x_data, g) returns the contribution for x, where g = out.grad.
    It goes through accumulate_grad like every op in tensor.py.
    """
    out = Tensor(forward(x.data), requires_grad=x.requires_grad, _children=(x,), _op="custom")

    def _backward():
        x.accumulate_grad(backward(x.data, out.grad))

    out._backward = _backward
    return out


def custom_binary(a, b, forward, backward_a, backward_b):
    """A two-input op; backward_a/backward_b(a_data, b_data, g), or None to skip that branch."""
    out = Tensor(
        forward(a.data, b.data),
        requires_grad=a.requires_grad or b.requires_grad,
        _children=(a, b),
        _op="custom",
    )

    def _backward():
        if backward_a is not None:
            a.accumulate_grad(backward_a(a.data, b.data, out.grad))
        if backward_b is not None:
            b.accumulate_grad(backward_b(a.data, b.data, out.grad))

    out._backward = _backward
    return out


def analytic_grads(f, arrays):
    """Run backward directly on fresh tracked copies; None grads become zeros."""
    inputs = tensors(*arrays, requires_grad=True)
    loss = f(*inputs)
    if loss.requires_grad:  # a detached root has no path to any input
        loss.backward()
    return [np.zeros_like(t.data) if t.grad is None else np.asarray(t.grad) for t in inputs]


def assert_backward_is_wrong(f, arrays, true_grads):
    """Guard for negative tests: the fake op must really produce a wrong gradient."""
    got = analytic_grads(f, arrays)
    wrong = [
        g.shape != t.shape or not np.allclose(g, t, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
        for g, t in zip(got, true_grads)
    ]
    assert any(wrong), "test setup bug: the deliberately wrong op gave the correct gradient"


def linear_case(C, offset, seed=0):
    """f(x) = sum(C * x), whose backward reports C + offset instead of C.

    The numerical gradient of a linear function is C up to about 1e-10, so the
    analytic error is exactly `offset`, under the test's control.
    """
    C = np.asarray(C, dtype=np.float64)
    reported = C + np.broadcast_to(offset, C.shape)

    def f(x):
        return custom_unary(x, lambda d: C * d, lambda d, g: reported * g).sum()

    return f, tensors(symmetric(C.shape, seed))


# ================================================================== API shape


def test_numerical_grad_returns_a_list_with_one_float_array_per_input_in_order():
    inputs = tensors(symmetric((2, 3), 1), symmetric((3,), 2), symmetric((), 3))
    W = Tensor(weights((2, 3)))

    grads = numerical_grad(lambda x, b, s: ((x + b) * s * W).sum(), inputs)

    assert isinstance(grads, list), f"expected a list, got {type(grads).__name__}"
    assert len(grads) == 3, f"expected one gradient per input (3), got {len(grads)}"
    for i, (g, t) in enumerate(zip(grads, inputs)):
        assert isinstance(g, np.ndarray), (
            f"gradient {i} is a {type(g).__name__}, expected np.ndarray"
        )
        assert g.dtype == np.float64, f"gradient {i} has dtype {g.dtype}, expected float64"
        assert g.shape == t.shape, f"gradient {i} has shape {g.shape}, expected {t.shape}"


def test_numerical_grad_of_a_zero_dim_input_is_a_zero_dim_array():
    (x,) = tensors(np.array(1.5))

    (g,) = numerical_grad(lambda x: x * x * x, [x])

    assert isinstance(g, np.ndarray) and g.shape == (), (
        f"expected a shape-() ndarray, got {type(g).__name__} with shape {np.shape(g)}"
    )
    np.testing.assert_allclose(g, 3.0 * 1.5**2, atol=1e-7)


@pytest.mark.parametrize("correct", [True, False], ids=["pass", "fail"])
def test_grad_check_returns_a_python_bool(correct):
    offset = 0.0 if correct else 1.0
    f, inputs = linear_case(np.ones((2, 2)), offset)

    result = grad_check(f, inputs)

    assert type(result) is bool, f"expected a Python bool, got {type(result).__name__}"
    assert result is correct


# ================================================================== numerical_grad: hand computed


def test_numerical_grad_of_sum_of_squares_is_two_x():
    # Central differences are exact for a quadratic (up to rounding), so the
    # tolerance is tight; a forward difference would be off by eps.
    X = symmetric((2, 3), 4)

    (g,) = numerical_grad(lambda x: (x * x).sum(), tensors(X))

    np.testing.assert_allclose(g, 2.0 * X, atol=1e-7, err_msg="d/dx sum(x*x) = 2x")


def test_numerical_grad_of_weighted_sum_is_the_weights():
    # Non-square shape and distinct weights: perturbing the wrong element
    # (wrong index order, always the first element) gives a different array.
    X = symmetric((2, 3), 5)
    W = weights((2, 3))

    (g,) = numerical_grad(lambda x: (Tensor(W) * x).sum(), tensors(X))

    np.testing.assert_allclose(g, W, atol=1e-7, err_msg="d/dx sum(W*x) = W, element by element")


def test_numerical_grad_of_two_input_product():
    # f = sum(x * x * y): df/dx = 2 x y, df/dy = x^2.
    X = symmetric((2, 3), 6)
    Y = symmetric((2, 3), 7)

    gx, gy = numerical_grad(lambda x, y: (x * x * y).sum(), tensors(X, Y))

    np.testing.assert_allclose(gx, 2.0 * X * Y, atol=1e-7, err_msg="gradient of the first input")
    np.testing.assert_allclose(gy, X**2, atol=1e-7, err_msg="gradient of the second input")


def test_numerical_grad_with_broadcast_inputs_of_different_shapes():
    # f = sum((x + b) * s * W) with x (2, 3), b (3,), s 0-d.
    # df/dx = s W, df/db = s * sum over rows of W, df/ds = sum((x + b) W).
    X = symmetric((2, 3), 8)
    B = symmetric((3,), 9)
    S = np.array(1.25)
    W = weights((2, 3))

    gx, gb, gs = numerical_grad(lambda x, b, s: ((x + b) * s * Tensor(W)).sum(), tensors(X, B, S))

    np.testing.assert_allclose(gx, S * W, atol=1e-7)
    np.testing.assert_allclose(gb, S * W.sum(axis=0), atol=1e-7)
    np.testing.assert_allclose(gs, ((X + B) * W).sum(), atol=1e-7)


def test_numerical_grad_of_an_input_f_ignores_is_exactly_zero():
    X = symmetric((2, 3), 10)
    Y = symmetric((4,), 11)

    gx, gy = numerical_grad(lambda x, y: (x * x).sum(), tensors(X, Y))

    np.testing.assert_array_equal(gy, np.zeros(4), err_msg="f does not use y, so its gradient is 0")
    np.testing.assert_allclose(gx, 2.0 * X, atol=1e-7)


def test_numerical_grad_returns_the_gradients_in_input_order():
    # f(x, y) = sum(x * y): df/dx = y and df/dy = x, so a swapped order is visible.
    X = symmetric((3, 2), 12)
    Y = symmetric((3, 2), 13)

    gx, gy = numerical_grad(lambda x, y: (x * y).sum(), tensors(X, Y))

    np.testing.assert_allclose(gx, Y, atol=1e-7)
    np.testing.assert_allclose(gy, X, atol=1e-7)


def test_numerical_grad_of_a_combination_matches_the_closed_form():
    # f = sum(2 exp(x) + 3 x^3) has gradient 2 exp(x) + 9 x^2. Comparing with the
    # closed form (not with the two pieces) also catches a wrong step size, a
    # one-sided difference or a sign flip, which a pure linearity check cannot.
    X = symmetric((2, 3), 14)

    (g,) = numerical_grad(lambda x: x.exp().sum() * 2.0 + (x**3).sum() * 3.0, tensors(X))

    np.testing.assert_allclose(g, 2.0 * np.exp(X) + 9.0 * X**2, atol=1e-7, rtol=1e-7)


# ================================================================== numerical_grad: formula and eps


def test_numerical_grad_is_exact_for_a_quadratic_even_with_large_eps():
    # ((x + h)^2 - (x - h)^2) / (2h) = 2x for ANY h: the central formula.
    X = symmetric((2, 3), 15)

    (g,) = numerical_grad(lambda x: (x * x).sum(), tensors(X), eps=0.5)

    np.testing.assert_allclose(
        g,
        2.0 * X,
        atol=1e-9,
        err_msg="central differences are exact on a quadratic; use (f(x+eps) - f(x-eps)) / (2 eps)",
    )


def test_numerical_grad_of_a_cubic_uses_the_given_eps_and_central_formula():
    # ((x + h)^3 - (x - h)^3) / (2h) = 3x^2 + h^2 exactly. With h = 1e-2 the
    # h^2 = 1e-4 term proves that eps is honored and the formula is central
    # (a forward difference gives 3x^2 + 3xh + h^2).
    X = symmetric((2, 3), 16)
    eps = 1e-2

    (g,) = numerical_grad(lambda x: (x**3).sum(), tensors(X), eps=eps)

    np.testing.assert_allclose(g, 3.0 * X**2 + eps**2, atol=1e-9)


def test_numerical_grad_of_exp_with_large_eps_matches_the_closed_form():
    # (e^(x+h) - e^(x-h)) / (2h) = e^x sinh(h) / h exactly.
    X = symmetric((2, 3), 17)
    eps = 0.1

    (g,) = numerical_grad(lambda x: x.exp().sum(), tensors(X), eps=eps)

    np.testing.assert_allclose(g, np.exp(X) * np.sinh(eps) / eps, rtol=1e-9)


def test_numerical_grad_default_eps_is_accurate_on_exp():
    # The default eps (1e-6) leaves an error of order 1e-9 on exp; a default
    # that is too large (1e-3 or more) is off by more than 5e-8.
    X = np.random.default_rng(18).uniform(0.5, 1.5, size=(2, 3))

    (g,) = numerical_grad(lambda x: x.exp().sum(), tensors(X))

    np.testing.assert_allclose(g, np.exp(X), rtol=0, atol=5e-8)


@pytest.mark.parametrize("eps", [1e-4, 1e-5])  # 1e-6 is the default, tested above
def test_numerical_grad_stays_accurate_as_eps_shrinks_on_a_smooth_function(eps):
    X = symmetric((2, 3), 19)

    (g,) = numerical_grad(lambda x: x.tanh().sum(), tensors(X), eps=eps)

    np.testing.assert_allclose(g, 1.0 - np.tanh(X) ** 2, atol=1e-7)


# ================================================================== numerical_grad: side effects


def test_numerical_grad_restores_input_data_bitwise():
    X = mixed_magnitude((3, 4), 20)
    # Guard: on this data, x + eps - eps differs from x for some element, so
    # a sloppy restore would be caught.
    assert np.any((X + 1e-6) - 1e-6 != X)
    inputs = tensors(X)
    before = snapshot(inputs)

    numerical_grad(lambda x: (x * x).sum(), inputs)

    assert_data_unchanged(inputs, before, "after numerical_grad")
    np.testing.assert_array_equal(inputs[0].data, X)


def test_numerical_grad_restores_every_input_bitwise():
    inputs = tensors(
        mixed_magnitude((2, 3), 21), mixed_magnitude((3,), 22), mixed_magnitude((), 23)
    )
    before = snapshot(inputs)

    numerical_grad(lambda x, b, s: ((x + b) * s).exp().sum(), inputs)

    assert_data_unchanged(inputs, before, "after numerical_grad with three inputs")


def test_numerical_grad_does_not_touch_grad_or_requires_grad():
    x, y = tensors(symmetric((2, 3), 24), symmetric((2, 3), 25))
    x.requires_grad = True
    sentinel = np.full((2, 3), 7.0)
    x.grad = sentinel
    sentinel_copy = sentinel.copy()

    numerical_grad(lambda x, y: (x * y).sum(), [x, y])

    assert x.grad is sentinel, "numerical_grad replaced x.grad; it must only run forward passes"
    np.testing.assert_array_equal(x.grad, sentinel_copy, err_msg="numerical_grad changed x.grad")
    assert y.grad is None, "numerical_grad set y.grad; it must only run forward passes"
    assert x.requires_grad is True and y.requires_grad is False, "requires_grad flags changed"


@pytest.mark.parametrize("out_shape", [(2,), (1,)], ids=["shape-2", "shape-1"])
def test_numerical_grad_raises_value_error_for_non_scalar_output(out_shape):
    # (1,) has a single element, so float() would accept it: check ndim.
    inputs = tensors(symmetric(out_shape, 28))
    before = snapshot(inputs)

    with pytest.raises(ValueError):
        numerical_grad(lambda x: x * 2.0, inputs)

    assert_data_unchanged(inputs, before, "after the ValueError")


# =============================================================== grad_check: correct gradients pass


def weighted_sum(op, *arrays):
    """f(*inputs) = sum(op(*inputs) * W), with distinct weights W of op's output shape."""
    out_shape = op(*[Tensor(a) for a in arrays]).shape
    W = Tensor(weights(out_shape))

    def f(*inputs):
        return (op(*inputs) * W).sum()

    return f, tensors(*arrays)


def case_reused_inputs():
    # x appears five times and y three times in one expression.
    def f(x, y):
        return (x * x * y + x / y - (x - y) ** 2 * x).sum()

    return f, tensors(symmetric((2, 3), 40), positive((2, 3), 41))


def case_output_used_twice():
    W = Tensor(weights((3, 2)))

    def f(x):
        h = x.tanh()
        return (h * h + h * W).sum()

    return f, tensors(symmetric((3, 2), 42))


def case_zero_dim_chain():
    def f(x):
        return x * x * 3.0 + x.exp() - x.tanh() / x

    return f, tensors(np.array(0.7))


def case_mlp_tanh():
    # y = tanh(x @ w1 + b1) @ w2 + b2; loss = mean((y - t)^2) + mean(logsumexp(y)).
    target = Tensor(symmetric((4, 2), 50))

    def f(x, w1, b1, w2, b2):
        y = (x @ w1 + b1).tanh() @ w2 + b2
        return ((y - target) ** 2).mean() + y.exp().sum(axis=1).log().mean()

    return f, tensors(
        symmetric((4, 3), 51),
        symmetric((3, 5), 52) * 0.5,
        symmetric((5,), 53),
        symmetric((5, 2), 54),
        symmetric((2,), 55),
    )


def case_mlp_relu():
    X, W1, B1 = symmetric((4, 3), 60), symmetric((3, 5), 61), symmetric((5,), 62)
    # Guard: no pre-activation may sit near the relu kink.
    assert np.min(np.abs(X @ W1 + B1)) > 1e-3

    def f(x, w1, b1, w2):
        return ((x @ w1 + b1).relu() @ w2).sum() * 0.5

    return f, tensors(X, W1, B1, symmetric((5, 2), 63))


S23, S3 = (2, 3), (3,)

POSITIVE_CASES = [
    pytest.param(
        lambda: weighted_sum(lambda x, y: x + y, symmetric(S23, 1), symmetric(S23, 2)), id="add"
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, b: x + b, symmetric(S23, 1), symmetric(S3, 2)),
        id="add-broadcast-row",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, b: x + b, symmetric(S23, 1), symmetric((2, 1), 2)),
        id="add-broadcast-col",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, s: x + s, symmetric(S23, 1), symmetric((), 2)),
        id="add-broadcast-0d",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, y: x - y, symmetric((4, 1, 3), 1), symmetric(S23, 2)),
        id="sub-broadcast-both",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, y: x * y, symmetric(S23, 1), symmetric(S3, 2)),
        id="mul-broadcast",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x, y: x / y, symmetric(S23, 1), positive(S3, 2)),
        id="div-broadcast",
    ),
    pytest.param(lambda: weighted_sum(lambda y: 1.0 / y, positive(S23, 2)), id="rtruediv"),
    pytest.param(lambda: weighted_sum(lambda x: x**3, symmetric(S23, 1)), id="pow-int"),
    pytest.param(lambda: weighted_sum(lambda x: x**2.5, positive(S23, 1)), id="pow-fractional"),
    pytest.param(lambda: weighted_sum(lambda x: x**-1.5, positive(S23, 1)), id="pow-negative"),
    pytest.param(lambda: weighted_sum(lambda x: -x, symmetric(S23, 1)), id="neg"),
    pytest.param(lambda: weighted_sum(lambda x: x.sum(), symmetric(S23, 1)), id="sum-all"),
    pytest.param(lambda: weighted_sum(lambda x: x.sum(axis=0), symmetric(S23, 1)), id="sum-axis0"),
    pytest.param(
        lambda: weighted_sum(lambda x: x.sum(axis=1, keepdims=True), symmetric(S23, 1)),
        id="sum-axis1-keepdims",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.sum(axis=-1), symmetric((2, 3, 4), 1)),
        id="sum-negative-axis",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.sum(axis=(0, 2)), symmetric((2, 3, 4), 1)),
        id="sum-tuple-axes",
    ),
    pytest.param(lambda: weighted_sum(lambda x: x.mean(), symmetric(S23, 1)), id="mean-all"),
    pytest.param(
        lambda: weighted_sum(lambda x: x.mean(axis=1), symmetric(S23, 1)), id="mean-axis1"
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.mean(axis=0, keepdims=True), symmetric((3, 4), 1)),
        id="mean-keepdims",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.reshape((3, 4)), symmetric((2, 6), 1)), id="reshape"
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.reshape((-1,)), symmetric((2, 3, 2), 1)),
        id="reshape-flatten",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.transpose(), symmetric((2, 3), 1)), id="transpose-2d"
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.transpose((2, 0, 1)), symmetric((2, 3, 4), 1)),
        id="transpose-axes",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((2, 3), 1), symmetric((3, 4), 2)),
        id="matmul-2d",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((3,), 1), symmetric((3, 4), 2)),
        id="matmul-1d-2d",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((2, 3), 1), symmetric((3,), 2)),
        id="matmul-2d-1d",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((3,), 1), symmetric((3,), 2)),
        id="matmul-1d-1d",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((2, 3, 4), 1), symmetric((2, 4, 5), 2)),
        id="matmul-batched",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((2, 3, 4), 1), symmetric((4, 5), 2)),
        id="matmul-batch-broadcast",
    ),
    pytest.param(
        lambda: weighted_sum(lambda a, b: a @ b, symmetric((1, 3, 4), 1), symmetric((2, 4, 5), 2)),
        id="matmul-batch-dim-1",
    ),
    pytest.param(
        lambda: weighted_sum(lambda x: x.relu(), relu_safe((3, 4), 1)), id="relu-away-from-kink"
    ),
    pytest.param(lambda: weighted_sum(lambda x: x.tanh(), symmetric((3, 4), 1)), id="tanh"),
    pytest.param(lambda: weighted_sum(lambda x: x.exp(), symmetric((3, 4), 1)), id="exp"),
    pytest.param(lambda: weighted_sum(lambda x: x.log(), positive((3, 4), 1)), id="log"),
    pytest.param(lambda: weighted_sum(lambda x: x.exp(), symmetric((), 1)), id="zero-dim-exp"),
    pytest.param(
        lambda: weighted_sum(lambda s, v: (s * v).tanh(), symmetric((), 1), symmetric((4,), 2)),
        id="zero-dim-times-vector",
    ),
    pytest.param(case_zero_dim_chain, id="zero-dim-chain"),
    pytest.param(case_reused_inputs, id="reused-inputs"),
    pytest.param(case_output_used_twice, id="output-used-twice"),
    pytest.param(case_mlp_tanh, id="mlp-tanh"),
    pytest.param(case_mlp_relu, id="mlp-relu"),
]


@pytest.mark.parametrize("build", POSITIVE_CASES)
def test_grad_check_passes_on_correct_gradients(build):
    f, inputs = build()

    result = grad_check(f, inputs)

    assert_verdict(
        result, True, "every op in tensor.py has a correct gradient, so the check must pass"
    )


def test_grad_check_works_on_inputs_that_already_require_grad():
    f, _ = weighted_sum(lambda x, y: x * y, symmetric(S23, 1), symmetric(S23, 2))
    inputs = tensors(symmetric(S23, 1), symmetric(S23, 2), requires_grad=True)

    assert_verdict(grad_check(f, inputs), True, "inputs that already have requires_grad=True")


# ================================================================= grad_check: wrong gradients fail


def neg_factor_two():
    # tanh backward doubled.
    X, W = symmetric(S23, 70), weights(S23)

    def f(x):
        return (
            custom_unary(x, np.tanh, lambda d, g: 2.0 * g * (1.0 - np.tanh(d) ** 2)) * Tensor(W)
        ).sum()

    return f, [X], [W * (1.0 - np.tanh(X) ** 2)]


def neg_wrong_sign():
    X, W = symmetric(S23, 71), weights(S23)

    def f(x):
        return (custom_unary(x, np.exp, lambda d, g: -g * np.exp(d)) * Tensor(W)).sum()

    return f, [X], [W * np.exp(X)]


def neg_wrong_formula():
    # Classic tanh bug: 1 - x^2 instead of 1 - tanh(x)^2.
    X, W = symmetric(S23, 72), weights(S23)

    def f(x):
        return (custom_unary(x, np.tanh, lambda d, g: g * (1.0 - d**2)) * Tensor(W)).sum()

    return f, [X], [W * (1.0 - np.tanh(X) ** 2)]


def neg_relative_error(rel):
    # x^3 backward off by a relative factor (1 + rel); |gradient| >= 0.375.
    def build():
        X, W = positive(S23, 73), weights(S23)

        def f(x):
            return (
                custom_unary(x, lambda d: d**3, lambda d, g: g * 3.0 * d**2 * (1.0 + rel))
                * Tensor(W)
            ).sum()

        return f, [X], [W * 3.0 * X**2]

    return build


def neg_one_wrong_element():
    # 600 elements, only the one in the middle is off by 0.05. Per element
    # that is far outside tolerance; summed or averaged over the whole array
    # it would hide.
    shape, bad = (20, 30), (10, 15)
    X, W = symmetric(shape, 74) * 0.5, weights(shape)

    def buggy(d, g):
        grad = g * np.exp(d)
        grad[bad] += 0.05
        return grad

    def f(x):
        return (custom_unary(x, np.exp, buggy) * Tensor(W)).sum()

    return f, [X], [W * np.exp(X)]


def neg_missing_product_branch():
    # x * y whose backward forgets the gradient of the SECOND operand.
    X, Y, W = symmetric(S23, 75), symmetric(S23, 76), weights(S23)

    def f(x, y):
        op = custom_binary(x, y, lambda a, b: a * b, lambda a, b, g: g * b, None)
        return (op * Tensor(W)).sum()

    return f, [X, Y], [W * Y, W * X]


def neg_wrong_only_on_last_of_three_inputs():
    X, Y, Z, W = symmetric(S23, 77), symmetric(S23, 78), symmetric(S23, 79), weights(S23)

    def f(x, y, z):
        bad_exp = custom_unary(z, np.exp, lambda d, g: 1.5 * g * np.exp(d))
        return ((x * y + bad_exp) * Tensor(W)).sum()

    return f, [X, Y, Z], [W * Y, W * X, W * np.exp(Z)]


def neg_overwrites_instead_of_accumulating():
    # A square op that ASSIGNS x.grad instead of adding to it, used twice on
    # the same leaf: whichever backward runs last wins, the sum is lost.
    X, W1, W2 = symmetric(S23, 80), weights(S23), weights(S23)[::-1].copy()

    def overwriting_square(x):
        out = Tensor(x.data**2, requires_grad=x.requires_grad, _children=(x,), _op="custom")

        def _backward():
            x.grad = 2.0 * x.data * out.grad

        out._backward = _backward
        return out

    def f(x):
        return (overwriting_square(x) * Tensor(W1) + overwriting_square(x) * Tensor(W2)).sum()

    return f, [X], [2.0 * X * (W1 + W2)]


def neg_transposed_matmul_grad():
    # dA = g @ B instead of g @ B^T; B is square and not symmetric so the
    # shapes still fit and only the values are wrong.
    A, B, W = symmetric((2, 3), 81), symmetric((3, 3), 82), weights((2, 3))
    assert not np.allclose(B, B.T)

    def f(a, b):
        op = custom_binary(a, b, lambda a, b: a @ b, lambda a, b, g: g @ b, lambda a, b, g: a.T @ g)
        return (op * Tensor(W)).sum()

    return f, [A, B], [W @ B.T, A.T @ W]


def neg_wrong_broadcast_reduction():
    # x (4, 3) + b (3,) whose backward averages over the batch instead of summing.
    X, B, W = symmetric((4, 3), 83), symmetric((3,), 84), weights((4, 3))

    def f(x, b):
        op = custom_binary(
            x, b, lambda a, b: a + b, lambda a, b, g: g, lambda a, b, g: g.mean(axis=0)
        )
        return (op * Tensor(W)).sum()

    return f, [X, B], [W, W.sum(axis=0)]


def neg_nan_in_one_element():
    X, W = symmetric(S23, 85), weights(S23)

    def buggy(d, g):
        grad = g * np.exp(d)
        grad[1, 2] = np.nan
        return grad

    def f(x):
        return (custom_unary(x, np.exp, buggy) * Tensor(W)).sum()

    return f, [X], [W * np.exp(X)]


def neg_detached_input():
    # Tensor(x.data) cuts the graph: backward never reaches x (its .grad stays
    # None) but f does depend on x, so the numerical gradient is 2 x W.
    X, W = symmetric(S23, 86), weights(S23)

    def f(x):
        return (Tensor(x.data) ** 2 * Tensor(W)).sum()

    return f, [X], [2.0 * X * W]


NEGATIVE_CASES = [
    pytest.param(neg_factor_two, id="factor-two"),
    pytest.param(neg_wrong_sign, id="wrong-sign"),
    pytest.param(neg_wrong_formula, id="tanh-uses-x-not-tanh-x"),
    pytest.param(neg_relative_error(1e-2), id="relative-error-1e-2"),
    pytest.param(neg_relative_error(1e-3), id="relative-error-1e-3"),
    pytest.param(neg_one_wrong_element, id="one-wrong-element-of-600"),
    pytest.param(neg_missing_product_branch, id="missing-product-branch"),
    pytest.param(neg_wrong_only_on_last_of_three_inputs, id="wrong-on-last-input"),
    pytest.param(neg_overwrites_instead_of_accumulating, id="overwrites-not-accumulates"),
    pytest.param(neg_transposed_matmul_grad, id="transposed-matmul-grad"),
    pytest.param(neg_wrong_broadcast_reduction, id="mean-instead-of-sum-over-broadcast"),
    pytest.param(neg_nan_in_one_element, id="nan-in-one-element"),
    pytest.param(neg_detached_input, id="detached-input-grad-none"),
]


@pytest.mark.parametrize("build", NEGATIVE_CASES)
def test_grad_check_fails_on_wrong_gradient(build):
    f, arrays, true_grads = build()
    assert_backward_is_wrong(f, arrays, true_grads)

    result = grad_check(f, tensors(*arrays))

    assert_verdict(result, False, "the op's backward is deliberately wrong, so the check must fail")


def test_grad_check_fails_when_a_correct_valued_grad_has_a_broadcastable_wrong_shape():
    # b has shape (3,) but its backward plants a (1, 3) gradient (bypassing
    # accumulate_grad). The values are right, and np.allclose would broadcast
    # them, so only an explicit shape check catches it.
    X, B, W = symmetric((2, 3), 87), symmetric((3,), 88), weights((2, 3))

    def f(x, b):
        out = Tensor(x.data + b.data, requires_grad=True, _children=(x, b), _op="custom")

        def _backward():
            x.accumulate_grad(out.grad)
            b.grad = out.grad.sum(axis=0, keepdims=True)

        out._backward = _backward
        return (out * Tensor(W)).sum()

    got = analytic_grads(f, [X, B])
    assert got[1].shape == (1, 3), "test setup bug: the fake should plant a (1, 3) gradient"

    assert_verdict(
        grad_check(f, tensors(X, B)), False, "gradient of shape (1, 3) for an input of shape (3,)"
    )


def test_grad_check_fails_when_a_zero_dim_input_gets_a_one_element_grad():
    S, V, W = np.array(0.8), symmetric((4,), 89), weights((4,))

    def f(s, v):
        out = Tensor(s.data * v.data, requires_grad=True, _children=(s, v), _op="custom")

        def _backward():
            v.accumulate_grad(out.grad * s.data)
            s.grad = np.array([(out.grad * v.data).sum()])

        out._backward = _backward
        return (out * Tensor(W)).sum()

    got = analytic_grads(f, [S, V])
    assert got[0].shape == (1,), "test setup bug: the fake should plant a (1,) gradient"

    assert_verdict(grad_check(f, tensors(S, V)), False, "gradient of shape (1,) for a 0-d input")


# ================================================================== tolerance semantics


def test_default_tolerance_accepts_an_error_well_inside_it():
    # |g| = 1: default tolerance is 1e-5 + 1e-4 * 1 = 1.1e-4. Error 5e-5.
    f, inputs = linear_case(np.ones((2, 3)), 5e-5)

    assert_verdict(grad_check(f, inputs), True, "error 5e-5 with default tolerance 1.1e-4")


def test_default_tolerance_rejects_an_error_well_outside_it():
    f, inputs = linear_case(np.ones((2, 3)), 2.5e-4)

    assert_verdict(grad_check(f, inputs), False, "error 2.5e-4 with default tolerance 1.1e-4")


def test_small_relative_error_within_rtol_passes():
    # Relative error 1e-5 on gradients of size 0.5 to 2: well inside rtol.
    C = weights((2, 3))
    f, inputs = linear_case(C, 1e-5 * C)

    assert_verdict(
        grad_check(f, inputs), True, "relative error 1e-5 is below the default rtol 1e-4"
    )


def test_atol_matters_when_the_true_gradient_is_zero():
    # True gradient 0, so rtol * |numeric| is 0 and only atol (1e-5) can pass it.
    f, inputs = linear_case(np.zeros((2, 3)), 5e-6)

    assert_verdict(grad_check(f, inputs), True, "error 5e-6 on a zero gradient is within atol 1e-5")


def test_atol_bounds_the_error_when_the_true_gradient_is_zero():
    f, inputs = linear_case(np.zeros((2, 3)), 2e-5)

    assert_verdict(grad_check(f, inputs), False, "error 2e-5 on a zero gradient exceeds atol 1e-5")


def test_rtol_matters_for_large_gradients():
    # |g| = 1e4: tolerance is about 1e-4 * 1e4 = 1. Error 0.5 (relative 5e-5)
    # must pass, although it is far above atol.
    f, inputs = linear_case(np.full((2, 3), 1e4), 0.5)

    assert_verdict(grad_check(f, inputs), True, "relative error 5e-5 on gradients of size 1e4")


def test_rtol_bounds_the_error_for_large_gradients():
    f, inputs = linear_case(np.full((2, 3), 1e4), 2.0)

    assert_verdict(grad_check(f, inputs), False, "relative error 2e-4 on gradients of size 1e4")


def test_tolerance_is_per_element_not_scaled_by_the_largest_gradient():
    # One gradient is 1e4, the rest are 1. An error of 0.1 on a gradient of
    # size 1 is wrong, even though 0.1 is small next to rtol * 1e4 = 1.
    C = np.ones((2, 3))
    C[0, 0] = 1e4
    offset = np.zeros((2, 3))
    offset[1, 2] = 0.1
    f, inputs = linear_case(C, offset)

    assert_verdict(grad_check(f, inputs), False, "error 0.1 on an element whose gradient is 1")


@pytest.mark.parametrize(
    "atol, expected",
    [(1e-2, True), (1e-3, False)],
    ids=["atol-1e-2-passes", "atol-1e-3-fails"],
)
def test_custom_atol_is_honored(atol, expected):
    f, inputs = linear_case(np.zeros((2, 3)), 5e-3)

    assert_verdict(
        grad_check(f, inputs, atol=atol, rtol=0.0), expected, f"error 5e-3 with atol={atol}, rtol=0"
    )


@pytest.mark.parametrize(
    "rtol, expected",
    [(0.1, True), (0.01, False)],
    ids=["rtol-0.1-passes", "rtol-0.01-fails"],
)
def test_custom_rtol_is_honored(rtol, expected):
    f, inputs = linear_case(np.ones((2, 3)), 0.05)

    assert_verdict(
        grad_check(f, inputs, atol=0.0, rtol=rtol),
        expected,
        f"error 0.05 on |g| = 1 with atol=0, rtol={rtol}",
    )


@pytest.mark.parametrize(
    "offset, expected",
    [(0.4, True), (0.8, False)],
    ids=["analytic-1.4-passes", "analytic-1.8-fails"],
)
def test_rtol_is_relative_to_the_numerical_gradient(offset, expected):
    # numeric = 1, rtol = 0.5, atol = 0: the tolerance is 0.5 * |numeric| = 0.5.
    # An analytic 1.8 is off by 0.8 and must fail, although 0.8 < 0.5 * 1.8.
    f, inputs = linear_case(np.ones((2, 3)), offset)

    assert_verdict(
        grad_check(f, inputs, atol=0.0, rtol=0.5),
        expected,
        f"analytic {1 + offset} vs numeric 1 with rtol=0.5 measured against the numeric value",
    )


def test_grad_check_passes_eps_to_numerical_grad():
    # For x^3 the numeric gradient is 3x^2 + eps^2. With eps = 0.5 that is
    # off by 0.25, so a correct analytic gradient must fail the check.
    X, W = symmetric(S23, 90), Tensor(weights(S23))

    def f(x):
        return (x**3 * W).sum()

    assert_verdict(grad_check(f, tensors(X)), True, "x^3 with the default eps")
    assert_verdict(
        grad_check(f, tensors(X), eps=0.5),
        False,
        "x^3 with eps=0.5 shifts the numeric gradient by 0.25",
    )


# ================================================================== robustness


def test_grad_check_sets_requires_grad_itself_and_restores_the_flags():
    X, Y = symmetric(S23, 91), symmetric(S23, 92)
    x = Tensor(X.copy(), requires_grad=False)
    y = Tensor(Y.copy(), requires_grad=True)

    result = grad_check(lambda x, y: (x * y * x).sum(), [x, y])

    assert_verdict(
        result, True, "requires_grad=False inputs must be turned on by grad_check before calling f"
    )
    assert x.requires_grad is False, "grad_check must restore requires_grad=False afterwards"
    assert y.requires_grad is True, "grad_check must restore requires_grad=True afterwards"


@pytest.mark.parametrize("correct", [True, False], ids=["passing-check", "failing-check"])
def test_grad_check_leaves_input_data_bitwise_unchanged(correct):
    X, B = mixed_magnitude((3, 4), 93), mixed_magnitude((4,), 94)
    assert np.any((X + 1e-6) - 1e-6 != X)
    scale = 1.0 if correct else 1.1

    def f(x, b):
        return custom_unary(x + b, np.tanh, lambda d, g: scale * g * (1.0 - np.tanh(d) ** 2)).sum()

    inputs = tensors(X, B)
    before = snapshot(inputs)

    assert_verdict(grad_check(f, inputs), correct, "tanh with scale %s" % scale)
    assert_data_unchanged(inputs, before, "after grad_check")


def test_grad_check_leaves_the_analytic_gradient_of_this_call_in_grad():
    X, W = symmetric(S23, 95), weights(S23)
    (x,) = tensors(X)

    def f(x):
        return (x * x * Tensor(W)).sum()

    grad_check(f, [x])
    grad_check(f, [x])

    np.testing.assert_allclose(
        x.grad,
        2.0 * X * W,
        err_msg="after two calls x.grad must hold one gradient, not two added together",
    )


def test_grad_check_twice_on_correct_gradients_passes_both_times():
    f, inputs = case_mlp_tanh()

    assert_verdict(grad_check(f, inputs), True, "first call")
    assert_verdict(
        grad_check(f, inputs), True, "second call on the same inputs (stale grads must be reset)"
    )


def test_grad_check_twice_on_a_half_gradient_fails_both_times():
    # Backward reports half the true gradient. If grads were not reset, the
    # second call would add another half and the check would falsely pass.
    X, W = symmetric(S23, 96), weights(S23)

    def f(x):
        return (custom_unary(x, np.exp, lambda d, g: 0.5 * g * np.exp(d)) * Tensor(W)).sum()

    inputs = tensors(X)

    assert_verdict(grad_check(f, inputs), False, "first call on a half gradient")
    assert_verdict(
        grad_check(f, inputs),
        False,
        "second call: a leaked half from the first call must not complete it",
    )


def test_garbage_stale_grad_does_not_change_a_passing_result():
    X, Y = symmetric(S23, 97), symmetric(S3, 98)
    x, y = tensors(X, Y, requires_grad=True)
    x.grad = np.full(S23, 123.0)
    y.grad = np.full(S3, -55.0)

    result = grad_check(lambda x, y: ((x + y) ** 2).sum(), [x, y])

    assert_verdict(result, True, "stale .grad values set before the call must be discarded")


def test_stale_correct_grad_does_not_mask_a_missing_backward():
    # x.grad already holds the TRUE gradient, but f's graph never reaches x.
    # Reusing the stale value would make a broken f look correct.
    X, W = symmetric(S23, 99), weights(S23)
    (x,) = tensors(X, requires_grad=True)
    x.grad = 2.0 * X * W

    def f(x):
        return (Tensor(x.data) ** 2 * Tensor(W)).sum()

    assert_verdict(
        grad_check(f, [x]), False, "a stale correct .grad must not stand in for a missing backward"
    )


@pytest.mark.parametrize("requires_grad", [False, True], ids=["untracked", "tracked"])
def test_input_that_f_ignores_passes(requires_grad):
    # f never uses y: its .grad stays None, which counts as a zero gradient,
    # and the numerical gradient is exactly zero too.
    X, Y = symmetric(S23, 100), symmetric((4,), 101)
    x, y = tensors(X, Y, requires_grad=requires_grad)

    assert_verdict(grad_check(lambda x, y: (x * x).sum(), [x, y]), True, "f does not depend on y")


def test_constant_function_passes():
    # f depends on no input at all: every gradient is zero both ways.
    inputs = tensors(symmetric(S23, 102), symmetric(S3, 103))

    assert_verdict(grad_check(lambda x, y: Tensor(3.0), inputs), True, "f is a constant")


@pytest.mark.parametrize("out_shape", [(2,), (1,)], ids=["shape-2", "shape-1"])
def test_grad_check_raises_value_error_for_non_scalar_output(out_shape):
    inputs = tensors(symmetric(out_shape, 104))
    before = snapshot(inputs)

    with pytest.raises(ValueError):
        grad_check(lambda x: x * 2.0, inputs)

    assert_data_unchanged(inputs, before, "after the ValueError")


# ================================================================== exceptions raised inside f


def failing_after(n_good_calls):
    """f = sum of squares of all its inputs; raises RuntimeError on call number n_good_calls + 1."""
    state = {"calls": 0}

    def f(*xs):
        state["calls"] += 1
        if state["calls"] > n_good_calls:
            raise RuntimeError("boom")
        return sum((x * x).sum() for x in xs)

    return f


@pytest.mark.parametrize("n_good_calls", [0, 1, 2, 5], ids=lambda n: f"raises-on-call-{n + 1}")
def test_numerical_grad_restores_data_when_f_raises(n_good_calls):
    # Call 1 happens with an element nudged to x + eps, call 2 with x - eps,
    # later calls inside the loop over elements: the data must come back
    # bitwise identical whichever call fails.
    inputs = tensors(np.array([1e-9, -0.37, 1.9, 0.123456789, -1e-5, 0.5]))
    before = snapshot(inputs)

    with pytest.raises(RuntimeError, match="boom"):
        numerical_grad(failing_after(n_good_calls), inputs)

    assert_data_unchanged(inputs, before, "after f raised inside numerical_grad")


@pytest.mark.parametrize("n_good_calls", [0, 1, 2, 5], ids=lambda n: f"raises-on-call-{n + 1}")
def test_grad_check_restores_data_and_flags_when_f_raises(n_good_calls):
    # Call 1 is grad_check's own forward pass; calls 2 and later are inside
    # numerical_grad. Either way the exception propagates and nothing is left
    # modified: data bitwise identical, requires_grad flags back to the originals.
    inputs = tensors(np.array([1e-9, -0.37, 1.9]), np.array([0.123456789, -1e-5]))
    inputs[0].requires_grad = False
    inputs[1].requires_grad = True
    before = snapshot(inputs)
    flags = [t.requires_grad for t in inputs]

    with pytest.raises(RuntimeError, match="boom"):
        grad_check(failing_after(n_good_calls), inputs)

    assert_data_unchanged(inputs, before, "after f raised inside grad_check")
    assert [t.requires_grad for t in inputs] == flags


# ------------------------------------------------ coverage gaps (Layer 1 review)


def test_grad_check_checks_the_output_shape_before_it_calls_backward(monkeypatch):
    # Tensor.backward raises the same ValueError for a non-scalar root, so the
    # test above passes even if grad_check's own check is deleted. Forbidding
    # backward makes that check observable.
    def forbidden(self):
        raise AssertionError("backward() ran before grad_check checked the output shape")

    monkeypatch.setattr(Tensor, "backward", forbidden)
    with pytest.raises(ValueError):
        grad_check(lambda x: x * 2.0, tensors(symmetric((2,), 200)))


def test_flags_are_restored_after_the_non_scalar_error():
    inputs = tensors(symmetric((2,), 201), symmetric((3,), 202))
    with pytest.raises(ValueError):
        grad_check(lambda x, y: x * 2.0, inputs)
    assert [t.requires_grad for t in inputs] == [False, False]


def test_exceptions_raised_inside_backward_propagate_and_restore_state():
    # Contract item 8 names backward() as well as f. Every other exception test
    # raises from f, so a try/except around backward() would go unnoticed.
    def bad_backward(data, g):
        raise RuntimeError("backward boom")

    def f(x):
        return custom_unary(x, lambda d: d * 2.0, bad_backward).sum()

    inputs = tensors(symmetric(S23, 203))
    before = snapshot(inputs)

    with pytest.raises(RuntimeError, match="backward boom"):
        grad_check(f, inputs)

    assert_data_unchanged(inputs, before, "after backward() raised")
    assert inputs[0].requires_grad is False


def test_numerical_grad_restores_a_later_input_when_f_raises_while_it_is_nudged():
    # Input 0 has 3 elements = calls 1-6; call 7 nudges input 1 to x + eps and
    # call 8 raises while input 1 holds x - eps.
    inputs = tensors(np.array([0.1, -0.37, 1.9]), np.array([1e-9, 0.123456789, -1e-5]))
    before = snapshot(inputs)

    with pytest.raises(RuntimeError, match="boom"):
        numerical_grad(failing_after(7), inputs)

    assert_data_unchanged(inputs, before, "after f raised on the second input")


def test_grad_check_restores_a_later_input_when_f_raises_while_it_is_nudged():
    inputs = tensors(np.array([0.1, -0.37, 1.9]), np.array([1e-9, 0.123456789, -1e-5]))
    before = snapshot(inputs)

    with pytest.raises(RuntimeError, match="boom"):
        grad_check(failing_after(8), inputs)  # call 1 is grad_check's own forward

    assert_data_unchanged(inputs, before, "after f raised on the second input")
    assert [t.requires_grad for t in inputs] == [False, False]


def test_a_difference_exactly_equal_to_atol_passes_and_one_ulp_more_fails():
    # C = 0 makes the numerical gradient exactly 0, so the analytic error is
    # exactly the offset and np.allclose's "<=" can be tested on the boundary.
    f, inputs = linear_case(np.zeros((2, 3)), 1e-5)
    assert_verdict(grad_check(f, inputs, atol=1e-5, rtol=0.0), True, "|diff| == atol is allowed")

    f2, inputs2 = linear_case(np.zeros((2, 3)), np.nextafter(1e-5, 1.0))
    assert_verdict(grad_check(f2, inputs2, atol=1e-5, rtol=0.0), False, "|diff| just above atol")


def test_zero_size_input_gives_an_empty_numerical_grad_and_a_passing_check():
    x = Tensor(np.zeros((0, 3)))

    def f(t):
        return (t * 0.0).sum()

    (grad,) = numerical_grad(f, [x])
    assert grad.shape == (0, 3)
    assert grad.dtype == np.float64
    assert_verdict(grad_check(f, [x]), True, "an empty input has nothing to mismatch")


def test_nan_in_the_numerical_gradient_is_a_mismatch():
    # log of a negative element is nan in the forward pass (so nan numerically)
    # while this op's backward still returns finite numbers.
    def f(x):
        return custom_unary(x, lambda d: np.log(d), lambda d, g: g / d).sum()

    inputs = tensors(np.array([-1.0, 2.0]))
    with np.errstate(invalid="ignore"):
        result = grad_check(f, inputs)
    assert_verdict(result, False, "nan numerical gradient must not pass")


def test_input_that_backward_never_reaches_keeps_a_none_grad():
    x, y = tensors(symmetric(S23, 204), symmetric((4,), 205))
    grad_check(lambda x, y: (x * x).sum(), [x, y])
    assert y.grad is None
    assert x.grad is not None


def test_grad_holds_this_calls_gradient_and_is_not_accumulated_across_calls():
    X = symmetric(S23, 206)
    (x,) = tensors(X)
    grad_check(lambda x: (x * x).sum(), [x])
    grad_check(lambda x: (x * x).sum(), [x])
    np.testing.assert_allclose(x.grad, 2.0 * X)


def test_grad_check_puts_the_original_grads_back_when_f_raises():
    # Contract item 7 covers a normal return. When an exception propagates, the
    # caller's own .grad values must not be lost or replaced by a partial result.
    inputs = tensors(symmetric(S3, 210), symmetric((2,), 211))
    originals = [np.full(t.shape, 7.0) for t in inputs]
    for t, g in zip(inputs, originals):
        t.grad = g

    with pytest.raises(RuntimeError, match="boom"):
        grad_check(failing_after(2), inputs)

    for t, g in zip(inputs, originals):
        assert t.grad is g


def test_grad_check_puts_the_original_grads_back_when_backward_raises():
    def bad_backward(data, g):
        raise RuntimeError("backward boom")

    inputs = tensors(symmetric(S23, 212))
    original = np.full(S23, 7.0)
    inputs[0].grad = original

    with pytest.raises(RuntimeError, match="backward boom"):
        grad_check(lambda x: custom_unary(x, lambda d: d * 2.0, bad_backward).sum(), inputs)

    assert inputs[0].grad is original


@pytest.mark.parametrize(
    "check", [numerical_grad, grad_check], ids=["numerical_grad", "grad_check"]
)
@pytest.mark.parametrize("dtype", [np.int64, np.float32], ids=["int64", "float32"])
def test_non_float64_data_raises_type_error_instead_of_a_silent_wrong_gradient(check, dtype):
    # The constructor always casts to float64, but .data can be reassigned. An
    # integer array turns every +-eps nudge into a no-op (a zero gradient with
    # no warning), and float32 cannot resolve a 1e-6 step.
    x = Tensor(np.array([1.0, 2.0, 3.0]))
    x.data = np.array([1, 2, 3], dtype=dtype)

    with pytest.raises(TypeError):
        check(lambda t: (t * t).sum(), [x])

    assert x.data.dtype == dtype  # nothing was converted behind the caller's back

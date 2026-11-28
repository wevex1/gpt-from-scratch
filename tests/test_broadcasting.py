"""Layer 1 tests, step 2: broadcasting-aware gradients.

Contract
--------
1. A module-level function in autograd/tensor.py:

       unbroadcast(grad, shape) -> np.ndarray

   `grad` is the gradient that arrived at a broadcast result. `shape` is the
   shape of the operand that was broadcast. It returns a NEW array whose shape
   equals `shape`, obtained by summing `grad` over the axes that broadcasting
   created or stretched:
     - leading axes that `shape` does not have are summed away
     - axes where `shape` has size 1 (but `grad` does not) are summed with the
       axis kept, so the result keeps size 1 there
   If the shapes already match, the values are unchanged, but it is still a
   NEW array (it does not share memory with the input). The input is never
   mutated, on any path. A scalar result is a NumPy value (an ndarray or a
   NumPy scalar), never a Python float.

2. For the binary ops +, -, *, / the gradient accumulated into each operand
   has exactly the shape of that operand's data, even when the operands have
   different shapes. The local derivative is computed as before, then
   unbroadcast to the operand's shape before accumulating.

3. A broadcast operand that is used more than once accumulates the gradient
   from every use.

Most op tests set the result's gradient by hand and call its stored rule
(`out._backward()`). The end-to-end tests at the bottom go through sum/mean and
backward(), and compare against a numerical gradient.

Note on shape asserts: accumulate_grad starts from zeros_like(data) and uses
`+=`, so a leaf's grad cannot end up with the wrong shape, a wrong-shaped
contribution makes `+=` raise instead. The direct unbroadcast tests are what
pin the shape down, and the value asserts catch silently-wrong results.
"""
import numpy as np
import pytest

import autograd.tensor as tensor_module
from autograd.tensor import Tensor


def unbroadcast(grad, shape):
    return tensor_module.unbroadcast(grad, shape)


def run_rule(out):
    out.grad = np.ones(out.shape)
    out._backward()


def reference_unbroadcast(g, shape):
    """Independent reference: sum the stretched axes, then fit the shape."""
    padded = (1,) * (g.ndim - len(shape)) + tuple(shape)
    axes = tuple(
        i for i, (p, s) in enumerate(zip(padded, g.shape)) if p == 1 and s != 1
    )
    return g.sum(axis=axes, keepdims=True).reshape(shape)


def numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of the scalar function f at the array x."""
    grad = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[idx] += eps
        down[idx] -= eps
        grad[idx] = (f(up) - f(down)) / (2 * eps)
    return grad


# ------------------------------------------------------------------ unbroadcast

def test_unbroadcast_same_shape_is_unchanged():
    g = np.arange(12.0).reshape(3, 4)
    np.testing.assert_array_equal(unbroadcast(g, (3, 4)), g)


def test_unbroadcast_sums_leading_axis():
    g = np.arange(12.0).reshape(3, 4)
    out = unbroadcast(g, (4,))
    assert out.shape == (4,)
    np.testing.assert_allclose(out, g.sum(axis=0))


def test_unbroadcast_sums_size_one_axis_and_keeps_it():
    g = np.arange(12.0).reshape(3, 4)
    out = unbroadcast(g, (3, 1))
    assert out.shape == (3, 1)
    np.testing.assert_allclose(out, g.sum(axis=1, keepdims=True))


def test_unbroadcast_row_vector_with_leading_one():
    g = np.arange(12.0).reshape(3, 4)
    out = unbroadcast(g, (1, 4))
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out, g.sum(axis=0, keepdims=True))


def test_unbroadcast_to_scalar_sums_everything():
    g = np.arange(12.0).reshape(3, 4)
    out = unbroadcast(g, ())
    assert out.shape == ()
    assert out == pytest.approx(g.sum())


def test_unbroadcast_three_dims_to_vector():
    g = np.arange(24.0).reshape(2, 3, 4)
    out = unbroadcast(g, (4,))
    assert out.shape == (4,)
    np.testing.assert_allclose(out, g.sum(axis=(0, 1)))


def test_unbroadcast_leading_axis_and_size_one_axis_together():
    g = np.arange(24.0).reshape(2, 3, 4)
    out = unbroadcast(g, (3, 1))
    assert out.shape == (3, 1)
    np.testing.assert_allclose(out, g.sum(axis=(0, 2)).reshape(3, 1))


@pytest.mark.parametrize("target", [(3, 4), (4,), (3, 1), (1, 4), ()])
def test_unbroadcast_does_not_mutate_input(target):
    g = np.arange(12.0).reshape(3, 4)
    before = g.copy()
    _ = unbroadcast(g, target)
    np.testing.assert_array_equal(g, before)


def test_unbroadcast_same_shape_returns_a_new_array():
    g = np.arange(12.0).reshape(3, 4)
    out = unbroadcast(g, (3, 4))
    assert not np.shares_memory(out, g)
    out[0, 0] = -99.0
    assert g[0, 0] == 0.0


@pytest.mark.parametrize(
    "grad_shape, target",
    [
        ((5, 1, 3, 4), (1, 3, 1)),
        ((2, 3, 4, 5, 6), (3, 1, 5, 1)),
        ((2, 3, 4, 5), (1, 1, 1, 5)),
        ((2, 3, 4), (2, 1, 4)),
        ((2, 3, 4), (1, 3, 1)),
        ((6, 1), (1,)),
        ((), ()),
    ],
)
def test_unbroadcast_matches_an_independent_reference(grad_shape, target):
    rng = np.random.default_rng(0)
    g = rng.standard_normal(grad_shape)
    out = unbroadcast(g, target)
    assert np.shape(out) == target
    np.testing.assert_allclose(out, reference_unbroadcast(g, target))


def test_unbroadcast_zero_dim_gradient_to_scalar_keeps_the_value():
    out = unbroadcast(np.array(5.0), ())
    assert np.shape(out) == ()
    assert type(out).__module__ == "numpy"  # a NumPy value, not a Python float
    assert out == pytest.approx(5.0)


def test_unbroadcast_scalar_result_is_a_numpy_value():
    out = unbroadcast(np.ones((2, 3)), ())
    assert type(out).__module__ == "numpy"
    assert out == pytest.approx(6.0)


def test_unbroadcast_keeps_float64():
    out = unbroadcast(np.ones((3, 4)), (4,))
    assert out.dtype == np.float64


# ------------------------------------------------------------- ops with broadcast

def test_add_matrix_plus_row():
    a = Tensor(np.zeros((3, 4)), requires_grad=True)
    b = Tensor(np.zeros(4), requires_grad=True)
    out = a + b
    run_rule(out)
    np.testing.assert_allclose(a.grad, np.ones((3, 4)))
    np.testing.assert_allclose(b.grad, np.full(4, 3.0))


def test_add_column_plus_row_reduces_both_sides():
    a = Tensor(np.zeros((3, 1)), requires_grad=True)
    b = Tensor(np.zeros((1, 4)), requires_grad=True)
    out = a + b
    assert out.shape == (3, 4)
    run_rule(out)
    np.testing.assert_allclose(a.grad, np.full((3, 1), 4.0))
    np.testing.assert_allclose(b.grad, np.full((1, 4), 3.0))


def test_mul_matrix_times_row():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = np.array([10.0, 20.0, 30.0])
    a, b = Tensor(A, requires_grad=True), Tensor(B, requires_grad=True)
    run_rule(a * b)
    np.testing.assert_allclose(a.grad, np.broadcast_to(B, A.shape))
    np.testing.assert_allclose(b.grad, A.sum(axis=0))


def test_mul_vector_times_scalar_tensor():
    A = np.array([1.0, 2.0, 3.0])
    a, b = Tensor(A, requires_grad=True), Tensor(2.0, requires_grad=True)
    run_rule(a * b)
    np.testing.assert_allclose(a.grad, np.full(3, 2.0))
    assert b.grad.shape == ()
    assert b.grad == pytest.approx(A.sum())


def test_sub_matrix_minus_row_gives_negative_summed_grad():
    a = Tensor(np.zeros((3, 4)), requires_grad=True)
    b = Tensor(np.zeros(4), requires_grad=True)
    run_rule(a - b)
    np.testing.assert_allclose(a.grad, np.ones((3, 4)))
    np.testing.assert_allclose(b.grad, np.full(4, -3.0))


def test_div_matrix_by_scalar_tensor():
    A = np.array([[2.0, 4.0], [6.0, 8.0]])
    a, b = Tensor(A, requires_grad=True), Tensor(2.0, requires_grad=True)
    run_rule(a / b)
    np.testing.assert_allclose(a.grad, np.full((2, 2), 0.5))
    assert b.grad.shape == ()
    assert b.grad == pytest.approx((-A / 2.0 ** 2).sum())


def test_div_matrix_by_row():
    A = np.array([[2.0, 4.0], [6.0, 8.0]])
    B = np.array([1.0, 2.0])
    a, b = Tensor(A, requires_grad=True), Tensor(B, requires_grad=True)
    run_rule(a / b)
    np.testing.assert_allclose(a.grad, np.broadcast_to(1.0 / B, A.shape))
    np.testing.assert_allclose(b.grad, (-A / B ** 2).sum(axis=0))


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a / b,
    ],
    ids=["add", "sub", "mul", "div"],
)
@pytest.mark.parametrize(
    "shape_a, shape_b",
    [((3, 4), (4,)), ((4,), (3, 4)), ((3, 1), (1, 4)), ((2, 3, 4), (3, 1)), ((3, 4), ())],
)
def test_grad_shape_matches_data_shape_for_every_operand(op, shape_a, shape_b):
    a = Tensor(np.full(shape_a, 2.0), requires_grad=True)
    b = Tensor(np.full(shape_b, 3.0), requires_grad=True)
    run_rule(op(a, b))
    assert a.grad.shape == a.data.shape
    assert b.grad.shape == b.data.shape


def test_non_broadcast_case_still_works():
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    run_rule(a * b)
    np.testing.assert_allclose(a.grad, [3.0, 4.0])
    np.testing.assert_allclose(b.grad, [1.0, 2.0])


def test_constant_operand_gets_no_grad_even_when_broadcast():
    a = Tensor(np.zeros((3, 4)), requires_grad=True)
    b = Tensor(np.zeros(4))
    run_rule(a + b)
    assert b.grad is None
    assert a.grad.shape == (3, 4)


# ----------------------------------------------------- reflected ops, broadcasting
# The reflected methods are called directly so these do not depend on how a
# NumPy array on the left is dispatched (that is covered in test_tensor.py).

def test_rsub_with_a_broadcast_operand():
    O = np.full((2, 3, 4), 2.0)
    a = Tensor(np.zeros(4), requires_grad=True)
    out = a.__rsub__(O)
    assert out.shape == (2, 3, 4)
    run_rule(out)
    assert a.grad.shape == (4,)
    np.testing.assert_allclose(a.grad, np.full(4, -6.0))


def test_rtruediv_with_a_broadcast_operand():
    O = np.full((2, 3, 4), 2.0)
    A = np.array([1.0, 2.0, 4.0, 8.0])
    a = Tensor(A, requires_grad=True)
    out = a.__rtruediv__(O)
    assert out.shape == (2, 3, 4)
    run_rule(out)
    assert a.grad.shape == (4,)
    np.testing.assert_allclose(a.grad, (-O / A ** 2).sum(axis=(0, 1)))


def test_rsub_constant_left_operand_gets_no_grad():
    O = np.full((2, 3), 2.0)
    a = Tensor(np.zeros(3), requires_grad=True)
    run_rule(a.__rsub__(O))
    assert a.grad.shape == (3,)


# ------------------------------------------------------ fan-out and end to end

def test_fanout_broadcast_operand_accumulates():
    A = np.arange(1.0, 7.0).reshape(2, 3)
    a = Tensor(A, requires_grad=True)
    b = Tensor(np.array([10.0, 20.0, 30.0]), requires_grad=True)
    (a * b + b).sum().backward()
    assert b.grad.shape == (3,)
    # d/db = sum over rows of a  (from a*b)  +  2  (b added to two rows)
    np.testing.assert_allclose(b.grad, A.sum(axis=0) + 2.0)
    np.testing.assert_allclose(a.grad, np.broadcast_to(b.data, A.shape))


def test_broadcast_operand_used_in_two_different_ops():
    A = np.arange(1.0, 7.0).reshape(2, 3)
    a = Tensor(A, requires_grad=True)
    s = Tensor(np.array(3.0), requires_grad=True)  # 0-d operand, used twice
    ((a * s) + (a / s)).sum().backward()
    assert s.grad.shape == ()
    assert s.grad == pytest.approx((A - A / 9.0).sum())


def test_end_to_end_column_and_row_with_mean_matches_numeric_gradient():
    A = np.array([[1.0], [2.0], [3.0]])
    B = np.array([[0.5, 1.5, -1.0, 2.0]])

    def loss(a, b):
        return float(((a + b) * (a - b)).mean())

    a, b = Tensor(A, requires_grad=True), Tensor(B, requires_grad=True)
    ((a + b) * (a - b)).mean().backward()

    assert a.grad.shape == A.shape
    assert b.grad.shape == B.shape
    np.testing.assert_allclose(a.grad, numeric_grad(lambda x: loss(x, B), A), atol=1e-5)
    np.testing.assert_allclose(b.grad, numeric_grad(lambda x: loss(A, x), B), atol=1e-5)


def test_end_to_end_three_dims_with_a_vector_and_a_scalar():
    X = np.arange(1.0, 25.0).reshape(2, 3, 4) / 10.0
    V = np.array([1.0, 2.0, 3.0, 4.0])
    S = np.array(2.0)

    def loss(x, v, s):
        return float(((x * v) / (s + 1.0) - v).sum())

    x = Tensor(X, requires_grad=True)
    v = Tensor(V, requires_grad=True)
    s = Tensor(S, requires_grad=True)
    ((x * v) / (s + 1.0) - v).sum().backward()

    np.testing.assert_allclose(x.grad, numeric_grad(lambda t: loss(t, V, S), X), atol=1e-5)
    np.testing.assert_allclose(v.grad, numeric_grad(lambda t: loss(X, t, S), V), atol=1e-5)
    assert s.grad.shape == ()
    np.testing.assert_allclose(s.grad, numeric_grad(lambda t: loss(X, V, t), S), atol=1e-5)

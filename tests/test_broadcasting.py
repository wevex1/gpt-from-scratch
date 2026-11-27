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
   If the shapes already match, the values are unchanged. The input is never
   mutated.

2. For the binary ops +, -, *, / the gradient accumulated into each operand
   has exactly the shape of that operand's data, even when the operands have
   different shapes. The local derivative is computed as before, then
   unbroadcast to the operand's shape before accumulating.

These tests set the result's gradient by hand and call its stored rule
(`out._backward()`), because sum/mean are a later roadmap item and backward() needs
a scalar.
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


def test_unbroadcast_does_not_mutate_input():
    g = np.arange(12.0).reshape(3, 4)
    before = g.copy()
    _ = unbroadcast(g, (4,))
    np.testing.assert_array_equal(g, before)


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

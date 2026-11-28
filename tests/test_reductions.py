"""Layer 1 tests, step 3a: sum and mean.

Contract
--------
Two new methods on Tensor in autograd/tensor.py:

    Tensor.sum(axis=None, keepdims=False)  -> Tensor
    Tensor.mean(axis=None, keepdims=False) -> Tensor

Forward
  - `axis` is None (reduce everything), an int (negative allowed), or a tuple
    of ints. Same meaning as np.sum / np.mean.
  - `keepdims=True` keeps each reduced axis with size 1.
  - out.data equals np.sum / np.mean of self.data, and out.shape matches.
  - self.data is never modified.
  - out.requires_grad is True if self.requires_grad, else False.
  - out is wired into the graph like every other op: self is in out._prev,
    and out._backward is set.

Backward
  - sum: every input element contributed once to the output, so the gradient
    arriving at the output is copied (broadcast) back to every element that
    was reduced. x.grad must have exactly x.shape, for every axis/keepdims
    combination.
  - mean: same, divided by the number of elements that were averaged together
    (the product of the sizes of the reduced axes).
  - Hint for the implementation: this is the mirror image of unbroadcast. When
    keepdims=False the reduced axes are gone from out.grad and must be put
    back (size 1) before the gradient can broadcast to x.shape.

These tests drive the backward pass through backward() on a scalar, so a
non-scalar result is first reduced with .sum() (or weighted by a constant
tensor and then summed).
"""
import numpy as np
import pytest

from autograd.tensor import Tensor

X = np.arange(1.0, 13.0).reshape(3, 4)


def make(data=X, requires_grad=True):
    return Tensor(data.copy(), requires_grad=requires_grad)


# ------------------------------------------------------------------ sum: forward

@pytest.mark.parametrize("axis", [None, 0, 1, -1, -2, (0, 1)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_forward_matches_numpy(axis, keepdims):
    out = make().sum(axis=axis, keepdims=keepdims)
    expected = X.sum(axis=axis, keepdims=keepdims)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out.data, expected)


def test_sum_does_not_modify_input():
    x = make()
    x.sum(axis=0)
    np.testing.assert_array_equal(x.data, X)


def test_sum_requires_grad_follows_input():
    assert make(requires_grad=True).sum().requires_grad is True
    assert make(requires_grad=False).sum().requires_grad is False


def test_sum_is_wired_into_graph():
    x = make()
    out = x.sum(axis=0)
    assert x in out._prev
    assert out._backward is not None


# ------------------------------------------------------------------ sum: backward

def test_sum_all_gives_ones():
    x = make()
    x.sum().backward()
    np.testing.assert_allclose(x.grad, np.ones_like(X))


@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_grad_has_input_shape(axis, keepdims):
    x = make()
    x.sum(axis=axis, keepdims=keepdims).sum().backward()
    assert x.grad.shape == X.shape
    np.testing.assert_allclose(x.grad, np.ones_like(X))


def test_sum_axis0_then_weighted_gives_weights_down_rows():
    # out = x.sum(axis=0) has shape (4,). Weighted by w and summed:
    # d/dx[i, j] = w[j], the same for every row i.
    w = np.array([1.0, 2.0, 3.0, 4.0])
    x = make()
    (x.sum(axis=0) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w, X.shape))


def test_sum_axis1_then_weighted_gives_weights_across_columns():
    # out = x.sum(axis=1) has shape (3,). d/dx[i, j] = w[i], the same for every column j.
    w = np.array([1.0, 2.0, 3.0])
    x = make()
    (x.sum(axis=1) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[:, None], X.shape))


def test_sum_keepdims_then_weighted():
    w = np.array([[1.0], [2.0], [3.0]])
    x = make()
    (x.sum(axis=1, keepdims=True) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w, X.shape))


def test_sum_over_axis_tuple_then_weighted():
    data = np.arange(24.0).reshape(2, 3, 4)
    w = np.array([1.0, 2.0, 3.0, 4.0])
    x = make(data)
    # sum over axes 0 and 1 leaves shape (4,)
    (x.sum(axis=(0, 1)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w, data.shape))


def test_sum_after_other_ops():
    # loss = sum(x * x), so dloss/dx = 2x
    x = make()
    (x * x).sum().backward()
    np.testing.assert_allclose(x.grad, 2 * X)


def test_using_the_same_sum_twice_accumulates():
    x = make()
    s = x.sum()
    (s + s).backward()
    np.testing.assert_allclose(x.grad, 2 * np.ones_like(X))


# ------------------------------------------------------------------ mean: forward

@pytest.mark.parametrize("axis", [None, 0, 1, -1, -2, (0, 1)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_mean_forward_matches_numpy(axis, keepdims):
    out = make().mean(axis=axis, keepdims=keepdims)
    expected = X.mean(axis=axis, keepdims=keepdims)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out.data, expected)


def test_mean_does_not_modify_input():
    x = make()
    x.mean(axis=1)
    np.testing.assert_array_equal(x.data, X)


def test_mean_requires_grad_follows_input():
    assert make(requires_grad=True).mean().requires_grad is True
    assert make(requires_grad=False).mean().requires_grad is False


# ------------------------------------------------------------------ mean: backward

def test_mean_all_gives_one_over_n():
    x = make()
    x.mean().backward()
    np.testing.assert_allclose(x.grad, np.full(X.shape, 1.0 / 12.0))


@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_mean_grad_has_input_shape_and_scale(axis, keepdims):
    x = make()
    x.mean(axis=axis, keepdims=keepdims).sum().backward()
    count = X.size if axis is None else np.prod([X.shape[a] for a in np.atleast_1d(axis)])
    assert x.grad.shape == X.shape
    # out.sum() puts a gradient of 1 on every output element, and each output
    # element averaged `count` inputs, so each input gets 1 / count.
    np.testing.assert_allclose(x.grad, np.full(X.shape, 1.0 / count))


def test_mean_axis0_then_weighted_divides_by_row_count():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    x = make()
    (x.mean(axis=0) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w, X.shape) / 3.0)


def test_mean_axis1_then_weighted_divides_by_column_count():
    w = np.array([1.0, 2.0, 3.0])
    x = make()
    (x.mean(axis=1) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[:, None], X.shape) / 4.0)


def test_mean_of_squares():
    # loss = mean(x * x), so dloss/dx = 2x / N
    x = make()
    (x * x).mean().backward()
    np.testing.assert_allclose(x.grad, 2 * X / 12.0)


# ===================================================== audit additions: reductions

@pytest.mark.parametrize("reduce", [lambda t: t.sum(axis=0), lambda t: t.mean(axis=0)],
                         ids=["sum", "mean"])
def test_reduction_node_grad_keeps_its_own_shape(reduce):
    # The node that sum/mean returns must not have its .grad rewritten into the
    # expanded (keepdims-style) shape while the gradient is pushed back.
    x = make()
    r = reduce(x)
    (r * Tensor(np.ones(4))).sum().backward()
    assert r.grad.shape == r.shape == (4,)


def test_sum_keepdims_axis0_then_weighted():
    w = np.array([[1.0, 2.0, 3.0, 4.0]])
    x = make()
    (x.sum(axis=0, keepdims=True) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w, X.shape))


def test_sum_negative_axis_then_weighted():
    w = np.array([1.0, 2.0, 3.0])
    x = make()
    (x.sum(axis=-1) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[:, None], X.shape))


def test_sum_3d_middle_axis_then_weighted():
    data = np.arange(24.0).reshape(2, 3, 4)
    w = np.arange(1.0, 9.0).reshape(2, 4)
    x = make(data)
    (x.sum(axis=1) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[:, None, :], data.shape))


def test_sum_3d_outer_axes_then_weighted():
    data = np.arange(24.0).reshape(2, 3, 4)
    w = np.array([1.0, 2.0, 3.0])
    x = make(data)
    (x.sum(axis=(0, 2)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[None, :, None], data.shape))


def test_sum_of_a_zero_dim_tensor():
    x = Tensor(5.0, requires_grad=True)
    out = x.sum()
    assert out.shape == ()
    assert out.data == pytest.approx(5.0)
    out.backward()
    assert x.grad.shape == ()
    assert x.grad == pytest.approx(1.0)


def test_mean_of_a_zero_dim_tensor():
    x = Tensor(5.0, requires_grad=True)
    out = x.mean()
    assert out.data == pytest.approx(5.0)
    out.backward()
    assert x.grad.shape == ()
    assert x.grad == pytest.approx(1.0)


def test_sum_untracked_input_builds_no_gradient():
    x = make(requires_grad=False)
    out = x.sum(axis=0)
    assert out.requires_grad is False
    assert x.grad is None


@pytest.mark.parametrize("axis, count", [(0, 2), (1, 3), (2, 4), (-1, 4), ((0, 2), 8),
                                         ((1, 2), 12), (None, 24)])
def test_mean_3d_gradient_is_one_over_count(axis, count):
    data = np.arange(24.0).reshape(2, 3, 4)
    x = make(data)
    x.mean(axis=axis).sum().backward()
    assert x.grad.shape == data.shape
    np.testing.assert_allclose(x.grad, np.full(data.shape, 1.0 / count))


def test_mean_3d_weighted_over_two_axes():
    data = np.arange(24.0).reshape(2, 3, 4)
    w = np.array([1.0, 2.0, 3.0])
    x = make(data)
    (x.mean(axis=(0, 2)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, np.broadcast_to(w[None, :, None], data.shape) / 8.0)

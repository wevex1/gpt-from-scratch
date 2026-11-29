"""Layer 1 tests, step 3b: reshape and transpose.

Contract
--------
Two new methods on Tensor in autograd/tensor.py:

    Tensor.reshape(shape)         -> Tensor
    Tensor.transpose(axes=None)   -> Tensor

reshape
  - `shape` is a tuple of ints (a single int is also accepted). At most one
    entry may be -1, meaning "work it out", same as np.reshape.
  - out.data equals np.reshape(self.data, shape). The element ORDER is
    unchanged (row-major), only the grouping into axes changes.
  - If the sizes do not match, a ValueError is raised.
  - Backward: reshaping moves no values, so the gradient is just the incoming
    gradient reshaped back to the input's shape.

transpose
  - `axes` is None (reverse the order of all axes) or a tuple that is a
    permutation of the axes, as in np.transpose. Negative entries are allowed.
  - out.data equals np.transpose(self.data, axes).
  - A repeated axis, or a tuple of the wrong length, raises a ValueError.
  - Backward: the gradient must go through the INVERSE permutation. The inverse
    of a permutation p is the array q with q[p[i]] = i, which is np.argsort(p)
    for a non-negative p. For a 2-D transpose the inverse is the transpose
    itself, so that case does not distinguish the two; the 3-D tests with
    axes (2, 0, 1) and (1, 2, 0) do, because those two are NOT their own
    inverse.

For both
  - self.data is never modified, and out has its own data.
  - out.requires_grad follows self.requires_grad.
  - self is in out._prev and out._backward is set.
  - Gradients accumulate when the same tensor is used more than once.

Backward tests weight the output by a constant tensor W before summing, so
each output element has a different gradient. With plain .sum() every
gradient is 1 and a wrong reshape or a wrong permutation would go unnoticed.
"""

import numpy as np
import pytest

from autograd.tensor import Tensor

X2 = np.arange(1.0, 13.0).reshape(3, 4)
X3 = np.arange(1.0, 25.0).reshape(2, 3, 4)


def make(data=X2, requires_grad=True):
    return Tensor(data.copy(), requires_grad=requires_grad)


def weights(shape):
    """A non-symmetric constant array of the given shape: 1, 2, 3, ..."""
    return np.arange(1.0, np.prod(shape) + 1.0).reshape(shape)


# ================================================================== reshape: forward


@pytest.mark.parametrize(
    "shape",
    [(4, 3), (12,), (2, 6), (6, 2), (1, 12), (2, 3, 2), (-1, 2), (3, -1), (-1,)],
)
def test_reshape_forward_matches_numpy(shape):
    out = make().reshape(shape)
    expected = X2.reshape(shape)
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out.data, expected)


def test_reshape_3d_to_2d():
    out = make(X3).reshape((6, 4))
    np.testing.assert_array_equal(out.data, X3.reshape(6, 4))


def test_reshape_keeps_row_major_order():
    out = make().reshape((4, 3))
    np.testing.assert_array_equal(out.data.ravel(), X2.ravel())


def test_reshape_accepts_a_plain_int():
    out = make().reshape(12)
    assert out.shape == (12,)


def test_reshape_with_wrong_size_raises():
    with pytest.raises(ValueError):
        make().reshape((5, 3))


def test_reshape_does_not_modify_input():
    x = make()
    x.reshape((4, 3))
    np.testing.assert_array_equal(x.data, X2)
    assert x.shape == (3, 4)


def test_reshape_output_does_not_share_memory_with_input():
    # Tensor.__init__ copies via np.array, so this only fails if out.data is
    # replaced by a view of self.data after construction.
    x = make()
    out = x.reshape((4, 3))
    out.data[0, 0] = -99.0
    assert x.data[0, 0] == 1.0


def test_reshape_requires_grad_follows_input():
    assert make(requires_grad=True).reshape((4, 3)).requires_grad is True
    assert make(requires_grad=False).reshape((4, 3)).requires_grad is False


def test_reshape_is_wired_into_graph():
    x = make()
    out = x.reshape((4, 3))
    assert x in out._prev
    assert out._backward is not None


# ================================================================= reshape: backward


def test_reshape_grad_has_input_shape():
    x = make()
    x.reshape((4, 3)).sum().backward()
    assert x.grad.shape == X2.shape
    np.testing.assert_allclose(x.grad, np.ones_like(X2))


@pytest.mark.parametrize("shape", [(4, 3), (12,), (2, 6), (2, 3, 2), (-1, 2)])
def test_reshape_backward_puts_weights_back_in_input_layout(shape):
    # out = x.reshape(shape), L = sum(out * W). Every x element sits at exactly
    # one place in out, so x.grad[i, j] is the weight at that place.
    out_shape = X2.reshape(shape).shape
    w = weights(out_shape)
    x = make()
    (x.reshape(shape) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.reshape(X2.shape))


def test_reshape_backward_3d():
    w = weights((6, 4))
    x = make(X3)
    (x.reshape((6, 4)) * Tensor(w)).sum().backward()
    assert x.grad.shape == X3.shape
    np.testing.assert_allclose(x.grad, w.reshape(X3.shape))


def test_reshape_twice_is_the_same_as_once():
    w = weights((2, 6))
    x = make()
    (x.reshape((12,)).reshape((2, 6)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.reshape(X2.shape))


def test_reshape_used_twice_accumulates():
    x = make()
    a = x.reshape((4, 3))
    b = x.reshape((12,))
    (a.sum() + b.sum()).backward()
    np.testing.assert_allclose(x.grad, 2 * np.ones_like(X2))


def test_reshape_inside_a_computation():
    # L = sum(reshape(x * x)), so dL/dx = 2x
    x = make()
    (x * x).reshape((4, 3)).sum().backward()
    np.testing.assert_allclose(x.grad, 2 * X2)


# ================================================================ transpose: forward


def test_transpose_2d_default_matches_numpy():
    out = make().transpose()
    assert out.shape == (4, 3)
    np.testing.assert_array_equal(out.data, X2.T)


def test_transpose_3d_default_reverses_all_axes():
    out = make(X3).transpose()
    assert out.shape == (4, 3, 2)
    np.testing.assert_array_equal(out.data, np.transpose(X3))


@pytest.mark.parametrize("axes", [(1, 0), (0, 1), (-1, 0), (-1, -2)])
def test_transpose_2d_explicit_axes(axes):
    out = make().transpose(axes)
    expected = np.transpose(X2, axes)
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out.data, expected)


@pytest.mark.parametrize(
    "axes", [(0, 1, 2), (1, 0, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1), (-1, 0, 1)]
)
def test_transpose_3d_explicit_axes(axes):
    out = make(X3).transpose(axes)
    expected = np.transpose(X3, axes)
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out.data, expected)


def test_transpose_with_repeated_axis_raises():
    with pytest.raises(ValueError):
        make().transpose((0, 0))


def test_transpose_with_wrong_number_of_axes_raises():
    with pytest.raises(ValueError):
        make().transpose((0, 1, 2))


def test_transpose_does_not_modify_input():
    x = make()
    x.transpose()
    np.testing.assert_array_equal(x.data, X2)
    assert x.shape == (3, 4)


def test_transpose_output_does_not_share_memory_with_input():
    # Same as the reshape version: guards against out.data being reassigned to
    # a view (np.transpose returns a view, not a copy).
    x = make()
    out = x.transpose()
    out.data[0, 0] = -99.0
    assert x.data[0, 0] == 1.0


def test_transpose_requires_grad_follows_input():
    assert make(requires_grad=True).transpose().requires_grad is True
    assert make(requires_grad=False).transpose().requires_grad is False


def test_transpose_is_wired_into_graph():
    x = make()
    out = x.transpose()
    assert x in out._prev
    assert out._backward is not None


# =============================================================== transpose: backward


def test_transpose_grad_has_input_shape():
    x = make()
    x.transpose().sum().backward()
    assert x.grad.shape == X2.shape
    np.testing.assert_allclose(x.grad, np.ones_like(X2))


def test_transpose_2d_backward_transposes_the_weights():
    w = weights((4, 3))
    x = make()
    (x.transpose() * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.T)


@pytest.mark.parametrize("axes", [(1, 0, 2), (0, 2, 1), (2, 0, 1), (1, 2, 0), None, (-1, 0, 1)])
def test_transpose_3d_backward_uses_the_inverse_permutation(axes):
    # out = transpose(x, axes). x[i, j, k] lands somewhere in out, and
    # x.grad[i, j, k] is the weight at that spot. Equivalently, x.grad is the
    # weights transposed by the inverse permutation.
    out_shape = np.transpose(X3, axes).shape
    w = weights(out_shape)
    x = make(X3)
    (x.transpose(axes) * Tensor(w)).sum().backward()

    norm = tuple(range(X3.ndim))[::-1] if axes is None else tuple(a % 3 for a in axes)
    inverse = tuple(np.argsort(norm))
    assert x.grad.shape == X3.shape
    np.testing.assert_allclose(x.grad, np.transpose(w, inverse))


def test_transpose_negative_axes_backward_2d():
    w = weights((4, 3))
    x = make()
    (x.transpose((-1, 0)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.T)


def test_transpose_twice_is_the_identity():
    w = weights(X2.shape)
    x = make()
    (x.transpose().transpose() * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w)


def test_transpose_three_cycle_and_its_inverse_cancel():
    # (2, 0, 1) followed by (1, 2, 0) is the identity permutation.
    w = weights(X3.shape)
    x = make(X3)
    (x.transpose((2, 0, 1)).transpose((1, 2, 0)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w)


def test_transpose_used_twice_accumulates():
    x = make()
    (x.transpose().sum() + x.transpose().sum()).backward()
    np.testing.assert_allclose(x.grad, 2 * np.ones_like(X2))


def test_transpose_inside_a_computation():
    # L = sum(transpose(x * x)), so dL/dx = 2x
    x = make()
    (x * x).transpose().sum().backward()
    np.testing.assert_allclose(x.grad, 2 * X2)


# ================================================================= both together


def test_reshape_then_transpose_backward():
    # x (3, 4) -> reshape (2, 6) -> transpose (6, 2); weights are on the last shape.
    w = weights((6, 2))
    x = make()
    (x.reshape((2, 6)).transpose() * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.T.reshape(X2.shape))


def test_transpose_then_reshape_backward():
    # x (3, 4) -> transpose (4, 3) -> flatten (12,). Weights are on the flat vector.
    w = weights((12,))
    x = make()
    (x.transpose().reshape((12,)) * Tensor(w)).sum().backward()
    np.testing.assert_allclose(x.grad, w.reshape(4, 3).T)


# ======================================================== audit additions: reshape


@pytest.mark.parametrize(
    "in_shape, out_shape",
    [
        ((1, 12), (12,)),
        ((3, 4), (3, 1, 4)),
        ((12, 1), (3, 4)),
        ((3, 4), (1, 1, 12)),
        ((2, 1, 6), (12, 1)),
    ],
)
def test_reshape_backward_with_size_one_axes(in_shape, out_shape):
    # A reshape that forgets to reshape the gradient can slip through unbroadcast
    # silently when an axis has size 1, so the VALUES are checked here.
    data = np.arange(1.0, 13.0).reshape(in_shape)
    w = weights(out_shape)
    x = Tensor(data.copy(), requires_grad=True)
    (x.reshape(out_shape) * Tensor(w)).sum().backward()
    assert x.grad.shape == in_shape
    np.testing.assert_allclose(x.grad, w.reshape(in_shape))


def test_reshape_node_grad_keeps_its_own_shape():
    x = make()
    r = x.reshape((4, 3))
    (r * Tensor(weights((4, 3)))).sum().backward()
    assert r.grad.shape == r.shape


def test_reshape_of_a_zero_dim_tensor():
    x = Tensor(5.0, requires_grad=True)
    out = x.reshape((1, 1))
    assert out.shape == (1, 1)
    (out * Tensor([[3.0]])).sum().backward()
    assert x.grad.shape == ()
    assert x.grad == pytest.approx(3.0)


def test_reshape_untracked_operand_gets_no_grad():
    a = make()
    c = make(X2 * 2.0, requires_grad=False)
    (a.reshape((4, 3)) * c.reshape((4, 3))).sum().backward()
    assert c.grad is None
    np.testing.assert_allclose(a.grad, 2.0 * X2)


# ====================================================== audit additions: transpose


def test_transpose_node_grad_keeps_its_own_shape():
    x = make()
    t = x.transpose()
    (t * Tensor(weights((4, 3)))).sum().backward()
    assert t.grad.shape == t.shape


def test_transpose_untracked_operand_gets_no_grad():
    a = make()
    c = make(X2 * 2.0, requires_grad=False)
    (a.transpose() * c.transpose()).sum().backward()
    assert c.grad is None
    np.testing.assert_allclose(a.grad, 2.0 * X2)


def test_reshape_of_a_scalar_to_1x1_then_transpose():
    # Renamed: transpose() here sees a 2-D tensor, not a 0-d one. The real 0-d
    # case is test_transpose_of_a_real_zero_dim_tensor at the end of the file.
    x = Tensor(5.0, requires_grad=True)
    out = x.reshape((1, 1)).transpose()
    (out * Tensor([[3.0]])).sum().backward()
    assert x.grad.shape == ()
    assert x.grad == pytest.approx(3.0)


def test_transpose_of_a_vector_is_a_no_op():
    x = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    out = x.transpose()
    assert out.shape == (3,)
    (out * Tensor([1.0, 10.0, 100.0])).sum().backward()
    np.testing.assert_allclose(x.grad, [1.0, 10.0, 100.0])


def test_transpose_with_a_size_one_axis():
    data = np.arange(1.0, 7.0).reshape(1, 6)
    w = weights((6, 1))
    x = Tensor(data.copy(), requires_grad=True)
    (x.transpose() * Tensor(w)).sum().backward()
    assert x.grad.shape == (1, 6)
    np.testing.assert_allclose(x.grad, w.T)


# ------------------------------------------------ coverage gaps (Layer 1 review)


def test_transpose_of_a_real_zero_dim_tensor():
    x = Tensor(5.0, requires_grad=True)
    out = x.transpose()
    assert out.shape == ()
    assert out.data == pytest.approx(5.0)
    (out * 3).backward()
    assert x.grad.shape == ()
    assert x.grad == pytest.approx(3.0)


@pytest.mark.parametrize("axes", [(0,), (0, 1, 2), (0, 2), (-3, 0), (0, -2), (1, 1)])
def test_transpose_on_2d_rejects_bad_axes(axes):
    # too short, too long, out of range, out of range negative, and a repeat
    # that only appears after the negative axis is normalised (0 and -2).
    with pytest.raises(ValueError):
        make().transpose(axes)


@pytest.mark.parametrize("axes", [(0, 1), (0, 1, 3), (0, 0, 1), (2, -1, 0)])
def test_transpose_on_3d_rejects_bad_axes(axes):
    with pytest.raises(ValueError):
        make(X3).transpose(axes)


@pytest.mark.parametrize("shape", [(5, -1), (-1, -1), (13,), (3, 5), (0,), (2, 2, 2, 2)])
def test_reshape_rejects_sizes_that_do_not_fit_12_elements(shape):
    with pytest.raises(ValueError):
        make().reshape(shape)


def test_reshape_of_12_elements_to_a_zero_size_shape_raises():
    with pytest.raises(ValueError):
        make().reshape((3, 0))


def test_reshape_infers_minus_one_with_a_gradient_of_the_input_shape():
    x = make()
    (x.reshape((-1, 6)) * Tensor(weights((2, 6)))).sum().backward()
    assert x.grad.shape == X2.shape
    np.testing.assert_allclose(x.grad, weights((2, 6)).reshape(X2.shape))


def test_zero_size_tensor_reshape_transpose_and_gradient_shapes():
    x = Tensor(np.zeros((0, 3)), requires_grad=True)
    r = x.reshape((3, 0))
    t = x.transpose()
    assert r.shape == (3, 0)
    assert t.shape == (3, 0)
    (r.sum() + t.sum()).backward()
    assert x.grad.shape == (0, 3)


# --- chains: forward values (the old chain tests only checked gradients)


def test_transpose_then_reshape_forward_values():
    out = make().transpose().reshape((12,))
    np.testing.assert_array_equal(out.data, X2.T.ravel())


def test_reshape_then_transpose_forward_values():
    out = make().reshape((4, 3)).transpose()
    np.testing.assert_array_equal(out.data, X2.reshape(4, 3).T)


def test_3d_permutation_then_reshape_routes_every_weight_to_its_element():
    # out_t[k, i, j] = x[i, j, k], so x.grad[i, j, k] must equal the weight of
    # that output element. (2, 0, 1) is not its own inverse.
    W = weights((4, 6))
    x = make(X3)
    out = x.transpose((2, 0, 1)).reshape((4, 6))
    np.testing.assert_array_equal(out.data, np.transpose(X3, (2, 0, 1)).reshape(4, 6))
    (out * Tensor(W)).sum().backward()
    Wt = W.reshape(4, 2, 3)
    for i, j, k in np.ndindex(2, 3, 4):
        assert x.grad[i, j, k] == Wt[k, i, j]


def test_reshape_transpose_reshape_transpose_chain_gradient():
    x = make()
    out = x.reshape((4, 3)).transpose().reshape((2, 6)).transpose()
    W = weights(out.shape)
    (out * Tensor(W)).sum().backward()
    # Invert the same steps on W with plain numpy.
    expected = W.T.reshape(3, 4).T.reshape(3, 4)
    np.testing.assert_allclose(x.grad, expected)


# --- the same node consumed twice, and intermediate node gradients


def test_reshape_output_used_twice_accumulates_into_the_input():
    x = make()
    r = x.reshape((4, 3))
    (r * r).sum().backward()
    np.testing.assert_allclose(x.grad, 2.0 * X2)


def test_transpose_output_used_twice_accumulates_into_the_input():
    x = make()
    t = x.transpose()
    (t * t).sum().backward()
    np.testing.assert_allclose(x.grad, 2.0 * X2)


def test_intermediate_reshape_node_holds_its_weights_as_grad():
    x = make()
    r = x.reshape((4, 3))
    W = weights((4, 3))
    (r * Tensor(W)).sum().backward()
    np.testing.assert_allclose(r.grad, W)


def test_reshape_a_size_one_vector_to_zero_dim_with_direct_backward():
    x = Tensor([5.0], requires_grad=True)
    x.reshape(()).backward()
    assert x.grad.shape == (1,)
    assert x.grad == pytest.approx(1.0)


@pytest.mark.parametrize("axes", [(0,), (-1,)])
def test_transpose_of_a_vector_with_explicit_axes(axes):
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = x.transpose(axes)
    np.testing.assert_array_equal(out.data, [1.0, 2.0, 3.0])
    (out * Tensor([1.0, 10.0, 100.0])).sum().backward()
    np.testing.assert_allclose(x.grad, [1.0, 10.0, 100.0])

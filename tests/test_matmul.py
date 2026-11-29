"""Layer 1 tests, step 4: matrix multiplication.

Contract
--------
New methods on Tensor in autograd/tensor.py:

    Tensor.matmul(other)      -> Tensor
    Tensor.__matmul__(other)  -> Tensor     (a @ b)
    Tensor.__rmatmul__(other) -> Tensor     (np_array @ t, list @ t)

  - A non-Tensor operand is converted with convert_to_tensor. Because Tensor
    sets __array_ufunc__ = None, `np_array @ t` falls back to t.__rmatmul__,
    where t is the RIGHT operand.
  - out.data equals np.matmul(a.data, b.data) for every shape np.matmul
    accepts: 2D@2D, 1D@1D (a 0-d result), 2D@1D, 1D@2D, batched 3D@3D, and
    batched shapes whose batch dims broadcast, e.g. (2,1,3,4)@(5,4,2),
    3D@2D and 2D@3D.
    A 1D operand may also meet a batched one, e.g. (3,)@(2,3,4) or
    (2,3,4)@(4,), and zero-size dims are allowed, e.g. (0,3)@(3,2).
  - A ValueError is raised when the inner dimensions do not match, when the
    batch dims cannot broadcast, and when either operand is 0-d (a scalar).
  - out.requires_grad is True if either operand requires grad.
  - Both operands are in out._prev and out._backward is set.
  - Backward, for C = A @ B with incoming gradient dC:
        dA = dC @ B^T        dB = A^T @ dC
    where ^T swaps the LAST two axes. Each gradient must end up with exactly
    the shape of its operand:
      - a 1D operand is treated as a row (on the left) or a column (on the
        right) for the product, and the added axis is removed again;
      - a batch dim that was broadcast is summed back (accumulate_grad and
        unbroadcast already do this for you, if they get the full gradient).
  - Only operands with requires_grad=True receive a gradient.
  - Gradients accumulate when the same tensor is used more than once.
  - Operand data is never modified.

Backward tests weight the output by a constant array W before summing, so the
incoming gradient is not all ones. Expected values come from three sources:
literal numbers worked out by hand for small cases, an independent NumPy
reference, and a central-difference numerical gradient.
"""

import numpy as np
import pytest

from autograd.tensor import Tensor
from tests.helpers import numeric_grad, sum_to_shape


# ------------------------------------------------------------------ helpers


def make_data(shape, seed):
    """Fixed, non-symmetric data in roughly [-1, 1], independent of test order."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=shape)


def weights(shape):
    """Distinct constant weights; a 0-d shape gives 0.5 (not 1)."""
    size = int(np.prod(shape))
    return np.linspace(0.5, 2.0, size).reshape(shape)


def make_case(shape_a, shape_b):
    A = make_data(shape_a, seed=0)
    B = make_data(shape_b, seed=1)
    W = weights(np.matmul(A, B).shape)
    return A, B, W


def weighted_loss(A, B, W):
    """Pure NumPy version of ((A @ B) * W).sum()."""
    return float((np.matmul(A, B) * W).sum())


def reference_grads(A, B, G):
    """Independent reference for dA, dB given the incoming gradient G."""
    A2 = A[np.newaxis, :] if A.ndim == 1 else A
    B2 = B[:, np.newaxis] if B.ndim == 1 else B
    # Restore the axes np.matmul removed: the column axis first, then the row
    # axis, so a 0-d gradient (1D @ 1D) becomes (1, 1).
    G2 = G
    if B.ndim == 1:
        G2 = np.expand_dims(G2, -1)
    if A.ndim == 1:
        G2 = np.expand_dims(G2, -2)
    dA = np.matmul(G2, np.swapaxes(B2, -1, -2))
    dB = np.matmul(np.swapaxes(A2, -1, -2), G2)
    return sum_to_shape(dA, A2.shape).reshape(A.shape), sum_to_shape(dB, B2.shape).reshape(B.shape)


def run_weighted(A, B, W):
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    ((a @ b) * Tensor(W)).sum().backward()
    return a, b


SHAPE_CASES = [
    pytest.param((2, 3), (3, 4), id="2d@2d"),
    pytest.param((3,), (3,), id="1d@1d"),
    pytest.param((2, 3), (3,), id="2d@1d"),
    pytest.param((3,), (3, 4), id="1d@2d"),
    pytest.param((2, 2, 3), (2, 3, 4), id="3d@3d"),
    pytest.param((2, 1, 3, 4), (5, 4, 2), id="4d@3d-broadcast"),
    pytest.param((2, 3, 4), (4, 5), id="3d@2d"),
    pytest.param((3, 4), (2, 4, 5), id="2d@3d"),
    pytest.param((3,), (2, 3, 4), id="1d@3d"),
    pytest.param((2, 3, 4), (4,), id="3d@1d"),
    pytest.param((3,), (2, 5, 3, 4), id="1d@4d"),
    pytest.param((2, 5, 3, 4), (4,), id="4d@1d"),
    pytest.param((3, 1), (1, 4), id="outer-product"),
]


# ================================================================== forward


@pytest.mark.parametrize("shape_a, shape_b", SHAPE_CASES)
def test_matmul_operator_forward_matches_numpy(shape_a, shape_b):
    A, B, _ = make_case(shape_a, shape_b)

    out = Tensor(A) @ Tensor(B)

    expected = np.matmul(A, B)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out.data, expected)


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [pytest.param((2, 3), (3, 4), id="2d@2d"), pytest.param((3,), (3, 4), id="1d@2d")],
)
def test_matmul_method_forward_matches_numpy(shape_a, shape_b):
    # .matmul is the one-line implementation behind @, which is tested on every
    # shape above, so two shapes are enough to prove the method itself is wired.
    A, B, _ = make_case(shape_a, shape_b)

    out = Tensor(A).matmul(Tensor(B))

    np.testing.assert_allclose(out.data, np.matmul(A, B))


def test_matmul_returns_a_tensor():
    out = Tensor(np.ones((2, 3))) @ Tensor(np.ones((3, 4)))

    assert isinstance(out, Tensor)


def test_vector_dot_vector_gives_zero_dim_result():
    out = Tensor([1.0, 2.0, 3.0]) @ Tensor([4.0, 5.0, 6.0])

    assert out.ndim == 0
    assert out.shape == ()
    assert out.data == pytest.approx(32.0)


def test_matmul_hand_computed_2x2_forward():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])

    out = a @ b

    np.testing.assert_array_equal(out.data, [[19.0, 22.0], [43.0, 50.0]])


def test_matmul_with_numpy_array_on_the_right():
    A, B, _ = make_case((2, 3), (3, 4))

    out = Tensor(A) @ B

    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, np.matmul(A, B))


def test_matmul_with_list_on_the_right():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = [[1.0], [0.0], [-1.0]]

    out = Tensor(A) @ B

    np.testing.assert_allclose(out.data, np.matmul(A, np.array(B)))


def test_rmatmul_numpy_array_on_the_left_keeps_operand_order():
    A, B, _ = make_case((2, 3), (3, 4))

    out = A @ Tensor(B)

    assert isinstance(out, Tensor)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out.data, np.matmul(A, B))


def test_rmatmul_list_on_the_left_keeps_operand_order():
    A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    B = make_data((3, 4), seed=1)

    out = A @ Tensor(B)

    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, np.matmul(np.array(A), B))


# ================================================================== graph wiring


@pytest.mark.parametrize(
    "grad_a, grad_b, expected",
    [(True, True, True), (True, False, True), (False, True, True), (False, False, False)],
    ids=["both", "left-only", "right-only", "neither"],
)
def test_matmul_requires_grad_if_either_operand_does(grad_a, grad_b, expected):
    a = Tensor(np.ones((2, 3)), requires_grad=grad_a)
    b = Tensor(np.ones((3, 4)), requires_grad=grad_b)

    out = a @ b

    assert bool(out.requires_grad) is expected


def test_matmul_is_wired_into_graph():
    a = Tensor(np.ones((2, 3)), requires_grad=True)
    b = Tensor(np.ones((3, 4)), requires_grad=True)

    out = a @ b

    assert a in out._prev
    assert b in out._prev
    assert out._backward is not None


def test_matmul_does_not_modify_operands_in_forward():
    A, B, _ = make_case((2, 3), (3, 4))
    a, b = Tensor(A.copy()), Tensor(B.copy())

    a @ b

    np.testing.assert_array_equal(a.data, A)
    np.testing.assert_array_equal(b.data, B)


def test_matmul_does_not_modify_operands_in_backward():
    A, B, W = make_case((2, 2, 3), (2, 3, 4))

    a, b = run_weighted(A, B, W)

    np.testing.assert_array_equal(a.data, A)
    np.testing.assert_array_equal(b.data, B)


def test_matmul_output_does_not_share_memory_with_operands():
    a = Tensor(np.eye(3))
    b = Tensor(np.eye(3))

    out = a @ b

    assert not np.shares_memory(out.data, a.data)
    assert not np.shares_memory(out.data, b.data)


# ================================================================== backward: hand computed


def test_matmul_2x2_sum_gives_hand_computed_grads():
    # C = A @ B, loss = C.sum(), so dC is all ones.
    # dA = ones @ B^T: each row is the row sums of B -> [11, 15].
    # dB = A^T @ ones: each column is the column sums of A -> [[4, 4], [6, 6]].
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)

    (a @ b).sum().backward()

    np.testing.assert_allclose(a.grad, [[11.0, 15.0], [11.0, 15.0]])
    np.testing.assert_allclose(b.grad, [[4.0, 4.0], [6.0, 6.0]])


def test_matmul_2x2_weighted_gives_hand_computed_grads():
    # dC = W = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]], A = [[1, 2], [3, 4]].
    # dA = W @ B^T = [[1*5+2*6, 1*7+2*8], [3*5+4*6, 3*7+4*8]] = [[17, 23], [39, 53]]
    # dB = A^T @ W = [[1*1+3*3, 1*2+3*4], [2*1+4*3, 2*2+4*4]] = [[10, 14], [14, 20]]
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    w = Tensor([[1.0, 2.0], [3.0, 4.0]])

    ((a @ b) * w).sum().backward()

    np.testing.assert_allclose(a.grad, [[17.0, 23.0], [39.0, 53.0]])
    np.testing.assert_allclose(b.grad, [[10.0, 14.0], [14.0, 20.0]])


def test_vector_dot_vector_backward_gives_the_other_vector():
    # d(a . b)/da = b and d(a . b)/db = a; the 0-d result can call backward directly.
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = Tensor([4.0, 5.0, 6.0], requires_grad=True)

    (a @ b).backward()

    np.testing.assert_allclose(a.grad, [4.0, 5.0, 6.0])
    np.testing.assert_allclose(b.grad, [1.0, 2.0, 3.0])


def test_vector_dot_vector_scaled_backward():
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = Tensor([4.0, 5.0, 6.0], requires_grad=True)

    ((a @ b) * Tensor(2.5)).sum().backward()

    np.testing.assert_allclose(a.grad, [10.0, 12.5, 15.0])
    np.testing.assert_allclose(b.grad, [2.5, 5.0, 7.5])


def test_matrix_vector_backward_hand_computed():
    # C = A @ v with A (2, 3), v (3,), dC = [1, 2].
    # dA = outer(dC, v) = [[1, 0, -1], [2, 0, -2]]
    # dv = A^T @ dC = [1+8, 2+10, 3+12] = [9, 12, 15]
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    v = Tensor([1.0, 0.0, -1.0], requires_grad=True)

    ((a @ v) * Tensor([1.0, 2.0])).sum().backward()

    np.testing.assert_allclose(a.grad, [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0]])
    np.testing.assert_allclose(v.grad, [9.0, 12.0, 15.0])


def test_vector_matrix_backward_hand_computed():
    # C = v @ B with v (2,), B (2, 3), dC = [1, 2, 3].
    # dv = B @ dC = [1+4+9, 4+10+18] = [14, 32]
    # dB = outer(v, dC) = [[2, 4, 6], [-1, -2, -3]]
    v = Tensor([2.0, -1.0], requires_grad=True)
    b = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)

    ((v @ b) * Tensor([1.0, 2.0, 3.0])).sum().backward()

    np.testing.assert_allclose(v.grad, [14.0, 32.0])
    np.testing.assert_allclose(b.grad, [[2.0, 4.0, 6.0], [-1.0, -2.0, -3.0]])


def test_broadcast_batch_operand_grad_is_summed_over_the_batch():
    # A (2, 1, 2) @ B (2, 2) with loss = sum: every batch uses the same B,
    # so dB is the sum over the batch of A_i^T @ ones.
    a = Tensor([[[1.0, 2.0]], [[3.0, 4.0]]], requires_grad=True)
    b = Tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)

    (a @ b).sum().backward()

    np.testing.assert_allclose(b.grad, [[4.0, 4.0], [6.0, 6.0]])
    np.testing.assert_allclose(a.grad, np.ones((2, 1, 2)))


# ================================================================== backward: shape matrix


@pytest.mark.parametrize("shape_a, shape_b", SHAPE_CASES)
def test_matmul_grad_shapes_equal_operand_shapes(shape_a, shape_b):
    A, B, W = make_case(shape_a, shape_b)

    a, b = run_weighted(A, B, W)

    assert a.grad.shape == shape_a
    assert b.grad.shape == shape_b


@pytest.mark.parametrize("shape_a, shape_b", SHAPE_CASES)
def test_matmul_weighted_grads_match_reference(shape_a, shape_b):
    A, B, W = make_case(shape_a, shape_b)

    a, b = run_weighted(A, B, W)

    expected_a, expected_b = reference_grads(A, B, W)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)


@pytest.mark.parametrize("shape_a, shape_b", SHAPE_CASES)
def test_matmul_weighted_grads_match_numeric_gradient(shape_a, shape_b):
    A, B, W = make_case(shape_a, shape_b)

    a, b = run_weighted(A, B, W)

    numeric_a = numeric_grad(lambda x: weighted_loss(x, B, W), A)
    numeric_b = numeric_grad(lambda x: weighted_loss(A, x, W), B)
    np.testing.assert_allclose(a.grad, numeric_a, atol=1e-5)
    np.testing.assert_allclose(b.grad, numeric_b, atol=1e-5)


def test_matmul_method_backward_matches_operator():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    (a.matmul(b) * Tensor(W)).sum().backward()

    expected_a, expected_b = reference_grads(A, B, W)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)


# ============================================================== backward: which operand gets a grad


def test_only_left_operand_gets_grad():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A, requires_grad=True)
    b = Tensor(B, requires_grad=False)

    ((a @ b) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(a.grad, reference_grads(A, B, W)[0])
    assert b.grad is None


def test_only_right_operand_gets_grad():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A, requires_grad=False)
    b = Tensor(B, requires_grad=True)

    ((a @ b) * Tensor(W)).sum().backward()

    assert a.grad is None
    np.testing.assert_allclose(b.grad, reference_grads(A, B, W)[1])


def test_constant_broadcast_operand_gets_no_grad():
    A, B, W = make_case((2, 1, 3, 4), (5, 4, 2))
    a = Tensor(A, requires_grad=True)
    b = Tensor(B, requires_grad=False)

    ((a @ b) * Tensor(W)).sum().backward()

    assert a.grad.shape == A.shape
    assert b.grad is None


@pytest.mark.parametrize(
    "shape_a, shape_b, grad_side",
    [
        pytest.param((2, 3, 4), (4, 5), "b", id="3d@2d-right-only"),
        pytest.param((3, 4), (2, 4, 5), "a", id="2d@3d-left-only"),
        pytest.param((3,), (2, 3, 4), "a", id="1d@3d-left-only"),
        pytest.param((2, 3, 4), (4,), "b", id="3d@1d-right-only"),
        pytest.param((2, 1, 3, 4), (5, 4, 2), "b", id="4d@3d-right-only"),
    ],
)
def test_only_broadcast_operand_requires_grad(shape_a, shape_b, grad_side):
    A, B, W = make_case(shape_a, shape_b)
    a = Tensor(A.copy(), requires_grad=grad_side == "a")
    b = Tensor(B.copy(), requires_grad=grad_side == "b")

    ((a @ b) * Tensor(W)).sum().backward()

    expected_a, expected_b = reference_grads(A, B, W)
    if grad_side == "a":
        assert b.grad is None
        assert a.grad.shape == shape_a
        np.testing.assert_allclose(a.grad, expected_a)
        numeric = numeric_grad(lambda x: weighted_loss(x, B, W), A)
        np.testing.assert_allclose(a.grad, numeric, atol=1e-5)
    else:
        assert a.grad is None
        assert b.grad.shape == shape_b
        np.testing.assert_allclose(b.grad, expected_b)
        numeric = numeric_grad(lambda x: weighted_loss(A, x, W), B)
        np.testing.assert_allclose(b.grad, numeric, atol=1e-5)


def test_rmatmul_numpy_left_operand_gives_right_tensor_its_grad():
    A, B, W = make_case((2, 3), (3, 4))
    b = Tensor(B.copy(), requires_grad=True)

    ((A @ b) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(b.grad, A.T @ W)


def test_rmatmul_list_left_operand_gives_right_tensor_its_grad():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = make_data((3, 4), seed=1)
    W = weights((2, 4))
    b = Tensor(B.copy(), requires_grad=True)

    ((A.tolist() @ b) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(b.grad, A.T @ W)


def test_matmul_with_numpy_right_operand_gives_left_tensor_its_grad():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)

    ((a @ B) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(a.grad, W @ B.T)


# ================================================================= backward: reuse and accumulation


def test_square_matrix_times_itself_accumulates_both_sides():
    A = make_data((3, 3), seed=2)
    W = weights((3, 3))
    a = Tensor(A.copy(), requires_grad=True)

    ((a @ a) * Tensor(W)).sum().backward()

    expected = W @ A.T + A.T @ W
    np.testing.assert_allclose(a.grad, expected)
    numeric = numeric_grad(lambda x: weighted_loss(x, x, W), A)
    np.testing.assert_allclose(a.grad, numeric, atol=1e-5)


def test_vector_dot_itself_gives_twice_the_vector():
    a = Tensor([1.0, -2.0, 3.0], requires_grad=True)

    (a @ a).backward()

    np.testing.assert_allclose(a.grad, [2.0, -4.0, 6.0])


def test_same_product_used_twice_doubles_the_grads():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    ((a @ b + a @ b) * Tensor(W)).sum().backward()

    expected_a, expected_b = reference_grads(A, B, W)
    np.testing.assert_allclose(a.grad, 2 * expected_a)
    np.testing.assert_allclose(b.grad, 2 * expected_b)


def test_same_matmul_node_used_twice_accumulates():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    c = a @ b
    ((c * Tensor(W)) + c).sum().backward()

    expected_a, expected_b = reference_grads(A, B, W + 1.0)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)


def test_backward_twice_accumulates_at_leaves_without_over_counting_the_product():
    # Repo convention (tests/test_tensor.py): leaf grads accumulate across
    # backward() calls, intermediate grads are rebuilt from scratch each call.
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    c = a @ b
    loss = (c * Tensor(W)).sum()

    loss.backward()
    loss.backward()

    expected_a, expected_b = reference_grads(A, B, W)
    np.testing.assert_allclose(a.grad, 2 * expected_a)
    np.testing.assert_allclose(b.grad, 2 * expected_b)
    np.testing.assert_allclose(c.grad, W)


def test_backward_after_zero_grad_gives_a_single_gradient():
    A, B, W = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    loss = ((a @ b) * Tensor(W)).sum()

    loss.backward()
    loss.zero_grad()
    loss.backward()

    expected_a, expected_b = reference_grads(A, B, W)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)


# ================================================================== backward: non-contiguous data


def test_matmul_with_transposed_view_data_matches_reference():
    # A.T is an F-ordered view; Tensor keeps that layout when it copies.
    A_source = make_data((3, 2), seed=0)
    B_source = make_data((4, 3), seed=1)
    A_view, B_view = A_source.T, B_source.T
    assert not A_view.flags.c_contiguous
    assert not B_view.flags.c_contiguous
    W = weights((2, 4))
    A_before, B_before = A_source.copy(), B_source.copy()
    a = Tensor(A_view, requires_grad=True)
    b = Tensor(B_view, requires_grad=True)

    out = a @ b
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, A_view @ B_view)
    expected_a, expected_b = reference_grads(
        np.ascontiguousarray(A_view), np.ascontiguousarray(B_view), W
    )
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)
    np.testing.assert_array_equal(A_source, A_before)
    np.testing.assert_array_equal(B_source, B_before)


def test_matmul_with_strided_slice_data_matches_reference():
    A_source = make_data((2, 6), seed=0)
    A_view = A_source[:, ::2]
    assert not A_view.flags.c_contiguous
    B = make_data((3, 4), seed=1)
    W = weights((2, 4))
    A_before = A_source.copy()
    a = Tensor(A_view, requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    out = a @ b
    (out * Tensor(W)).sum().backward()

    np.testing.assert_allclose(out.data, A_view @ B)
    expected_a, expected_b = reference_grads(np.ascontiguousarray(A_view), B, W)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)
    np.testing.assert_array_equal(A_source, A_before)


# ================================================================== zero-size dimensions


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        pytest.param((0, 3), (3, 2), id="empty-rows"),
        pytest.param((2, 0), (0, 3), id="empty-inner"),
        pytest.param((3, 0), (0,), id="empty-inner-2d@1d"),
        pytest.param((0,), (0,), id="empty-1d@1d"),
        pytest.param((0, 3, 4), (4, 5), id="empty-batch"),
    ],
)
def test_matmul_zero_size_forward_matches_numpy(shape_a, shape_b):
    A, B, _ = make_case(shape_a, shape_b)

    out = Tensor(A) @ Tensor(B)

    expected = np.matmul(A, B)
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out.data, expected)


def test_matmul_empty_inner_dim_forward_is_zeros():
    out = Tensor(np.ones((2, 0))) @ Tensor(np.ones((0, 3)))

    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out.data, np.zeros((2, 3)))


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        pytest.param((0, 3), (3, 2), id="empty-rows"),
        pytest.param((2, 0), (0, 3), id="empty-inner"),
        pytest.param((3, 0), (0,), id="empty-inner-2d@1d"),
        pytest.param((0,), (0,), id="empty-1d@1d"),
        pytest.param((0, 3, 4), (4, 5), id="empty-batch"),
    ],
)
def test_matmul_zero_size_grads_are_zeros_of_operand_shape(shape_a, shape_b):
    # Empty grads are compared to empty zeros, which is vacuous; the
    # non-empty ones (e.g. dB for (0,3)@(3,2)) must really be zeros.
    A, B, W = make_case(shape_a, shape_b)

    a, b = run_weighted(A, B, W)

    assert a.grad is not None
    assert b.grad is not None
    assert a.grad.shape == shape_a
    assert b.grad.shape == shape_b
    np.testing.assert_array_equal(a.grad, np.zeros(shape_a))
    np.testing.assert_array_equal(b.grad, np.zeros(shape_b))


# ================================================================= backward: chained with other ops


def test_two_layer_composition_matches_numeric_gradient():
    # y = ((x @ w1 + bias) * (x @ w1 + bias)) @ w2, batched x, bias broadcast.
    X = make_data((2, 3, 4), seed=0)
    W1 = make_data((4, 5), seed=1)
    BIAS = make_data((5,), seed=2)
    W2 = make_data((5, 2), seed=3)
    W = weights((2, 3, 2))

    def loss(x, w1, bias, w2):
        h = x @ w1 + bias
        return float(((h * h) @ w2 * W).sum())

    x = Tensor(X.copy(), requires_grad=True)
    w1 = Tensor(W1.copy(), requires_grad=True)
    bias = Tensor(BIAS.copy(), requires_grad=True)
    w2 = Tensor(W2.copy(), requires_grad=True)
    h = x @ w1 + bias
    (((h * h) @ w2) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(x.grad, numeric_grad(lambda t: loss(t, W1, BIAS, W2), X), atol=1e-5)
    np.testing.assert_allclose(w1.grad, numeric_grad(lambda t: loss(X, t, BIAS, W2), W1), atol=1e-5)
    np.testing.assert_allclose(
        bias.grad, numeric_grad(lambda t: loss(X, W1, t, W2), BIAS), atol=1e-5
    )
    np.testing.assert_allclose(w2.grad, numeric_grad(lambda t: loss(X, W1, BIAS, t), W2), atol=1e-5)


def test_matmul_result_times_tensor():
    A, B, _ = make_case((2, 3), (3, 4))
    C = make_data((2, 4), seed=3)
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    c = Tensor(C.copy(), requires_grad=True)

    ((a @ b) * c).sum().backward()

    expected_a, expected_b = reference_grads(A, B, C)
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)
    np.testing.assert_allclose(c.grad, np.matmul(A, B))


def test_three_matrix_chain_matches_numeric_gradient():
    A = make_data((2, 3), seed=0)
    B = make_data((3, 4), seed=1)
    C = make_data((4, 2), seed=2)
    W = weights((2, 2))

    def loss(x, y, z):
        return float((x @ y @ z * W).sum())

    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    c = Tensor(C.copy(), requires_grad=True)
    ((a @ b @ c) * Tensor(W)).sum().backward()

    np.testing.assert_allclose(a.grad, numeric_grad(lambda t: loss(t, B, C), A), atol=1e-5)
    np.testing.assert_allclose(b.grad, numeric_grad(lambda t: loss(A, t, C), B), atol=1e-5)
    np.testing.assert_allclose(c.grad, numeric_grad(lambda t: loss(A, B, t), C), atol=1e-5)


def test_three_matrix_chain_hand_computed_with_sum():
    # loss = sum(A @ B @ C); with B = I, dA = ones @ C^T and dC = A^T @ ones.
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    c = Tensor([[1.0, -1.0], [2.0, 0.5]], requires_grad=True)

    (a @ b @ c).sum().backward()

    np.testing.assert_allclose(a.grad, [[0.0, 2.5], [0.0, 2.5]])
    # dB = A^T @ ones @ C^T, was computed by backward() but never asserted.
    np.testing.assert_allclose(b.grad, [[0.0, 10.0], [0.0, 15.0]])
    np.testing.assert_allclose(c.grad, [[4.0, 4.0], [6.0, 6.0]])


def test_matmul_with_transposed_operand():
    A = make_data((2, 3), seed=0)
    B = make_data((4, 3), seed=1)
    W = weights((2, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    ((a @ b.transpose()) * Tensor(W)).sum().backward()

    # loss = sum((A @ B^T) * W): dA = W @ B, dB = W^T @ A
    np.testing.assert_allclose(a.grad, W @ B)
    np.testing.assert_allclose(b.grad, W.T @ A)


def test_matmul_with_reshaped_operand_matches_numeric_gradient():
    A = make_data((6,), seed=0)
    B = make_data((3, 4), seed=1)
    W = weights((2, 4))

    def loss(x):
        return float((x.reshape(2, 3) @ B * W).sum())

    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)
    ((a.reshape((2, 3)) @ b) * Tensor(W)).sum().backward()

    assert a.grad.shape == (6,)
    np.testing.assert_allclose(a.grad, numeric_grad(loss, A), atol=1e-5)
    np.testing.assert_allclose(b.grad, A.reshape(2, 3).T @ W)


def test_matmul_then_mean():
    A, B, _ = make_case((2, 3), (3, 4))
    a = Tensor(A.copy(), requires_grad=True)
    b = Tensor(B.copy(), requires_grad=True)

    (a @ b).mean().backward()

    expected_a, expected_b = reference_grads(A, B, np.full((2, 4), 1.0 / 8.0))
    np.testing.assert_allclose(a.grad, expected_a)
    np.testing.assert_allclose(b.grad, expected_b)


# ================================================================== errors


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        pytest.param((2, 3), (2, 3), id="2d-inner-mismatch"),
        pytest.param((3,), (4,), id="1d-length-mismatch"),
        pytest.param((2, 3), (4,), id="2d@1d-mismatch"),
        pytest.param((2, 3, 4), (2, 3, 4), id="batched-inner-mismatch"),
        pytest.param((2, 3, 4), (3, 5), id="3d@2d-inner-mismatch"),
    ],
)
def test_matmul_inner_dimension_mismatch_raises_value_error(shape_a, shape_b):
    a = Tensor(np.ones(shape_a))
    b = Tensor(np.ones(shape_b))

    with pytest.raises(ValueError):
        a @ b


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        pytest.param((2, 3, 4), (3, 4, 5), id="3d@3d-batch-2-vs-3"),
        pytest.param((2, 2, 3, 4), (3, 4, 5), id="4d@3d-batch-2-vs-3"),
        pytest.param((2, 3, 4), (5, 4, 2), id="3d@3d-batch-2-vs-5"),
    ],
)
def test_matmul_non_broadcastable_batch_dims_raise_value_error(shape_a, shape_b):
    # Inner dims match (4 and 4), so only the batch dims can cause the error.
    a = Tensor(np.ones(shape_a))
    b = Tensor(np.ones(shape_b))

    with pytest.raises(ValueError):
        a @ b


@pytest.mark.parametrize("other_shape", [(3,), (2, 3), (2, 3, 4)], ids=["1d", "2d", "3d"])
def test_matmul_zero_dim_left_operand_raises_value_error(other_shape):
    a = Tensor(2.0)
    b = Tensor(np.ones(other_shape))

    with pytest.raises(ValueError):
        a @ b


@pytest.mark.parametrize("other_shape", [(3,), (2, 3), (2, 3, 4)], ids=["1d", "2d", "3d"])
def test_matmul_zero_dim_right_operand_raises_value_error(other_shape):
    a = Tensor(np.ones(other_shape))
    b = Tensor(2.0)

    with pytest.raises(ValueError):
        a @ b


def test_matmul_python_scalar_operand_raises_value_error():
    a = Tensor(np.ones((2, 3)))

    with pytest.raises(ValueError):
        a @ 2.0


# ------------------------------------------------ coverage gaps (Layer 1 review)


def test_2x2_hand_computed_with_weights_that_differ_from_a():
    # The older 2x2 test uses W == A, which hides a mix-up of A and dC.
    # dA = W @ B^T and dB = A^T @ W, worked out by hand.
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    W = np.array([[1.0, 0.0], [2.0, -1.0]])
    ((a @ b) * Tensor(W)).sum().backward()
    np.testing.assert_allclose(a.grad, [[5.0, 7.0], [4.0, 6.0]])
    np.testing.assert_allclose(b.grad, [[7.0, -3.0], [10.0, -4.0]])


def test_batch_broadcast_with_a_non_identity_non_symmetric_b():
    # (2,1,2) @ (2,2): with B = identity, B^T == B and a missing transpose in dA
    # goes unnoticed. Here ones(1,2) @ B^T = [3, 7] but ones(1,2) @ B = [4, 6].
    a = Tensor([[[1.0, 2.0]], [[3.0, 4.0]]], requires_grad=True)
    b = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    (a @ b).sum().backward()
    np.testing.assert_allclose(a.grad, [[[3.0, 7.0]], [[3.0, 7.0]]])
    np.testing.assert_allclose(b.grad, [[4.0, 4.0], [6.0, 6.0]])


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        pytest.param((2, 3, 4), (1, 4, 5), id="right-batch-stretched"),
        pytest.param((2, 1, 3, 4), (1, 5, 4, 2), id="both-batches-stretched"),
        pytest.param((1, 3, 4), (2, 4, 5), id="left-batch-stretched"),
    ],
)
def test_stretched_batch_dims_on_either_side_are_summed_back(shape_a, shape_b):
    A, B, W = make_case(shape_a, shape_b)
    a, b = run_weighted(A, B, W)
    dA, dB = reference_grads(A, B, W)
    assert a.grad.shape == shape_a
    assert b.grad.shape == shape_b
    np.testing.assert_allclose(a.grad, dA)
    np.testing.assert_allclose(b.grad, dB)


@pytest.mark.parametrize(
    "shape_a, shape_b, zero_grad_operand",
    [
        pytest.param((3, 4), (0, 4, 5), "a", id="empty-batch-on-the-right"),
        pytest.param((2, 3), (3, 0), "a", id="zero-width-output"),
        pytest.param((0,), (0, 3), "none", id="empty-1d-left"),
    ],
)
def test_zero_size_operands_give_correctly_shaped_gradients(shape_a, shape_b, zero_grad_operand):
    a = Tensor(np.ones(shape_a), requires_grad=True)
    b = Tensor(np.ones(shape_b), requires_grad=True)
    (a @ b).sum().backward()
    assert a.grad.shape == shape_a
    assert b.grad.shape == shape_b
    if zero_grad_operand == "a":
        # Nothing contributed to a non-empty operand, so its gradient is zeros.
        np.testing.assert_array_equal(a.grad, np.zeros(shape_a))


@pytest.mark.parametrize("shape_a, shape_b", [((3,), (4, 5)), ((3,), (2, 4, 5)), ((4, 5), (3,))])
def test_1d_operand_with_a_mismatched_inner_dim_raises_value_error(shape_a, shape_b):
    with pytest.raises(ValueError):
        Tensor(np.ones(shape_a)) @ Tensor(np.ones(shape_b))


def test_python_scalar_on_the_left_raises_value_error():
    with pytest.raises(ValueError):
        2.0 @ Tensor(np.ones((2, 3)))


def test_rmatmul_with_a_1d_numpy_left_operand_gives_the_right_gradient():
    left = np.array([1.0, 2.0, 3.0])
    b = Tensor(np.arange(1.0, 13.0).reshape(3, 4), requires_grad=True)
    out = left @ b
    assert isinstance(out, Tensor)
    out.sum().backward()
    np.testing.assert_allclose(b.grad, np.broadcast_to(left[:, None], (3, 4)))


def test_rmatmul_with_a_batched_numpy_left_operand_sums_the_batch():
    left = np.arange(1.0, 25.0).reshape(2, 3, 4)
    b = Tensor(np.ones((4, 5)), requires_grad=True)
    (left @ b).sum().backward()
    column_totals = left.sum(axis=(0, 1))
    np.testing.assert_allclose(b.grad, np.broadcast_to(column_totals[:, None], (4, 5)))


def test_batched_self_matmul_accumulates_both_uses():
    X = make_data((2, 3, 3), seed=5)
    x = Tensor(X.copy(), requires_grad=True)
    (x @ x).sum().backward()
    ones = np.ones_like(X)
    expected = np.matmul(ones, np.swapaxes(X, -1, -2)) + np.matmul(np.swapaxes(X, -1, -2), ones)
    np.testing.assert_allclose(x.grad, expected)


def test_gram_matrix_x_times_x_transposed():
    # C = X X^T, G = ones(3,3) is symmetric, so dX = G X + G^T X = 2 G X.
    X = make_data((3, 4), seed=6)
    x = Tensor(X.copy(), requires_grad=True)
    (x @ x.transpose()).sum().backward()
    np.testing.assert_allclose(x.grad, 2.0 * np.ones((3, 3)) @ X)


def test_integer_operands_are_cast_to_float64_with_float_gradients():
    A = np.arange(6).reshape(2, 3)
    B = np.array([[1, 2], [3, 4], [5, 6]])
    a = Tensor(A, requires_grad=True)
    b = Tensor(B, requires_grad=True)
    out = a @ b
    assert out.data.dtype == np.float64
    np.testing.assert_array_equal(out.data, np.matmul(A, B))
    out.sum().backward()
    assert a.grad.dtype == np.float64 and b.grad.dtype == np.float64
    np.testing.assert_allclose(a.grad, np.ones((2, 2)) @ B.T)


def test_zero_grad_after_a_self_matmul_clears_the_shared_leaf():
    A = make_data((3, 3), seed=7)
    a = Tensor(A.copy(), requires_grad=True)
    loss = ((a @ a) * Tensor(weights((3, 3)))).sum()  # a is pushed twice
    loss.backward()
    assert a.grad is not None and np.any(a.grad)
    loss.zero_grad()
    assert a.grad is None or not np.any(a.grad)


# --- backward only computes the gradients that are needed (performance, 13b)
# Each gradient needs one np.swapaxes call, so counting the calls shows which
# gradients were computed. A matmul gradient costs as much as the forward product.


def count_swapaxes_during_backward(monkeypatch, a_tracked, b_tracked):
    a = Tensor(np.ones((2, 3)), requires_grad=a_tracked)
    b = Tensor(np.ones((3, 4)), requires_grad=b_tracked)
    loss = (a @ b).sum()
    real = np.swapaxes
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(np, "swapaxes", spy)
    loss.backward()
    return len(calls), a, b


@pytest.mark.parametrize(
    "a_tracked, b_tracked, expected_calls",
    [(True, True, 2), (False, True, 1), (True, False, 1)],
    ids=["both-tracked", "only-b-tracked", "only-a-tracked"],
)
def test_matmul_backward_skips_the_gradient_of_an_untracked_operand(
    monkeypatch, a_tracked, b_tracked, expected_calls
):
    calls, a, b = count_swapaxes_during_backward(monkeypatch, a_tracked, b_tracked)
    assert calls == expected_calls
    assert (a.grad is not None) == a_tracked
    assert (b.grad is not None) == b_tracked

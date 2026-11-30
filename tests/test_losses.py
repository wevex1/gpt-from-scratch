"""Layer 2 tests, step 3: softmax, log_softmax, mse_loss, cross_entropy.

Contract
--------
    from nn.losses import mse_loss, softmax, log_softmax, cross_entropy

All four are differentiable functions that return Tensors built from Tensor
ops, so backward() works through them.

softmax(logits, axis=-1)
  - Entries in [0, 1] that sum to 1 along axis; output shape equals the input
    shape.
  - Invariant to adding a constant along axis.
  - Numerically stable: logits like [1000, 1001, 999] and [-1000, 0] give
    finite, correct results (no nan or inf).

log_softmax(logits, axis=-1)
  - Equals log(softmax(logits)) at moderate values.
  - Stable and exact where softmax underflows: [0, -1000] gives [0, -1000] up
    to float tolerance, and [1000, 0] is fine.

mse_loss(pred, target)
  - A 0-d Tensor equal to mean((pred - target)**2) over ALL elements.
  - target may be a Tensor or array-like and is treated as data (it never
    receives a gradient).
  - Shapes must match exactly: pred.shape != target.shape raises ValueError
    (this rules out the silent (N, 1) vs (N,) broadcast to (N, N)).
  - Zero-size input raises ValueError.
  - If pred does not require grad, neither does the result.

cross_entropy(logits, targets)
  - logits: Tensor of shape (N, C). targets: integer class indices,
    array-like of shape (N,) (a list or an ndarray).
  - Returns a 0-d Tensor = mean over the batch of
    -log_softmax(logits)[i, targets[i]].
  - Gradient wrt logits: (softmax(logits) - one_hot(targets)) / N.
  - Stable: logits of magnitude 1000 give a finite loss; a very confident
    correct prediction gives a loss of about 0 (not nan, not negative).
  - Errors: logits.ndim != 2 -> ValueError; targets.shape != (N,) ->
    ValueError; non-integer targets (floats) -> TypeError; any target < 0 or
    >= C -> ValueError; N == 0 -> ValueError.
  - targets are not tracked and get no gradient.

A call that raises must leave its inputs' data and grads unchanged.

Expected values come from plain NumPy references written in this file,
hand-computed numbers and grad_check. Backward tests weight the output with
non-uniform coefficients: sum(softmax) is the constant 1, so an unweighted
check would pass for any softmax.
"""

import numpy as np
import pytest

from autograd.gradcheck import grad_check
from autograd.tensor import Tensor
from nn.losses import cross_entropy, log_softmax, mse_loss, softmax


# ------------------------------------------------------------------ references


def ref_softmax(z, axis=-1):
    """Plain NumPy softmax, shifted by the max for stability."""
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def ref_cross_entropy(z, targets):
    """Plain NumPy cross-entropy via a loop, independent of any one-hot trick."""
    total = 0.0
    for row, t in zip(z, targets):
        m = row.max()
        total += -(row[t] - m - np.log(np.exp(row - m).sum()))
    return total / len(targets)


def one_hot(targets, num_classes):
    out = np.zeros((len(targets), num_classes))
    for i, t in enumerate(targets):
        out[i, t] = 1.0
    return out


LOGITS = np.array(
    [
        [1.0, -0.5, 2.0, 0.3],
        [-1.2, 0.4, 0.0, 1.5],
        [0.7, 0.7, -2.0, 0.1],
    ]
)  # N = 3, C = 4, so dividing by C instead of N shows
TARGETS = np.array([2, 0, 1])


# ------------------------------------------------------------------ softmax


def test_softmax_matches_reference_on_rows():
    out = softmax(Tensor(LOGITS))

    assert isinstance(out, Tensor)
    assert out.shape == (3, 4)
    np.testing.assert_allclose(out.data, ref_softmax(LOGITS))


def test_softmax_of_hand_computed_values():
    out = softmax(Tensor([0.0, np.log(3.0)]))

    np.testing.assert_allclose(out.data, [0.25, 0.75])


def test_softmax_rows_sum_to_one_and_lie_in_unit_interval():
    z = np.random.default_rng(0).normal(scale=3.0, size=(5, 7))

    p = softmax(Tensor(z)).data

    assert np.all(p >= 0.0)
    assert np.all(p <= 1.0)
    np.testing.assert_allclose(p.sum(axis=-1), np.ones(5))


def test_softmax_along_axis_0_normalises_columns():
    z = LOGITS.T  # (4, 3), non-square so a wrong axis shows

    out = softmax(Tensor(z), axis=0)

    assert out.shape == (4, 3)
    np.testing.assert_allclose(out.data, ref_softmax(z, axis=0))
    np.testing.assert_allclose(out.data.sum(axis=0), np.ones(3))


def test_softmax_on_a_3d_input_uses_the_last_axis_by_default():
    z = np.random.default_rng(1).normal(size=(2, 3, 4))

    out = softmax(Tensor(z))

    assert out.shape == (2, 3, 4)
    np.testing.assert_allclose(out.data, ref_softmax(z, axis=-1))


def test_softmax_is_invariant_to_a_constant_per_row():
    shift = np.array([[100.0], [-50.0], [3.0]])

    shifted = softmax(Tensor(LOGITS + shift)).data

    np.testing.assert_allclose(shifted, ref_softmax(LOGITS), atol=1e-12)


def test_softmax_is_stable_for_large_positive_logits():
    out = softmax(Tensor([1000.0, 1001.0, 999.0])).data

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, ref_softmax(np.array([1.0, 2.0, 0.0])))


def test_softmax_is_stable_for_large_negative_logits():
    out = softmax(Tensor([-1000.0, 0.0])).data

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [0.0, 1.0], atol=1e-300)


def test_softmax_of_a_single_class_is_one():
    out = softmax(Tensor([[3.0], [-7.0]]))

    assert out.shape == (2, 1)
    np.testing.assert_allclose(out.data, [[1.0], [1.0]])


def test_softmax_gradient_matches_jacobian_closed_form():
    z = Tensor(LOGITS, requires_grad=True)
    c = np.linspace(-1.0, 2.0, 12).reshape(3, 4)

    (softmax(z) * c).sum().backward()

    # d/dz of sum(c * p) is p * (c - sum(c * p)) per row
    p = ref_softmax(LOGITS)
    expected = p * (c - (c * p).sum(axis=-1, keepdims=True))
    assert z.grad.shape == (3, 4)
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


def test_softmax_passes_grad_check_on_both_axes():
    z = Tensor(np.random.default_rng(2).normal(size=(3, 4)))
    c = np.linspace(-2.0, 1.0, 12).reshape(3, 4)

    assert grad_check(lambda t: (softmax(t) * c).sum(), [z])
    assert grad_check(lambda t: (softmax(t, axis=0) * c).sum(), [z])


def test_softmax_gradient_is_finite_for_huge_logits():
    z = Tensor([[1000.0, 1001.0, 999.0]], requires_grad=True)

    (softmax(z) * np.array([1.0, -2.0, 3.0])).sum().backward()

    assert np.all(np.isfinite(z.grad))


def test_softmax_of_untracked_input_does_not_require_grad():
    assert softmax(Tensor(LOGITS)).requires_grad is False


# ------------------------------------------------------------------ log_softmax


def test_log_softmax_equals_log_of_softmax_at_moderate_values():
    out = log_softmax(Tensor(LOGITS))

    assert out.shape == (3, 4)
    np.testing.assert_allclose(out.data, np.log(ref_softmax(LOGITS)))


def test_log_softmax_is_exact_where_softmax_underflows():
    out = log_softmax(Tensor([0.0, -1000.0])).data

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [0.0, -1000.0], atol=1e-9)


def test_log_softmax_is_stable_for_large_positive_logits():
    out = log_softmax(Tensor([1000.0, 0.0])).data

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [0.0, -1000.0], atol=1e-9)


def test_log_softmax_along_axis_0():
    z = LOGITS.T

    out = log_softmax(Tensor(z), axis=0)

    assert out.shape == (4, 3)
    np.testing.assert_allclose(out.data, np.log(ref_softmax(z, axis=0)))


def test_log_softmax_gradient_matches_closed_form():
    z = Tensor(LOGITS, requires_grad=True)
    c = np.linspace(-1.0, 2.0, 12).reshape(3, 4)

    (log_softmax(z) * c).sum().backward()

    # d/dz of sum(c * log p) is c - p * sum(c) per row
    p = ref_softmax(LOGITS)
    expected = c - p * c.sum(axis=-1, keepdims=True)
    assert z.grad.shape == (3, 4)
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


def test_log_softmax_passes_grad_check_on_both_axes():
    z = Tensor(np.random.default_rng(3).normal(size=(3, 4)))
    c = np.linspace(-2.0, 1.0, 12).reshape(3, 4)

    assert grad_check(lambda t: (log_softmax(t) * c).sum(), [z])
    assert grad_check(lambda t: (log_softmax(t, axis=0) * c).sum(), [z])


def test_log_softmax_gradient_is_finite_where_softmax_underflows():
    z = Tensor([[0.0, -1000.0]], requires_grad=True)

    (log_softmax(z) * np.array([[1.0, 2.0]])).sum().backward()

    assert np.all(np.isfinite(z.grad))
    np.testing.assert_allclose(z.grad, [[-2.0, 2.0]], atol=1e-9)


# ------------------------------------------------------------------ mse_loss


def test_mse_is_the_mean_squared_difference_over_all_elements():
    pred = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    target = np.array([[0.0, 2.0, 1.0], [4.0, 8.0, 6.0]])

    loss = mse_loss(pred, target)

    # squared errors 1, 0, 4, 0, 9, 0 -> 14 / 6
    assert isinstance(loss, Tensor)
    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, 14.0 / 6.0)


def test_mse_gradient_is_two_times_error_over_count():
    pred_data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    target = np.array([[0.0, 2.0, 1.0], [4.0, 8.0, 6.0]])
    pred = Tensor(pred_data, requires_grad=True)

    mse_loss(pred, target).backward()

    assert pred.grad.shape == (2, 3)
    np.testing.assert_allclose(pred.grad, 2 * (pred_data - target) / 6)


def test_mse_passes_grad_check():
    rng = np.random.default_rng(4)
    pred = Tensor(rng.normal(size=(4, 3)))
    target = rng.normal(size=(4, 3))

    assert grad_check(lambda p: mse_loss(p, target), [pred])


def test_mse_of_identical_inputs_is_zero():
    x = np.array([1.0, -2.0, 3.5])

    np.testing.assert_allclose(mse_loss(Tensor(x), x).data, 0.0)


def test_mse_accepts_0d_inputs():
    loss = mse_loss(Tensor(3.0, requires_grad=True), 1.0)

    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, 4.0)


def test_mse_accepts_a_list_target():
    loss = mse_loss(Tensor([1.0, 2.0]), [3.0, 2.0])

    np.testing.assert_allclose(loss.data, 2.0)


def test_mse_accepts_an_integer_target():
    loss = mse_loss(Tensor([1.5, 2.0]), np.array([1, 3]))

    np.testing.assert_allclose(loss.data, (0.25 + 1.0) / 2)


def test_mse_untracked_tensor_target_receives_no_grad():
    pred = Tensor([1.0, 2.0], requires_grad=True)
    target = Tensor([0.0, 0.0])

    mse_loss(pred, target).backward()

    assert target.grad is None
    np.testing.assert_allclose(pred.grad, [1.0, 2.0])


def test_mse_of_untracked_pred_does_not_require_grad():
    loss = mse_loss(Tensor([1.0, 2.0]), [0.0, 0.0])

    assert loss.requires_grad is False


def test_mse_rejects_column_vs_flat_shapes():
    pred = Tensor(np.zeros((4, 1)))

    with pytest.raises(ValueError):
        mse_loss(pred, np.zeros(4))


@pytest.mark.parametrize("pred_shape, target_shape", [((3,), (1,)), ((2, 3), (3,)), ((), (1,))])
def test_mse_rejects_broadcastable_but_different_shapes(pred_shape, target_shape):
    with pytest.raises(ValueError):
        mse_loss(Tensor(np.ones(pred_shape)), np.ones(target_shape))


def test_mse_rejects_zero_size_input():
    with pytest.raises(ValueError):
        mse_loss(Tensor(np.zeros((0, 3))), np.zeros((0, 3)))


def test_failed_mse_leaves_pred_data_and_grad_unchanged():
    pred = Tensor([[1.0], [2.0]], requires_grad=True)
    pred.grad = np.array([[5.0], [6.0]])

    with pytest.raises(ValueError):
        mse_loss(pred, [1.0, 2.0])

    np.testing.assert_array_equal(pred.data, [[1.0], [2.0]])
    np.testing.assert_array_equal(pred.grad, [[5.0], [6.0]])


def test_mse_backward_twice_doubles_the_pred_grad():
    pred = Tensor([1.0, 3.0], requires_grad=True)
    loss = mse_loss(pred, [0.0, 1.0])

    loss.backward()
    loss.backward()

    np.testing.assert_allclose(pred.grad, 2 * np.array([1.0, 2.0]))


# ------------------------------------------------------------------ cross_entropy


def test_cross_entropy_matches_reference():
    loss = cross_entropy(Tensor(LOGITS), TARGETS)

    assert isinstance(loss, Tensor)
    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, ref_cross_entropy(LOGITS, TARGETS))


def test_cross_entropy_of_uniform_logits_is_log_c():
    loss = cross_entropy(Tensor(np.zeros((2, 5))), [1, 4])

    np.testing.assert_allclose(loss.data, np.log(5.0))


def test_cross_entropy_accepts_a_list_of_targets():
    loss = cross_entropy(Tensor(LOGITS), TARGETS.tolist())

    np.testing.assert_allclose(loss.data, ref_cross_entropy(LOGITS, TARGETS))


def test_cross_entropy_gradient_is_softmax_minus_one_hot_over_n():
    z = Tensor(LOGITS, requires_grad=True)

    cross_entropy(z, TARGETS).backward()

    expected = (ref_softmax(LOGITS) - one_hot(TARGETS, 4)) / 3
    assert z.grad.shape == (3, 4)
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


def test_cross_entropy_passes_grad_check():
    z = Tensor(np.random.default_rng(5).normal(size=(5, 3)))
    targets = np.array([0, 2, 2, 1, 0])

    assert grad_check(lambda t: cross_entropy(t, targets), [z])


def test_cross_entropy_with_a_batch_of_one():
    z = Tensor([[2.0, 0.0, -1.0]], requires_grad=True)

    loss = cross_entropy(z, [2])
    loss.backward()

    np.testing.assert_allclose(loss.data, ref_cross_entropy(z.data, [2]))
    np.testing.assert_allclose(z.grad, ref_softmax(z.data) - one_hot([2], 3))


def test_cross_entropy_with_a_single_class_is_zero():
    loss = cross_entropy(Tensor([[3.0], [-2.0]]), [0, 0])

    np.testing.assert_allclose(loss.data, 0.0, atol=1e-12)


def test_cross_entropy_is_finite_for_large_logits():
    z = Tensor([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 999.0]], requires_grad=True)

    loss = cross_entropy(z, [2, 2])
    loss.backward()

    # row 0: 1000 - 0 = 1000; row 1: 1000 + log(1 + e^-1) - 999
    expected = (1000.0 + 1.0 + np.log1p(np.exp(-1.0))) / 2
    assert np.isfinite(loss.data)
    np.testing.assert_allclose(loss.data, expected)
    assert np.all(np.isfinite(z.grad))


def test_cross_entropy_of_a_very_wrong_prediction_is_about_the_margin():
    loss = cross_entropy(Tensor([[0.0, 1000.0]]), [0])

    np.testing.assert_allclose(loss.data, 1000.0)


def test_cross_entropy_of_a_confident_correct_prediction_is_about_zero():
    loss = cross_entropy(Tensor([[1000.0, 0.0, -1000.0]]), [0])

    assert np.isfinite(loss.data)
    assert loss.data >= 0.0
    np.testing.assert_allclose(loss.data, 0.0, atol=1e-12)


def test_cross_entropy_does_not_mutate_targets():
    targets = np.array([2, 0, 1])
    z = Tensor(LOGITS, requires_grad=True)

    cross_entropy(z, targets).backward()

    np.testing.assert_array_equal(targets, [2, 0, 1])
    assert targets.dtype.kind == "i"


def test_cross_entropy_of_untracked_logits_does_not_require_grad():
    assert cross_entropy(Tensor(LOGITS), TARGETS).requires_grad is False


def test_cross_entropy_backward_twice_doubles_the_logit_grad():
    z = Tensor(LOGITS, requires_grad=True)
    loss = cross_entropy(z, TARGETS)

    loss.backward()
    loss.backward()

    expected = 2 * (ref_softmax(LOGITS) - one_hot(TARGETS, 4)) / 3
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


@pytest.mark.parametrize("shape, targets", [((4,), [0, 1, 2, 3]), ((2, 3, 4), [0, 1]), ((), [0])])
def test_cross_entropy_rejects_logits_that_are_not_2d(shape, targets):
    # targets have length shape[0] and valid values, so only the ndim check can fire
    with pytest.raises(ValueError):
        cross_entropy(Tensor(np.zeros(shape)), targets)


@pytest.mark.parametrize("targets", [[0, 1], [0, 1, 2, 0], [[0], [1], [2]]])
def test_cross_entropy_rejects_targets_of_the_wrong_shape(targets):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(LOGITS), targets)


def test_cross_entropy_rejects_float_targets():
    with pytest.raises(TypeError):
        cross_entropy(Tensor(LOGITS), np.array([2.0, 0.0, 1.0]))


@pytest.mark.parametrize("targets", [[0, 4, 1], [0, -1, 1]])
def test_cross_entropy_rejects_out_of_range_targets(targets):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(LOGITS), targets)


def test_cross_entropy_rejects_an_empty_batch():
    with pytest.raises(ValueError):
        cross_entropy(Tensor(np.zeros((0, 3))), np.array([], dtype=np.int64))


def test_failed_cross_entropy_leaves_logits_and_targets_unchanged():
    z = Tensor(LOGITS.copy(), requires_grad=True)
    z.grad = np.full((3, 4), 7.0)
    targets = np.array([0, 9, 1])

    with pytest.raises(ValueError):
        cross_entropy(z, targets)

    np.testing.assert_array_equal(z.data, LOGITS)
    np.testing.assert_array_equal(z.grad, np.full((3, 4), 7.0))
    np.testing.assert_array_equal(targets, [0, 9, 1])

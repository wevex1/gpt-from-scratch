"""Layer 2 tests, step 3: softmax, log_softmax, mse_loss, cross_entropy.

Contract
--------
    from nn.losses import mse_loss, softmax, log_softmax, cross_entropy

All four are functions that return float64 Tensors built so that backward()
works through them. Inputs are never modified: the data of a Tensor argument
(and a targets array) is the same after the call and after backward().

softmax(logits, axis=-1) and log_softmax(logits, axis=-1)
  - logits is a Tensor or anything Tensor accepts (list, int / float32 /
    float64 array) with ndim >= 1. axis is an int, negatives allowed.
  - softmax: entries in [0, 1] that sum to 1 along axis. log_softmax equals
    log(softmax) mathematically. Output shape equals the input shape.
  - Both are invariant to adding a constant along axis, and stay finite and
    correct when logits are huge: rows like [1000, 1001, 999] and
    [-1000, -1002, -999] in the same input, and log_softmax where softmax
    underflows to 0 ([0, -1000] gives [0, -1000] up to float tolerance).
    Gradients stay finite and correct there too.
  - An axis of size 1 gives softmax 1 (log_softmax 0). A zero-size input
    whose reduced axis is not empty, e.g. shape (0, 4) with axis=-1, gives an
    empty output of the same shape.
  - The output requires grad exactly when logits is a Tensor that does.
  - Errors: 0-d logits, or an axis out of range for logits.ndim, raise
    ValueError. logits = None raises TypeError.

mse_loss(pred, target)
  - pred and target are Tensors or anything Tensor accepts. Returns a 0-d
    Tensor equal to mean((pred - target)**2) over ALL elements.
  - target is always a constant: it never receives a gradient, even when it
    is a Tensor with requires_grad=True. The result requires grad exactly
    when pred is a Tensor that does.
  - Errors: pred.shape != target.shape raises ValueError, broadcastable
    shapes included (this rules out the silent (N, 1) vs (N,) broadcast to
    (N, N)). Zero-size inputs raise ValueError. pred or target = None raises
    TypeError. 0-d inputs are fine.

cross_entropy(logits, targets)
  - logits: a Tensor or anything Tensor accepts, of shape (N, C).
    targets: integer class indices of shape (N,), as a list of ints or an
    integer ndarray (any signed integer dtype).
  - Returns a 0-d Tensor = mean over i of -log_softmax(logits)[i, targets[i]].
  - Gradient wrt logits: (softmax(logits) - one_hot(targets)) / N.
  - Stable: logits of magnitude 1000 give a finite, correct loss and
    gradient; a very confident correct prediction gives a loss of 0 (not nan,
    not negative), a very wrong one gives about the logit margin.
  - The result requires grad exactly when logits is a Tensor that does.
    targets are never tracked.
  - Errors: logits.ndim != 2 -> ValueError; targets.shape != (N,) ->
    ValueError; targets that are not integers (floats, even whole-valued
    ones) or None -> TypeError; any target < 0 or >= C -> ValueError; N == 0
    (with an integer targets array of shape (0,)) -> ValueError; logits =
    None -> TypeError.

For finite inputs, neither the forward pass nor backward() emits a
RuntimeWarning (overflow, divide by zero, invalid value). This file turns
every RuntimeWarning into a failure.

A call that raises leaves its inputs' data and grads unchanged. The usual
leaf rules hold through these functions: backward() twice accumulates,
zero_grad() restarts, and a tensor used twice in one graph receives both
contributions.

Expected values come from plain NumPy references evaluated at moderate values
(no stabilising tricks), hand-computed numbers, closed-form gradients and
grad_check. Backward tests weight the output with non-uniform coefficients:
sum(softmax) is the constant 1, so an unweighted check would pass for any
softmax. Data is non-square so a wrong axis or transpose shows, and N != C so
dividing by the wrong count shows.

Not covered by this contract (and not tested): a tuple or None axis,
positional use of axis, bool, unsigned or Tensor targets, an empty Python list
as targets (NumPy reads [] as float), C == 0, nan or inf inputs, which error
wins when two arguments are bad at once, and whether the result shares memory
with its inputs.
"""

import numpy as np
import pytest

from autograd.gradcheck import grad_check
from autograd.tensor import Tensor
from nn.losses import cross_entropy, log_softmax, mse_loss, softmax

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

# ------------------------------------------------------------------ references


def ref_softmax(z, axis=-1):
    """Plain NumPy softmax, only valid at moderate values."""
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def ref_log_softmax(z, axis=-1):
    """Plain NumPy log-softmax, only valid at moderate values."""
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def ref_cross_entropy(z, targets):
    """Plain NumPy cross-entropy, one row at a time."""
    total = 0.0
    for row, t in zip(z, targets):
        total += np.log(np.exp(row).sum()) - row[t]
    return total / len(targets)


def one_hot(targets, num_classes):
    out = np.zeros((len(targets), num_classes))
    for i, t in enumerate(targets):
        out[i, t] = 1.0
    return out


def softmax_weighted_grad(p, c, axis=-1):
    """d/dz of sum(c * softmax(z)), given p = softmax(z)."""
    return p * (c - (c * p).sum(axis=axis, keepdims=True))


def log_softmax_weighted_grad(p, c, axis=-1):
    """d/dz of sum(c * log_softmax(z)), given p = softmax(z)."""
    return c - p * c.sum(axis=axis, keepdims=True)


def coeffs_for(shape):
    """Distinct non-uniform weights for the output, so the upstream grad is not all ones."""
    size = int(np.prod(shape))
    return np.linspace(-1.5, 2.0, size).reshape(shape)


LOGITS = np.array(
    [
        [1.0, -0.5, 2.0, 0.3],
        [-1.2, 0.4, 0.0, 1.5],
        [0.7, 0.7, -2.0, 0.1],
    ]
)  # N = 3, C = 4
TARGETS = np.array([2, 0, 1])

INT_LOGITS = np.array([[1, 0, 2, -1], [0, 3, 1, 1], [2, 2, -1, 0]])  # exact in float32 too

# Rows at very different scales, and a row where softmax underflows to 0.
EXTREME = np.array(
    [
        [1000.0, 1001.0, 999.0, 1000.5],
        [-1000.0, -1002.0, -999.0, -1001.0],
        [0.0, -1000.0, 1000.0, -1000.0],
    ]
)
# Each row minus a hand-picked constant: same softmax, values plain NumPy can handle.
EXTREME_MODERATE = EXTREME - np.array([[1000.0], [-1000.0], [1000.0]])

BOTH = pytest.mark.parametrize(
    "fn, ref",
    [(softmax, ref_softmax), (log_softmax, ref_log_softmax)],
    ids=["softmax", "log_softmax"],
)
EACH = pytest.mark.parametrize("fn", [softmax, log_softmax], ids=["softmax", "log_softmax"])


# ------------------------------------------------------------------ softmax and log_softmax


def test_softmax_and_log_softmax_of_hand_computed_values():
    z = [0.0, np.log(3.0)]

    np.testing.assert_allclose(softmax(Tensor(z)).data, [0.25, 0.75])
    np.testing.assert_allclose(log_softmax(Tensor(z)).data, np.log([0.25, 0.75]))


@BOTH
def test_matches_reference_along_the_last_axis(fn, ref):
    out = fn(Tensor(LOGITS))

    assert isinstance(out, Tensor)
    assert out.shape == (3, 4)
    np.testing.assert_allclose(out.data, ref(LOGITS))


def test_softmax_entries_lie_in_unit_interval_and_sum_to_one():
    z = np.random.default_rng(0).normal(scale=3.0, size=(5, 7))

    p = softmax(Tensor(z)).data

    assert np.all(p >= 0.0)
    assert np.all(p <= 1.0)
    np.testing.assert_allclose(p.sum(axis=-1), np.ones(5))


@BOTH
@pytest.mark.parametrize(
    "z, axis",
    [
        (LOGITS.T, 0),
        (np.random.default_rng(1).normal(size=(2, 3, 4)), 1),
        (np.random.default_rng(2).normal(size=(2, 3, 4)), -2),
        (np.random.default_rng(3).normal(size=(2, 3, 4)), None),
    ],
    ids=["2d-axis0", "3d-axis1", "3d-axis-2", "3d-default"],
)
def test_normalises_along_the_given_axis(fn, ref, z, axis):
    if axis is None:
        out = fn(Tensor(z))
        expected = ref(z, axis=-1)
    else:
        out = fn(Tensor(z), axis=axis)
        expected = ref(z, axis=axis)

    assert out.shape == z.shape
    np.testing.assert_allclose(out.data, expected)


@BOTH
def test_is_stable_for_huge_logits_and_softmax_underflow(fn, ref):
    out = fn(Tensor(EXTREME))

    assert out.shape == (3, 4)
    assert np.all(np.isfinite(out.data))
    np.testing.assert_allclose(out.data, ref(EXTREME_MODERATE), atol=1e-12)


@BOTH
def test_accepts_lists_integer_and_float32_arrays(fn, ref):
    expected = ref(INT_LOGITS.astype(np.float64))

    for data in (INT_LOGITS.tolist(), INT_LOGITS, INT_LOGITS.astype(np.float32)):
        out = fn(data)

        assert isinstance(out, Tensor)
        assert out.shape == (3, 4)
        np.testing.assert_allclose(out.data, expected)


@pytest.mark.parametrize(
    "fn, expected", [(softmax, 1.0), (log_softmax, 0.0)], ids=["softmax", "log_softmax"]
)
def test_an_axis_of_size_one_gives_a_constant_and_a_zero_gradient(fn, expected):
    z = Tensor([[3.0], [-7.0]], requires_grad=True)

    out = fn(z)
    (out * np.array([[2.0], [-1.0]])).sum().backward()

    assert out.shape == (2, 1)
    np.testing.assert_allclose(out.data, [[expected], [expected]])
    np.testing.assert_allclose(z.grad, np.zeros((2, 1)), atol=1e-12)


@EACH
def test_zero_size_input_gives_an_empty_output_and_grad(fn):
    z = Tensor(np.zeros((0, 4)), requires_grad=True)

    out = fn(z)
    out.sum().backward()

    assert out.shape == (0, 4)
    assert z.grad.shape == (0, 4)


@EACH
def test_untracked_input_gives_an_untracked_output(fn):
    assert fn(Tensor(LOGITS)).requires_grad is False


@EACH
@pytest.mark.parametrize(
    "z, axis",
    [(np.array(2.0), -1), (np.ones((2, 3)), 2), (np.ones((2, 3)), -3)],
    ids=["0d", "axis-too-big", "axis-too-negative"],
)
def test_0d_input_or_out_of_range_axis_raises_value_error(fn, z, axis):
    with pytest.raises(ValueError):
        fn(Tensor(z), axis=axis)


# ------------------------------------------------------------------ softmax and log_softmax: grads


@pytest.mark.parametrize(
    "fn, closed_form",
    [(softmax, softmax_weighted_grad), (log_softmax, log_softmax_weighted_grad)],
    ids=["softmax", "log_softmax"],
)
@pytest.mark.parametrize(
    "z, p",
    [(LOGITS, ref_softmax(LOGITS)), (EXTREME, ref_softmax(EXTREME_MODERATE))],
    ids=["moderate", "extreme"],
)
def test_gradient_matches_closed_form(fn, closed_form, z, p):
    x = Tensor(z, requires_grad=True)
    c = coeffs_for((3, 4))

    (fn(x) * c).sum().backward()

    assert x.grad.shape == (3, 4)
    assert np.all(np.isfinite(x.grad))
    np.testing.assert_allclose(x.grad, closed_form(p, c), atol=1e-12)


@EACH
def test_passes_grad_check_along_other_axes(fn):
    z2 = Tensor(np.random.default_rng(4).normal(size=(3, 4)))
    z3 = Tensor(np.random.default_rng(5).normal(size=(2, 3, 4)))
    c2 = coeffs_for((3, 4))
    c3 = coeffs_for((2, 3, 4))

    assert grad_check(lambda t: (fn(t, axis=0) * c2).sum(), [z2])
    assert grad_check(lambda t: (fn(t, axis=1) * c3).sum(), [z3])


# ------------------------------------------------------------------ mse_loss


def test_mse_value_and_gradient_on_hand_computed_values():
    pred = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    target = np.array([[0.0, 2.0, 1.0], [4.0, 8.0, 6.0]])

    loss = mse_loss(pred, target)
    loss.backward()

    # errors 1, 0, 2, 0, -3, 0: loss = 14 / 6, grad = 2 * error / 6
    assert isinstance(loss, Tensor)
    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, 14.0 / 6.0)
    assert pred.grad.shape == (2, 3)
    np.testing.assert_allclose(pred.grad, [[1 / 3, 0.0, 2 / 3], [0.0, -1.0, 0.0]])


def test_mse_passes_grad_check():
    rng = np.random.default_rng(6)
    pred = Tensor(rng.normal(size=(4, 3)))
    target = rng.normal(size=(4, 3))

    assert grad_check(lambda p: mse_loss(p, target), [pred])


def test_mse_of_0d_inputs():
    pred = Tensor(3.0, requires_grad=True)

    loss = mse_loss(pred, 1.0)
    loss.backward()

    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, 4.0)
    np.testing.assert_allclose(pred.grad, 4.0)


def test_mse_accepts_lists_integer_float32_arrays_and_tensors():
    # (1.5 - 1)**2 = 0.25 and (2 - 3)**2 = 1, all exact in float32
    pairs = [
        ([1.5, 2.0], [1, 3]),
        (np.array([1.5, 2.0], dtype=np.float32), np.array([1, 3])),
        (Tensor([1.5, 2.0]), np.array([1.0, 3.0], dtype=np.float32)),
        (np.array([1.5, 2.0]), Tensor([1.0, 3.0])),
    ]

    for pred, target in pairs:
        loss = mse_loss(pred, target)

        assert isinstance(loss, Tensor)
        assert loss.shape == ()
        np.testing.assert_allclose(loss.data, 0.625)


def test_mse_target_is_a_constant_even_when_tracked():
    pred = Tensor([1.0, 2.0], requires_grad=True)
    target = Tensor([0.0, 4.0], requires_grad=True)

    mse_loss(pred, target).backward()
    untracked_pred_loss = mse_loss(Tensor([1.0, 2.0]), target)

    assert target.grad is None
    np.testing.assert_allclose(pred.grad, [1.0, -2.0])
    assert untracked_pred_loss.requires_grad is False


@pytest.mark.parametrize(
    "pred_shape, target_shape",
    [((4, 1), (4,)), ((3,), (1,)), ((2, 3), (3,)), ((), (1,))],
    ids=["column-vs-flat", "3-vs-1", "2d-vs-row", "0d-vs-1"],
)
def test_mse_rejects_different_shapes(pred_shape, target_shape):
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


# ------------------------------------------------------------------ cross_entropy


def test_cross_entropy_matches_reference():
    loss = cross_entropy(Tensor(LOGITS), TARGETS)

    assert isinstance(loss, Tensor)
    assert loss.shape == ()
    np.testing.assert_allclose(loss.data, ref_cross_entropy(LOGITS, TARGETS))


def test_cross_entropy_of_uniform_logits_is_log_c():
    loss = cross_entropy(Tensor(np.zeros((2, 5))), [1, 4])

    np.testing.assert_allclose(loss.data, np.log(5.0))


def test_cross_entropy_gradient_is_softmax_minus_one_hot_over_n():
    z = Tensor(LOGITS, requires_grad=True)

    cross_entropy(z, TARGETS).backward()

    expected = (ref_softmax(LOGITS) - one_hot(TARGETS, 4)) / 3
    assert z.grad.shape == (3, 4)
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


def test_cross_entropy_passes_grad_check():
    z = Tensor(np.random.default_rng(7).normal(size=(5, 3)))
    targets = np.array([0, 2, 2, 1, 0])

    assert grad_check(lambda t: cross_entropy(t, targets), [z])


def test_cross_entropy_with_a_batch_of_one():
    z = Tensor([[2.0, 0.0, -1.0]], requires_grad=True)

    loss = cross_entropy(z, [2])
    loss.backward()

    np.testing.assert_allclose(loss.data, ref_cross_entropy(z.data, [2]))
    np.testing.assert_allclose(z.grad, ref_softmax(z.data) - one_hot([2], 3))


def test_cross_entropy_with_a_single_class_is_zero_with_zero_gradient():
    z = Tensor([[3.0], [-2.0]], requires_grad=True)

    loss = cross_entropy(z, [0, 0])
    loss.backward()

    np.testing.assert_allclose(loss.data, 0.0, atol=1e-12)
    np.testing.assert_allclose(z.grad, np.zeros((2, 1)), atol=1e-12)


def test_cross_entropy_is_stable_for_huge_logits():
    z = Tensor(EXTREME, requires_grad=True)
    targets = [1, 2, 1]

    loss = cross_entropy(z, targets)
    loss.backward()

    expected_grad = (ref_softmax(EXTREME_MODERATE) - one_hot(targets, 4)) / 3
    assert np.isfinite(loss.data)
    np.testing.assert_allclose(loss.data, ref_cross_entropy(EXTREME_MODERATE, targets))
    assert np.all(np.isfinite(z.grad))
    np.testing.assert_allclose(z.grad, expected_grad, atol=1e-12)


def test_cross_entropy_of_confident_right_and_very_wrong_predictions():
    right = Tensor([[1000.0, 0.0, -1000.0]], requires_grad=True)
    wrong = Tensor([[0.0, 1000.0]], requires_grad=True)

    right_loss = cross_entropy(right, [0])
    wrong_loss = cross_entropy(wrong, [0])
    right_loss.backward()
    wrong_loss.backward()

    assert right_loss.data >= 0.0
    np.testing.assert_allclose(right_loss.data, 0.0, atol=1e-12)
    np.testing.assert_allclose(right.grad, [[0.0, 0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(wrong_loss.data, 1000.0)
    np.testing.assert_allclose(wrong.grad, [[-1.0, 1.0]], atol=1e-12)


def test_cross_entropy_accepts_array_like_logits_and_integer_targets():
    expected = ref_cross_entropy(INT_LOGITS.astype(np.float64), TARGETS)
    logits_options = (INT_LOGITS.tolist(), INT_LOGITS, INT_LOGITS.astype(np.float32))
    target_options = (TARGETS.tolist(), TARGETS.astype(np.int32), TARGETS.astype(np.int64))

    for logits in logits_options:
        for targets in target_options:
            loss = cross_entropy(logits, targets)

            assert loss.shape == ()
            np.testing.assert_allclose(loss.data, expected)


def test_cross_entropy_of_untracked_logits_does_not_require_grad():
    assert cross_entropy(Tensor(LOGITS), TARGETS).requires_grad is False


def test_logits_used_by_two_losses_receive_both_gradients():
    z = Tensor(LOGITS, requires_grad=True)
    target = coeffs_for((3, 4))

    (cross_entropy(z, TARGETS) + mse_loss(z, target)).backward()

    expected = (ref_softmax(LOGITS) - one_hot(TARGETS, 4)) / 3 + 2 * (LOGITS - target) / 12
    np.testing.assert_allclose(z.grad, expected, atol=1e-12)


@pytest.mark.parametrize(
    "shape, targets",
    [((4,), [0, 1, 2, 3]), ((2, 3, 4), [0, 1]), ((), [0])],
    ids=["1d", "3d", "0d"],
)
def test_cross_entropy_rejects_logits_that_are_not_2d(shape, targets):
    # targets are valid class indices with as many entries as the leading dim, if any
    with pytest.raises(ValueError):
        cross_entropy(Tensor(np.zeros(shape)), targets)


@pytest.mark.parametrize(
    "targets",
    [[0, 1], [0, 1, 2, 0], [[0], [1], [2]], 1],
    ids=["too-short", "too-long", "column", "scalar"],
)
def test_cross_entropy_rejects_targets_of_the_wrong_shape(targets):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(LOGITS), targets)


@pytest.mark.parametrize(
    "targets", [np.array([2.0, 0.0, 1.0]), [2.0, 0.0, 1.0]], ids=["array", "list"]
)
def test_cross_entropy_rejects_float_targets(targets):
    with pytest.raises(TypeError):
        cross_entropy(Tensor(LOGITS), targets)


@pytest.mark.parametrize("targets", [[0, 4, 1], [0, -1, 1]], ids=["equal-to-c", "negative"])
def test_cross_entropy_rejects_out_of_range_targets(targets):
    with pytest.raises(ValueError):
        cross_entropy(Tensor(LOGITS), targets)


def test_cross_entropy_rejects_an_empty_batch():
    with pytest.raises(ValueError):
        cross_entropy(Tensor(np.zeros((0, 3))), np.array([], dtype=np.int64))


def test_failed_cross_entropy_leaves_logits_and_targets_unchanged():
    z = Tensor(LOGITS, requires_grad=True)
    z.grad = np.full((3, 4), 7.0)
    targets = np.array([0, 9, 1])

    with pytest.raises(ValueError):
        cross_entropy(z, targets)

    np.testing.assert_array_equal(z.data, LOGITS)
    np.testing.assert_array_equal(z.grad, np.full((3, 4), 7.0))
    np.testing.assert_array_equal(targets, [0, 9, 1])


# ------------------------------------------------------------------ all four


@pytest.mark.parametrize(
    "call",
    [
        lambda: softmax(None),
        lambda: log_softmax(None),
        lambda: mse_loss(None, [1.0]),
        lambda: mse_loss(Tensor([1.0]), None),
        lambda: cross_entropy(None, [0]),
        lambda: cross_entropy(Tensor(LOGITS), None),
    ],
    ids=["softmax", "log_softmax", "mse-pred", "mse-target", "ce-logits", "ce-targets"],
)
def test_none_input_raises_type_error(call):
    with pytest.raises(TypeError):
        call()


C34 = coeffs_for((3, 4))
P34 = ref_softmax(LOGITS)

# (scalar loss of z = Tensor(LOGITS), its closed-form gradient wrt z)
LOSS_CASES = pytest.mark.parametrize(
    "make_loss, single_grad",
    [
        (lambda z: (softmax(z) * C34).sum(), softmax_weighted_grad(P34, C34)),
        (lambda z: (log_softmax(z) * C34).sum(), log_softmax_weighted_grad(P34, C34)),
        (lambda z: mse_loss(z, C34), 2 * (LOGITS - C34) / 12),
        (lambda z: cross_entropy(z, TARGETS), (P34 - one_hot(TARGETS, 4)) / 3),
    ],
    ids=["softmax", "log_softmax", "mse_loss", "cross_entropy"],
)


@LOSS_CASES
def test_backward_twice_accumulates_and_zero_grad_restarts(make_loss, single_grad):
    z = Tensor(LOGITS, requires_grad=True)
    loss = make_loss(z)

    loss.backward()
    loss.backward()
    np.testing.assert_allclose(z.grad, 2 * single_grad, atol=1e-12)

    loss.zero_grad()
    assert z.grad is None
    loss.backward()
    np.testing.assert_allclose(z.grad, single_grad, atol=1e-12)


@LOSS_CASES
def test_inputs_are_not_modified_by_forward_or_backward(make_loss, single_grad):
    targets_before = TARGETS.copy()
    z = Tensor(LOGITS, requires_grad=True)

    make_loss(z).backward()

    np.testing.assert_array_equal(z.data, LOGITS)
    np.testing.assert_array_equal(TARGETS, targets_before)

"""Layer 1 tests, step 1: construction, basic arithmetic, simple backward.

Contract: Tensor wraps float64 data (None, str and Tensor input raise TypeError).
requires_grad defaults to False, and a result requires grad when any operand
does. + - * / ** and unary minus, with numbers or numpy objects on either side,
return new Tensors and never mutate their inputs. backward() on a scalar fills
.grad on every tracked leaf.

Decisions added after the test audit
------------------------------------
- Constants stay untracked: a Python number or a plain Tensor with
  requires_grad=False never gets a grad, and combining such operands gives a
  result with requires_grad False.
- backward() on a graph that was already back-propagated adds ONE MORE full
  gradient to every tracked leaf (the same as rebuilding the graph and calling
  backward again). Gradients of intermediate nodes are not carried over from the
  previous call, so a second call never over-counts.
- zero_grad() called on any node clears every node reachable through _prev.
  "Cleared" means grad is None or all zeros; both are accepted.
- backward() must not depend on Python's recursion limit: a chain of 1500 ops
  has to work.
- A NumPy array or NumPy scalar on the LEFT of + - * / produces a Tensor, not
  an ndarray, so the graph is not lost.
- Tensor(array) copies its input, and no op result shares memory with an input.
"""

import numpy as np
import pytest

from autograd.tensor import Tensor


def is_cleared(grad):
    """A cleared gradient is None or all zeros."""
    return grad is None or not np.any(grad)


# ---------------------------------------------------------------- construction


def test_stores_data_as_float64_ndarray_from_list():
    t = Tensor([[1, 2], [3, 4]])
    assert isinstance(t.data, np.ndarray)
    assert t.data.dtype == np.float64
    np.testing.assert_array_equal(t.data, [[1.0, 2.0], [3.0, 4.0]])


def test_accepts_python_scalar():
    t = Tensor(3)
    assert t.data.dtype == np.float64
    assert t.shape == ()
    assert t.ndim == 0


def test_accepts_ndarray():
    t = Tensor(np.zeros((2, 3), dtype=np.float32))
    assert t.data.dtype == np.float64
    assert t.shape == (2, 3)
    assert t.ndim == 2


def test_defaults():
    t = Tensor([1.0])
    assert t.requires_grad is False
    assert t.grad is None


def test_requires_grad_flag_is_stored():
    assert Tensor([1.0], requires_grad=True).requires_grad is True


# ---------------------------------------------------------------- forward ops

A = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]])
B = np.array([[0.5, 2.0, -1.0], [3.0, -4.0, 2.0]])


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
def test_binary_forward_matches_numpy(op):
    out = op(Tensor(A), Tensor(B))
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, op(A, B))


def test_neg_forward():
    np.testing.assert_allclose((-Tensor(A)).data, -A)


def test_scalar_on_either_side():
    t = Tensor(A)
    np.testing.assert_allclose((t + 2).data, A + 2)
    np.testing.assert_allclose((2 + t).data, 2 + A)
    np.testing.assert_allclose((t - 2).data, A - 2)
    np.testing.assert_allclose((2 - t).data, 2 - A)
    np.testing.assert_allclose((t * 3).data, A * 3)
    np.testing.assert_allclose((3 * t).data, 3 * A)
    np.testing.assert_allclose((t / 2).data, A / 2)
    np.testing.assert_allclose((2 / Tensor(B)).data, 2 / B)


def test_broadcast_forward():
    row = np.array([10.0, 20.0, 30.0])
    out = Tensor(A) + Tensor(row)
    np.testing.assert_allclose(out.data, A + row)


def test_ops_do_not_mutate_inputs():
    a, b = Tensor(A.copy()), Tensor(B.copy())
    _ = a + b
    _ = a * b
    _ = -a
    np.testing.assert_array_equal(a.data, A)
    np.testing.assert_array_equal(b.data, B)


# ------------------------------------------------------------ requires_grad flow


def test_result_requires_grad_if_any_input_does():
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([2.0])
    assert (a + b).requires_grad is True
    assert (b * a).requires_grad is True


def test_result_does_not_require_grad_if_no_input_does():
    assert (Tensor([1.0]) + Tensor([2.0])).requires_grad is False


# ------------------------------------------------------------------ backward


def test_backward_on_non_scalar_raises():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError):
        (x * 2).backward()


def test_backward_add():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a + b).backward()
    assert a.grad == pytest.approx(1.0)
    assert b.grad == pytest.approx(1.0)


def test_backward_mul():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a * b).backward()
    assert a.grad == pytest.approx(3.0)
    assert b.grad == pytest.approx(2.0)


def test_backward_sub_and_neg():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a - b).backward()
    assert a.grad == pytest.approx(1.0)
    assert b.grad == pytest.approx(-1.0)

    c = Tensor(5.0, requires_grad=True)
    (-c).backward()
    assert c.grad == pytest.approx(-1.0)


def test_backward_div():
    a = Tensor(6.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a / b).backward()
    assert a.grad == pytest.approx(1.0 / 3.0)
    assert b.grad == pytest.approx(-6.0 / 9.0)


def test_grad_has_same_shape_as_data():
    # A 0-d tensor reduced to itself: the gradient keeps shape ().
    x = Tensor(4.0, requires_grad=True)
    y = x * x
    y.backward()
    assert isinstance(x.grad, np.ndarray)
    assert x.grad.shape == x.data.shape


def test_vector_grad_has_data_shape_and_the_right_values():
    # L = sum(x**3 * w)  ->  dL/dx = 3 x^2 w, one different value per element.
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    w = Tensor([1.0, 10.0, 100.0])
    ((x**3) * w).sum().backward()
    assert x.grad.shape == (3,)
    np.testing.assert_allclose(x.grad, [3.0, 120.0, 2700.0])


def test_reused_node_accumulates():
    # y = x*x + x  ->  dy/dx = 2x + 1
    x = Tensor(3.0, requires_grad=True)
    y = x * x + x
    y.backward()
    assert x.grad == pytest.approx(7.0)


def test_chain_rule():
    # f = ((a * b) + a) * b  = a*b^2 + a*b
    # df/da = b^2 + b ; df/db = 2ab + a
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    f = ((a * b) + a) * b
    f.backward()
    assert a.grad == pytest.approx(12.0)
    assert b.grad == pytest.approx(14.0)


def test_grads_accumulate_across_backward_calls_until_zero_grad():
    x = Tensor(2.0, requires_grad=True)
    (x * 3).backward()
    (x * 3).backward()
    assert x.grad == pytest.approx(6.0)
    x.zero_grad()
    assert is_cleared(x.grad)
    (x * 3).backward()
    assert x.grad == pytest.approx(3.0)


def test_leaf_without_requires_grad_gets_no_grad():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0)
    (a * b).backward()
    assert a.grad == pytest.approx(3.0)
    assert b.grad is None


def test_scalar_operand_backward():
    x = Tensor(4.0, requires_grad=True)
    (2 * x + 1).backward()
    assert x.grad == pytest.approx(2.0)
    y = Tensor(4.0, requires_grad=True)
    (1 / y).backward()
    assert y.grad == pytest.approx(-1.0 / 16.0)


# ------------------------------------------------------------------------ pow
# Contract: Tensor ** k where k is a Python int or float constant (not a
# Tensor). The exponent receives no gradient.
# d(x**k)/dx = k * x**(k - 1), multiplied by the upstream gradient.


def test_pow_forward_integer_exponent():
    out = Tensor([[1.0, -2.0], [3.0, 4.0]]) ** 2
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, [[1.0, 4.0], [9.0, 16.0]])


def test_pow_forward_fractional_and_negative_exponent():
    x = Tensor([4.0, 9.0])
    np.testing.assert_allclose((x**0.5).data, [2.0, 3.0])
    np.testing.assert_allclose((x**-1).data, [0.25, 1.0 / 9.0])


def test_pow_does_not_mutate_input():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    _ = x**3
    np.testing.assert_array_equal(x.data, [1.0, 2.0, 3.0])


def test_pow_requires_grad_propagation():
    assert (Tensor(2.0, requires_grad=True) ** 2).requires_grad is True
    assert (Tensor(2.0) ** 2).requires_grad is False


def test_pow_records_parent():
    x = Tensor(2.0, requires_grad=True)
    out = x**2
    # x must be a parent. Extra constant parents are allowed.
    assert x in out._prev


def test_backward_pow_square():
    x = Tensor(3.0, requires_grad=True)
    (x**2).backward()
    assert x.grad == pytest.approx(6.0)


@pytest.mark.parametrize("x0, k", [(2.0, 3), (4.0, 0.5), (2.0, -1), (5.0, 0)])
def test_backward_pow_matches_formula(x0, k):
    x = Tensor(x0, requires_grad=True)
    (x**k).backward()
    assert x.grad == pytest.approx(k * x0 ** (k - 1))


def test_backward_pow_uses_upstream_gradient():
    # f = 3 * x**2  ->  df/dx = 6x
    x = Tensor(2.0, requires_grad=True)
    (3 * (x**2)).backward()
    assert x.grad == pytest.approx(12.0)


def test_backward_pow_in_chain():
    # f = (x**2 + x) * x**3 = x^5 + x^4  ->  df/dx = 5x^4 + 4x^3
    x = Tensor(2.0, requires_grad=True)
    f = ((x**2) + x) * (x**3)
    f.backward()
    assert x.grad == pytest.approx(5 * 16 + 4 * 8)


def test_backward_pow_several_scalar_inputs():
    # Reduce by hand with scalar Tensors so this test does not depend on sum().
    xs = [Tensor(v, requires_grad=True) for v in (1.0, 2.0, 3.0)]
    total = (xs[0] ** 2) + (xs[1] ** 2) + (xs[2] ** 2)
    total.backward()
    assert [x.grad for x in xs] == pytest.approx([2.0, 4.0, 6.0])


# ----------------------------------------------- graph structure (audit additions)
# Every earlier multi-path test shares only LEAVES, so a wrong visiting order
# (preorder DFS, BFS) or a missing visited set passed unnoticed. These share an
# INTERMEDIATE node, which is the case that exposes those bugs.


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda h: h * h + h, 26.0),  # y = 4x^2 + 2x at x = 3 -> 8x + 2 = 26
        (lambda h: h + h * 3, 8.0),  # y = 4h = 8x            -> 8
        (lambda h: h * h * h, 216.0),  # y = 8x^3               -> 24x^2 = 216
        (lambda h: (h + h) * (h + 1), 52.0),  # 2h(h+1) = 8x^2+4x -> 16x+4 = 52
    ],
    ids=["square-plus-self", "short-path-first", "cube", "pair-of-sums"],
)
def test_shared_intermediate_node(build, expected):
    x = Tensor(3.0, requires_grad=True)
    build(x * 2).backward()
    assert x.grad == pytest.approx(expected)


def test_diamond_graph():
    # a -> b = a*2 and c = a*3 -> y = b*c = 6a^2 -> dy/da = 12a
    a = Tensor(2.0, requires_grad=True)
    b = a * 2
    c = a * 3
    (b * c).backward()
    assert a.grad == pytest.approx(24.0)


def test_node_used_far_apart_in_the_graph():
    # h is used at depth 1 and again after a long detour through other ops.
    x = Tensor(2.0, requires_grad=True)
    h = x * 3
    detour = ((h + 1) * 2 - 1) * 2
    (detour + h).backward()
    # detour = 4h + 2, so y = 5h + 2 -> dy/dx = 15
    assert x.grad == pytest.approx(15.0)


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda x: x * x, 6.0),
        (lambda x: x - x, 0.0),
        (lambda x: x / x, 0.0),
        (lambda x: x + x, 2.0),
    ],
    ids=["mul", "sub", "div", "add"],
)
def test_same_tensor_on_both_sides(build, expected):
    x = Tensor(3.0, requires_grad=True)
    build(x).backward()
    assert x.grad == pytest.approx(expected)


# ------------------------------------------------- repeated backward and zero_grad


def test_backward_twice_on_the_same_graph_adds_one_more_gradient():
    x = Tensor(2.0, requires_grad=True)
    y = (x * 2) * 3
    y.backward()
    assert x.grad == pytest.approx(6.0)
    y.backward()
    assert x.grad == pytest.approx(12.0)


def test_backward_three_times_on_a_graph_with_a_shared_node():
    x = Tensor(3.0, requires_grad=True)
    h = x * 2
    y = h * h + h  # dy/dx = 26
    for call in (1, 2, 3):
        y.backward()
        assert x.grad == pytest.approx(26.0 * call)


def test_zero_grad_from_the_root_clears_the_whole_graph():
    x = Tensor(2.0, requires_grad=True)
    h = x * 2
    y = h * 3
    y.backward()
    y.zero_grad()
    assert is_cleared(x.grad)
    assert is_cleared(h.grad)
    assert is_cleared(y.grad)
    y.backward()
    assert x.grad == pytest.approx(6.0)


def test_zero_grad_reaches_a_leaf_on_the_second_branch():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    y = (a * 2) + (b * 3)
    y.backward()
    y.zero_grad()
    assert is_cleared(a.grad)
    assert is_cleared(b.grad)


def test_deep_chain_does_not_hit_the_recursion_limit():
    x = Tensor(2.0, requires_grad=True)
    y = x
    for _ in range(1500):
        y = y + 1
    y.backward()
    assert x.grad == pytest.approx(1.0)


def test_zero_grad_on_a_deep_chain_does_not_hit_the_recursion_limit():
    x = Tensor(2.0, requires_grad=True)
    y = x
    for _ in range(1500):
        y = y + 1
    y.backward()
    y.zero_grad()
    assert is_cleared(x.grad)
    assert is_cleared(y.grad)


def test_backward_after_zero_grad_on_a_deep_chain_starts_fresh():
    x = Tensor(2.0, requires_grad=True)
    y = x
    for _ in range(1500):
        y = y * 1.0
    y.backward()
    y.zero_grad()
    y.backward()
    assert x.grad == pytest.approx(1.0)


# ------------------------------------------------------ reflected operator backward


def test_reflected_add_backward():
    x = Tensor(4.0, requires_grad=True)
    (1 + x).backward()
    assert x.grad == pytest.approx(1.0)


def test_reflected_sub_backward():
    x = Tensor(4.0, requires_grad=True)
    (2 - x).backward()
    assert x.grad == pytest.approx(-1.0)


def test_reflected_sub_backward_with_non_unit_upstream():
    # y = 5 * (2 - x) -> dy/dx = -5. Catches a missing or swapped sign when the
    # upstream gradient is not 1.
    x = Tensor(4.0, requires_grad=True)
    (5 * (2 - x)).backward()
    assert x.grad == pytest.approx(-5.0)


def test_reflected_truediv_backward_with_non_unit_upstream():
    # y = 3 * (6 / x) at x = 2 -> dy/dx = -18 / x^2 = -4.5
    x = Tensor(2.0, requires_grad=True)
    (3 * (6 / x)).backward()
    assert x.grad == pytest.approx(-4.5)


# --------------------------------------- requires_grad through the right operand


@pytest.mark.parametrize(
    "op, expected",
    [
        (lambda c, x: c - x, -1.0),
        (lambda c, x: c / x, -1.5),  # -c / x^2 = -6 / 4
        (lambda c, x: c * x, 6.0),
        (lambda c, x: c + x, 1.0),
        (lambda c, x: -x, -1.0),
    ],
    ids=["sub", "div", "mul", "add", "neg"],
)
def test_grad_flows_through_an_untracked_left_operand(op, expected):
    # The extra "* 1" makes the op a non-root node, so its requires_grad flag
    # decides whether backward visits it.
    c, x = Tensor(6.0), Tensor(2.0, requires_grad=True)
    (op(c, x) * 1).backward()
    assert x.grad == pytest.approx(expected)


@pytest.mark.parametrize(
    "op",
    [
        lambda c, x: x + c,
        lambda c, x: x - c,
        lambda c, x: x * c,
        lambda c, x: x / c,
        lambda c, x: c - x,
        lambda c, x: c / x,
    ],
    ids=["x+c", "x-c", "x*c", "x/c", "c-x", "c/x"],
)
def test_constant_operand_is_never_given_a_grad(op):
    c, x = Tensor(5.0), Tensor(2.0, requires_grad=True)
    op(c, x).backward()
    assert c.grad is None
    assert x.grad is not None


def test_python_numbers_stay_untracked():
    assert (Tensor(1.0) + 2).requires_grad is False
    assert (2 - Tensor(1.0)).requires_grad is False
    assert (Tensor(1.0) / 2).requires_grad is False
    assert (2 / Tensor(1.0)).requires_grad is False


# ----------------------------------------------------------- copying and aliasing


def test_construction_copies_a_float64_input_array():
    arr = np.array([1.0, 2.0])
    t = Tensor(arr)
    arr[0] = 99.0
    np.testing.assert_array_equal(t.data, [1.0, 2.0])


@pytest.mark.parametrize(
    "op",
    [
        lambda x: x + 0,
        lambda x: x * 1,
        lambda x: x - 0,
        lambda x: x / 1,
        lambda x: x**1,
        lambda x: -(-x),
    ],
    ids=["add0", "mul1", "sub0", "div1", "pow1", "neg-neg"],
)
def test_result_does_not_share_memory_with_the_input(op):
    x = Tensor([1.0, 2.0])
    out = op(x)
    out.data[0] = 99.0
    np.testing.assert_array_equal(x.data, [1.0, 2.0])


# ---------------------------------------------------- NumPy objects on the left


@pytest.mark.parametrize(
    "op",
    [
        lambda left, a: left + a,
        lambda left, a: left - a,
        lambda left, a: left * a,
        lambda left, a: left / a,
    ],
    ids=["add", "sub", "mul", "div"],
)
@pytest.mark.parametrize(
    "left",
    [np.array([1.0, 2.0, 3.0, 4.0]), np.float64(2.0)],
    ids=["ndarray", "numpy-scalar"],
)
def test_numpy_object_on_the_left_gives_a_tensor(op, left):
    a = Tensor(np.full((3, 4), 2.0), requires_grad=True)
    out = op(left, a)
    assert isinstance(out, Tensor)
    assert out.requires_grad is True
    np.testing.assert_allclose(out.data, op(left, a.data))


def test_numpy_array_on_the_left_keeps_the_graph():
    row = np.array([1.0, 2.0, 3.0, 4.0])
    a = Tensor(np.arange(1.0, 13.0).reshape(3, 4), requires_grad=True)
    (row * a).sum().backward()
    np.testing.assert_allclose(a.grad, np.broadcast_to(row, (3, 4)))


def test_numpy_array_on_the_left_of_sub_keeps_the_graph():
    row = np.array([1.0, 2.0, 3.0, 4.0])
    a = Tensor(np.arange(1.0, 13.0).reshape(3, 4), requires_grad=True)
    (row - a).sum().backward()
    np.testing.assert_allclose(a.grad, -np.ones((3, 4)))


# ------------------------------------------------ grad bugs (Layer 1 review)
# Written from the contract at the top of this file. They are expected to FAIL
# until the grad-handling bugs in Tensor.backward / _build_order are fixed.


@pytest.mark.parametrize(
    "make_constant",
    [
        lambda a: a * 3,
        lambda a: a + 3,
        lambda a: a - 3,
        lambda a: a / 3,
        lambda a: a**2,
        lambda a: -a,
    ],
    ids=["mul", "add", "sub", "div", "pow", "neg"],
)
def test_constant_non_leaf_node_never_gets_a_grad(make_constant):
    # c is built from untracked operands only, so it is a non-leaf constant.
    # Contract: untracked nodes never get a grad, leaf or not.
    a = Tensor(2.0)
    c = make_constant(a)
    x = Tensor(1.0, requires_grad=True)
    (c * x).backward()
    assert c.requires_grad is False
    assert c.grad is None
    assert a.grad is None
    assert x.grad == pytest.approx(c.data)


def test_untracked_root_never_gets_a_grad():
    # Whatever backward() does for such a root (raise or do nothing), it must
    # not invent a gradient for a graph that has nothing to differentiate.
    c = Tensor(2.0) * Tensor(3.0)
    try:
        c.backward()
    except RuntimeError:
        pass
    assert c.grad is None


def test_backward_on_an_untracked_leaf_never_gets_a_grad():
    t = Tensor(3.0)
    try:
        t.backward()
    except RuntimeError:
        pass
    assert t.grad is None


# DESIGN DECISION (flip these two if you decide otherwise): backward() on a
# root that does not require grad is a usage error and raises RuntimeError,
# as in PyTorch, instead of silently doing nothing.
def test_backward_on_an_untracked_root_raises():
    c = Tensor(2.0) * Tensor(3.0)
    with pytest.raises(RuntimeError):
        c.backward()


def test_backward_on_an_untracked_leaf_raises():
    with pytest.raises(RuntimeError):
        Tensor(3.0).backward()


def test_backward_on_a_tracked_leaf_root_accumulates_like_any_other_leaf():
    # Contract: a second backward() adds ONE MORE full gradient to every
    # tracked leaf. A leaf that is itself the root must not be the exception.
    x = Tensor(2.0, requires_grad=True)
    x.backward()
    assert x.grad == pytest.approx(1.0)
    x.backward()
    assert x.grad == pytest.approx(2.0)


@pytest.mark.parametrize("x0, k, expected", [(0.0, 0, 0.0), (0.0, 1, 1.0), (0.0, 2, 0.0)])
def test_backward_pow_at_zero_base_is_finite(x0, k, expected):
    # d/dx x**0 is 0 everywhere. The naive k * x**(k-1) is 0 * inf = nan at x=0.
    x = Tensor(x0, requires_grad=True)
    (x**k).backward()
    assert np.isfinite(x.grad)
    assert x.grad == pytest.approx(expected)


# ------------------------------------------- coverage gaps (Layer 1 review)
# Contract-backed tests for behaviour the first audit never exercised. Unless
# marked DESIGN DECISION they should pass on the current code.

# --- zero_grad on graphs where a node is reachable twice (tensor.py line 70)


def test_zero_grad_on_a_diamond_graph_clears_every_node():
    x = Tensor(2.0, requires_grad=True)
    h = x * 2
    y = h * h + h
    y.backward()
    assert x.grad is not None and np.any(x.grad)  # really filled first
    assert h.grad is not None and np.any(h.grad)
    y.zero_grad()
    for node in (x, h, y):
        assert is_cleared(node.grad)


def test_zero_grad_when_the_same_tensor_is_both_operands():
    x = Tensor(3.0, requires_grad=True)
    y = x * x  # _prev holds x twice
    y.backward()
    assert x.grad == pytest.approx(6.0)
    y.zero_grad()
    assert is_cleared(x.grad)
    y.backward()
    assert x.grad == pytest.approx(6.0)  # a single gradient again


def test_repeated_doubling_stays_linear_in_backward_and_zero_grad():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(40):
        y = y + y  # 2**40 paths, 40 nodes
    y.backward()
    assert x.grad == pytest.approx(2.0**40)
    y.zero_grad()
    assert is_cleared(x.grad)


def test_zero_grad_clears_grads_that_backward_really_filled():
    x = Tensor(2.0, requires_grad=True)
    y = x
    for _ in range(5):
        y = y * 2
    y.backward()
    assert x.grad == pytest.approx(32.0)  # populated, not vacuously None
    y.zero_grad()
    assert is_cleared(x.grad) and is_cleared(y.grad)


# --- upstream gradients that are not 1


@pytest.mark.parametrize(
    "op, expected",
    [
        (lambda x: 5 * (x - 2), 5.0),
        (lambda x: 5 * (2 - x), -5.0),
        (lambda x: 5 * (x / 2), 2.5),
        (lambda x: 5 * (2 / x), -2.5),
        (lambda x: 5 * (-x), -5.0),
    ],
    ids=["x-c", "c-x", "x/c", "c/x", "neg"],
)
def test_backward_scales_by_a_non_unit_upstream_gradient(op, expected):
    x = Tensor(2.0, requires_grad=True)
    op(x).backward()
    assert x.grad == pytest.approx(expected)


def test_sub_and_div_do_not_cancel_to_a_false_zero():
    x = Tensor(2.0, requires_grad=True)
    ((x * 3) - x).backward()
    assert x.grad == pytest.approx(2.0)
    y = Tensor(2.0, requires_grad=True)
    ((y * y) / y).backward()
    assert y.grad == pytest.approx(1.0)  # (y*y)/y is just y


# --- broadcasting through Tensor ops, backward (not only forward)

W23 = np.arange(1.0, 7.0).reshape(2, 3)


def test_backward_through_a_broadcast_row_vector():
    A = np.arange(6.0).reshape(2, 3)
    b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    a = Tensor(A.copy(), requires_grad=True)
    ((a * b) * Tensor(W23)).sum().backward()
    np.testing.assert_allclose(a.grad, W23 * np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(b.grad, (W23 * A).sum(axis=0))
    assert b.grad.shape == (3,)


def test_backward_through_a_broadcast_column_vector():
    A = np.arange(6.0).reshape(2, 3)
    col = Tensor([[1.0], [2.0]], requires_grad=True)
    a = Tensor(A.copy(), requires_grad=True)
    ((a + col) * Tensor(W23)).sum().backward()
    np.testing.assert_allclose(a.grad, W23)
    np.testing.assert_allclose(col.grad, W23.sum(axis=1, keepdims=True))
    assert col.grad.shape == (2, 1)


def test_backward_through_a_broadcast_scalar_tensor():
    A = np.arange(6.0).reshape(2, 3)
    s = Tensor(2.0, requires_grad=True)
    a = Tensor(A.copy(), requires_grad=True)
    ((a / s) * Tensor(W23)).sum().backward()
    np.testing.assert_allclose(a.grad, W23 / 2.0)
    assert s.grad.shape == ()
    assert s.grad == pytest.approx(float((-(A / 4.0) * W23).sum()))


# --- graphs with more than one root, and intermediate gradients


def test_two_roots_sharing_an_intermediate_each_add_their_gradient():
    x = Tensor(1.0, requires_grad=True)
    h = x * 2
    y1 = h * 3
    y2 = h * 5
    y1.backward()
    assert x.grad == pytest.approx(6.0)
    y2.backward()  # h.grad must be rebuilt, not reused
    assert x.grad == pytest.approx(16.0)


def test_backward_from_an_intermediate_then_from_the_root():
    x = Tensor(1.0, requires_grad=True)
    h = x * 2
    y = h * 3
    h.backward()
    assert x.grad == pytest.approx(2.0)
    y.backward()
    assert x.grad == pytest.approx(8.0)


def test_intermediate_node_grads_hold_their_values_after_backward():
    x = Tensor(2.0, requires_grad=True)
    h = x * 3
    y = h * h  # y = 9 x**2
    y.backward()
    assert h.grad == pytest.approx(2.0 * h.data)  # dy/dh = 2h = 12
    assert x.grad == pytest.approx(36.0)  # dy/dx = 18 x


def test_a_failed_non_scalar_backward_leaves_every_grad_untouched():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x * 2
    with pytest.raises(ValueError):
        y.backward()
    assert x.grad is None


# --- requires_grad and data across every op

BINARY_OPS = [
    lambda a, b: a + b,
    lambda a, b: a - b,
    lambda a, b: a * b,
    lambda a, b: a / b,
]


@pytest.mark.parametrize("op", BINARY_OPS, ids=["add", "sub", "mul", "div"])
@pytest.mark.parametrize(
    "a_tracked, b_tracked", [(True, False), (False, True), (True, True), (False, False)]
)
def test_binary_op_is_tracked_when_either_operand_is(op, a_tracked, b_tracked):
    a = Tensor(2.0, requires_grad=a_tracked)
    b = Tensor(3.0, requires_grad=b_tracked)
    assert op(a, b).requires_grad is (a_tracked or b_tracked)


@pytest.mark.parametrize("tracked", [True, False])
def test_unary_ops_follow_the_input_flag(tracked):
    x = Tensor(2.0, requires_grad=tracked)
    assert (-x).requires_grad is tracked
    assert (x**2).requires_grad is tracked


@pytest.mark.parametrize(
    "op",
    BINARY_OPS + [lambda a, b: a**2, lambda a, b: -a],
    ids=["add", "sub", "mul", "div", "pow", "neg"],
)
def test_forward_and_backward_never_modify_operand_data(op):
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    op(a, b).sum().backward()
    np.testing.assert_array_equal(a.data, [1.0, 2.0])
    np.testing.assert_array_equal(b.data, [3.0, 4.0])


# --- NumPy objects on the left, gradients (add and div were only checked forward)

LEFT_3D = np.arange(1.0, 25.0).reshape(2, 3, 4)


@pytest.mark.parametrize(
    "op, expected",
    [
        (lambda left, a: left + a, 2.0 * np.ones((3, 4))),
        (lambda left, a: left - a, -2.0 * np.ones((3, 4))),
        (lambda left, a: left * a, LEFT_3D.sum(axis=0)),
        (lambda left, a: left / a, -LEFT_3D.sum(axis=0)),
    ],
    ids=["add", "sub", "mul", "div"],
)
def test_higher_rank_numpy_left_operand_sums_the_leading_axis(op, expected):
    a = Tensor(np.ones((3, 4)), requires_grad=True)
    op(LEFT_3D, a).sum().backward()  # a is at value 1, so d(l/a)/da = -l
    assert a.grad.shape == (3, 4)
    np.testing.assert_allclose(a.grad, expected)


def test_numpy_float64_scalar_on_the_left_keeps_the_graph():
    a = Tensor(2.0, requires_grad=True)
    (np.float64(3.0) / a).backward()
    assert a.grad == pytest.approx(-3.0 / 4.0)


# --- constructor edge cases that already behave sensibly


def test_empty_input_gives_a_zero_size_tensor():
    t = Tensor([])
    assert t.shape == (0,)
    assert t.data.dtype == np.float64


def test_integer_and_bool_input_become_float64_with_the_same_values():
    for raw in (np.array([1, 2, 3], dtype=np.int32), [True, False]):
        t = Tensor(raw)
        assert t.data.dtype == np.float64
        np.testing.assert_array_equal(t.data, np.asarray(raw, dtype=np.float64))


def test_nan_and_inf_are_preserved():
    t = Tensor([np.nan, np.inf, -np.inf])
    assert np.isnan(t.data[0]) and t.data[1] == np.inf and t.data[2] == -np.inf


def test_ragged_input_raises_value_error():
    with pytest.raises(ValueError):
        Tensor([[1.0, 2.0], [3.0]])


def test_pow_with_a_tensor_exponent_raises_type_error():
    with pytest.raises(TypeError):
        Tensor(2.0, requires_grad=True) ** Tensor(2.0)


# DESIGN DECISION (flip or delete if you decide otherwise): input that is not
# numeric data is rejected loudly instead of turning into nan.
def test_none_is_rejected_by_the_constructor():
    with pytest.raises(TypeError):
        Tensor(None)


def test_none_as_an_operand_raises_type_error():
    with pytest.raises(TypeError):
        Tensor(1.0, requires_grad=True) + None


def test_a_list_exponent_is_rejected_at_the_forward_call():
    # Today it passes forward and only blows up later inside backward().
    with pytest.raises(TypeError):
        Tensor([1.0, 2.0], requires_grad=True) ** [2, 3]


# --- shape and ndim always describe .data (13c decision: read-only properties)


def test_shape_and_ndim_follow_data_when_it_is_replaced():
    x = Tensor(np.ones(3))
    x.data = np.ones((2, 4))
    assert x.shape == (2, 4)
    assert x.ndim == 2


@pytest.mark.parametrize("name, value", [("shape", (1,)), ("ndim", 5)])
def test_shape_and_ndim_cannot_be_assigned(name, value):
    x = Tensor(np.ones(3))
    with pytest.raises(AttributeError):
        setattr(x, name, value)

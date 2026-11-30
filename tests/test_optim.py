"""Layer 2 tests, step 4: the SGD and Adam optimizers.

Contract
--------
    from nn.optim import SGD, Adam

    SGD(params, lr, momentum=0.0)
    Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

  - params is any iterable (a list, a generator, module.parameters()) of
    Tensors with requires_grad=True. It is materialised once.
  - Validation, ValueError: empty params; a param that does not require grad;
    lr < 0 (lr == 0 is allowed); SGD momentum outside [0, 1); an Adam beta
    outside [0, 1); Adam eps <= 0. A non-Tensor in params raises TypeError.

step()
  - Updates every param whose .grad is not None. A param with grad None is
    skipped entirely: no data change and no state change.
  - Updates param.data IN PLACE: the same ndarray object before and after.
  - Never modifies .grad.
  - SGD: v = momentum * v + g (v starts at zeros); data -= lr * v. With
    momentum 0 this is data -= lr * g.
  - Adam, with a per-parameter step counter t that is incremented only when
    that param is stepped:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        data -= lr * m_hat / (sqrt(v_hat) + eps)

zero_grad()
  - Sets .grad = None on every managed param.

Expected values come from hand-computed numbers and from independent
plain-NumPy loops written in this file. Gradients are set directly on .grad
and change from step to step: with a constant gradient Adam moves by about lr
every step, which would hide a missing bias correction.
"""

import numpy as np
import pytest

from autograd.tensor import Tensor
from nn.linear import Linear
from nn.module import Parameter
from nn.optim import SGD, Adam


# ------------------------------------------------------------------ helpers


def make_param(values):
    return Parameter(np.array(values, dtype=np.float64))


def reference_adam(x0, grads, lr, b1, b2, eps):
    """Independent plain-NumPy Adam over a list of gradients, one per step."""
    x = np.array(x0, dtype=np.float64)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t, g in enumerate(grads, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        x = x - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
    return x


GRADS = [
    np.array([0.5, -2.0, 0.1]),
    np.array([-1.0, 0.5, 0.3]),
    np.array([2.0, 1.0, -0.4]),
]
X0 = np.array([1.0, -1.0, 0.5])

OPTIMIZERS = [
    pytest.param(lambda ps: SGD(ps, lr=0.1), id="sgd"),
    pytest.param(lambda ps: SGD(ps, lr=0.1, momentum=0.9), id="sgd-momentum"),
    pytest.param(lambda ps: Adam(ps, lr=0.1), id="adam"),
]


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_empty_params_raise_value_error(make):
    with pytest.raises(ValueError):
        make([])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_empty_generator_raises_value_error(make):
    with pytest.raises(ValueError):
        make(p for p in [])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_param_that_does_not_require_grad_raises_value_error(make):
    with pytest.raises(ValueError):
        make([make_param([1.0]), Tensor([2.0])])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_non_tensor_param_raises_type_error(make):
    with pytest.raises(TypeError):
        make([make_param([1.0]), np.array([2.0])])


@pytest.mark.parametrize("cls", [SGD, Adam])
def test_negative_lr_raises_value_error(cls):
    with pytest.raises(ValueError):
        cls([make_param([1.0])], lr=-0.01)


@pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.5])
def test_sgd_momentum_outside_unit_interval_raises_value_error(momentum):
    with pytest.raises(ValueError):
        SGD([make_param([1.0])], lr=0.1, momentum=momentum)


def test_sgd_momentum_of_zero_is_allowed():
    SGD([make_param([1.0])], lr=0.1, momentum=0.0)


@pytest.mark.parametrize("betas", [(1.0, 0.999), (0.9, 1.0), (-0.1, 0.999), (0.9, -0.1)])
def test_adam_beta_outside_unit_interval_raises_value_error(betas):
    with pytest.raises(ValueError):
        Adam([make_param([1.0])], betas=betas)


def test_adam_betas_of_zero_are_allowed():
    Adam([make_param([1.0])], betas=(0.0, 0.0))


@pytest.mark.parametrize("eps", [0.0, -1e-8])
def test_adam_non_positive_eps_raises_value_error(eps):
    with pytest.raises(ValueError):
        Adam([make_param([1.0])], eps=eps)


def test_tensor_that_requires_grad_is_accepted():
    p = Tensor([1.0], requires_grad=True)
    p.grad = np.array([2.0])

    SGD([p], lr=0.5).step()

    np.testing.assert_allclose(p.data, [0.0])


# ------------------------------------------------------------------ SGD


def test_sgd_step_subtracts_lr_times_grad():
    p = make_param([[1.0, 2.0], [3.0, 4.0]])
    p.grad = np.array([[0.5, -1.0], [2.0, 0.0]])

    SGD([p], lr=0.1).step()

    np.testing.assert_allclose(p.data, [[0.95, 2.1], [2.8, 4.0]])


def test_sgd_without_momentum_uses_only_the_current_grad():
    p = make_param(X0)

    opt = SGD([p], lr=0.1)
    for g in GRADS:
        p.grad = g.copy()
        opt.step()

    np.testing.assert_allclose(p.data, X0 - 0.1 * sum(GRADS))


def test_sgd_momentum_on_hand_computed_steps():
    p = make_param([1.0])
    opt = SGD([p], lr=0.1, momentum=0.5)

    p.grad = np.array([1.0])
    opt.step()  # v = 1, x = 0.9
    after_first = p.data.copy()
    p.grad = np.array([2.0])
    opt.step()  # v = 0.5 + 2 = 2.5, x = 0.65
    p.grad = np.array([-1.0])
    opt.step()  # v = 1.25 - 1 = 0.25, x = 0.625

    np.testing.assert_allclose(after_first, [0.9])
    np.testing.assert_allclose(p.data, [0.625])


def test_sgd_momentum_matches_a_plain_numpy_loop():
    p = make_param(X0)
    opt = SGD([p], lr=0.05, momentum=0.9)
    x, v = X0.copy(), np.zeros(3)

    for g in GRADS:
        p.grad = g.copy()
        opt.step()
        v = 0.9 * v + g
        x = x - 0.05 * v

    np.testing.assert_allclose(p.data, x)


def test_sgd_keeps_separate_velocity_per_param():
    a = make_param([0.0])
    b = make_param([0.0, 0.0])
    opt = SGD([a, b], lr=1.0, momentum=0.5)

    a.grad, b.grad = np.array([1.0]), np.array([10.0, -10.0])
    opt.step()
    a.grad, b.grad = np.array([1.0]), np.array([0.0, 0.0])
    opt.step()

    np.testing.assert_allclose(a.data, [-2.5])
    np.testing.assert_allclose(b.data, [-15.0, 15.0])


def test_sgd_skipped_param_keeps_its_velocity():
    p = make_param([0.0])
    opt = SGD([p], lr=1.0, momentum=0.5)

    p.grad = np.array([1.0])
    opt.step()  # v = 1, x = -1
    p.grad = None
    opt.step()  # skipped: x and v unchanged
    p.grad = np.array([0.0])
    opt.step()  # v = 0.5, x = -1.5

    np.testing.assert_allclose(p.data, [-1.5])


def test_sgd_lr_zero_leaves_params_unchanged():
    p = make_param([1.0, 2.0])
    p.grad = np.array([3.0, -4.0])

    SGD([p], lr=0.0, momentum=0.9).step()

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


# ------------------------------------------------------------------ Adam


def test_adam_first_step_moves_each_element_by_about_lr():
    p = make_param([1.0, -1.0, 0.0])
    p.grad = np.array([0.5, -3.0, 1e-3])

    Adam([p], lr=0.01).step()

    # m_hat = g and v_hat = g**2 on step 1, so the step is lr * sign(g)
    np.testing.assert_allclose(p.data, [0.99, -0.99, -0.01], rtol=1e-4)


def test_adam_second_and_third_steps_match_hand_computation():
    p = make_param([0.0])
    opt = Adam([p], lr=0.1, betas=(0.5, 0.75), eps=1e-8)

    p.grad = np.array([1.0])
    opt.step()
    p.grad = np.array([-1.0])
    opt.step()
    after_second = p.data.copy()
    p.grad = np.array([2.0])
    opt.step()

    # step 1: m = 0.5, v = 0.25, m_hat = 1, v_hat = 1, x = -0.1
    # step 2: m = 0.25 - 0.5 = -0.25, v = 0.1875 + 0.25 = 0.4375
    #         m_hat = -0.25 / 0.75, v_hat = 0.4375 / 0.4375 = 1, x = -0.1 + 0.1 / 3
    # step 3: m = -0.125 + 1 = 0.875, v = 0.328125 + 1 = 1.328125
    #         m_hat = 0.875 / 0.875 = 1, v_hat = 1.328125 / 0.578125
    x2 = -0.1 + 0.1 / 3
    x3 = x2 - 0.1 * 1.0 / (np.sqrt(1.328125 / 0.578125) + 1e-8)
    np.testing.assert_allclose(after_second, [x2])
    np.testing.assert_allclose(p.data, [x3])


def test_adam_matches_a_plain_numpy_loop_with_large_eps():
    p = make_param(X0)
    opt = Adam([p], lr=0.05, betas=(0.8, 0.9), eps=0.1)

    for g in GRADS:
        p.grad = g.copy()
        opt.step()

    expected = reference_adam(X0, GRADS, lr=0.05, b1=0.8, b2=0.9, eps=0.1)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)


def test_adam_with_default_hyperparameters_matches_reference():
    p = make_param(X0)
    opt = Adam([p])

    for g in GRADS:
        p.grad = g.copy()
        opt.step()

    expected = reference_adam(X0, GRADS, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)


def test_adam_keeps_a_step_counter_per_param():
    a = make_param([0.0])
    b = make_param([0.0])
    opt = Adam([a, b], lr=0.1, betas=(0.5, 0.75))
    grads_a = [np.array([1.0]), np.array([-1.0]), np.array([2.0])]

    for g in grads_a:
        a.grad = g
        b.grad = None
        opt.step()
    b.grad = np.array([3.0])
    opt.step()

    # b's first real step uses t = 1, so it moves by lr * sign(g)
    np.testing.assert_allclose(b.data, [-0.1], rtol=1e-6)
    expected_a = reference_adam([0.0], grads_a + [grads_a[-1]], 0.1, 0.5, 0.75, 1e-8)
    np.testing.assert_allclose(a.data, expected_a)


def test_adam_skipped_step_leaves_moments_untouched():
    p = make_param([0.5, -0.5])
    opt = Adam([p], lr=0.1, betas=(0.6, 0.7), eps=0.01)

    p.grad = GRADS[0][:2].copy()
    opt.step()
    p.grad = None
    opt.step()
    opt.step()
    p.grad = GRADS[1][:2].copy()
    opt.step()

    expected = reference_adam([0.5, -0.5], [GRADS[0][:2], GRADS[1][:2]], 0.1, 0.6, 0.7, 0.01)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)


def test_adam_lr_zero_leaves_params_unchanged():
    p = make_param([1.0, 2.0])
    p.grad = np.array([3.0, -4.0])

    Adam([p], lr=0.0).step()

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


def test_adam_zero_grad_step_does_not_move_a_fresh_param():
    p = make_param([1.0, 2.0])
    p.grad = np.zeros(2)

    Adam([p], lr=0.1).step()

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


# ------------------------------------------------------------------ shared behaviour


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_step_updates_data_in_place(make):
    p = make_param([1.0, 2.0])
    original = p.data
    opt = make([p])

    for g in GRADS[:2]:
        p.grad = g[:2].copy()
        opt.step()

    assert p.data is original
    assert not np.array_equal(original, [1.0, 2.0])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_step_never_modifies_grad(make):
    p = make_param([1.0, 2.0])
    grad = np.array([0.5, -1.5])
    p.grad = grad
    opt = make([p])

    opt.step()
    opt.step()

    assert p.grad is grad
    np.testing.assert_array_equal(grad, [0.5, -1.5])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_param_with_grad_none_is_skipped(make):
    stepped = make_param([1.0])
    skipped = make_param([2.0])
    stepped.grad = np.array([1.0])
    opt = make([stepped, skipped])

    opt.step()

    np.testing.assert_array_equal(skipped.data, [2.0])
    assert skipped.grad is None
    assert stepped.data[0] < 1.0


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_zero_grad_sets_every_managed_grad_to_none(make):
    a, b = make_param([1.0]), make_param([2.0, 3.0])
    a.grad, b.grad = np.array([1.0]), np.array([1.0, 1.0])
    opt = make([a, b])

    opt.zero_grad()

    assert a.grad is None
    assert b.grad is None


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_zero_grad_does_not_touch_unmanaged_params(make):
    managed, other = make_param([1.0]), make_param([2.0])
    managed.grad, other.grad = np.array([1.0]), np.array([5.0])
    opt = make([managed])

    opt.zero_grad()

    np.testing.assert_array_equal(other.grad, [5.0])


@pytest.mark.parametrize("make", OPTIMIZERS)
def test_generator_params_are_materialised_once(make):
    a, b = make_param([1.0]), make_param([2.0])
    opt = make(p for p in [a, b])

    for value in (0.5, -2.0):
        a.grad = np.array([value])
        b.grad = np.array([value])
        before = (a.data.copy(), b.data.copy())
        opt.step()
        assert a.data[0] != before[0][0]
        assert b.data[0] != before[1][0]


def test_module_parameters_can_be_optimised():
    layer = Linear(3, 2, rng=np.random.default_rng(0))
    w0 = layer.weight.data.copy()
    opt = SGD(layer.parameters(), lr=0.1)
    x = np.array([[1.0, -2.0, 0.5]])
    c = np.array([[1.0, -1.0]])

    (layer(x) * c).sum().backward()
    opt.step()

    np.testing.assert_allclose(layer.weight.data, w0 - 0.1 * x.T @ c)
    np.testing.assert_allclose(layer.bias.data, -0.1 * c[0])


def test_0d_param_is_updated():
    p = make_param(2.0)
    p.grad = np.array(4.0)

    SGD([p], lr=0.25).step()

    assert p.shape == ()
    np.testing.assert_allclose(p.data, 1.0)

"""Layer 2 tests, step 4: the SGD and Adam optimizers.

Contract
--------
    from nn.optim import SGD, Adam

    SGD(params, lr, momentum=0.0)
    Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

Construction
  - params is any iterable of Tensors with requires_grad=True: a list, a
    generator, module.parameters(), Parameters or plain tracked Tensors. It
    is materialised once in the constructor, so a generator still gives an
    optimizer that updates every param on every later step() and zero_grad().
  - Errors, all raised by the constructor:
      - params that is not an iterable (e.g. a bare Parameter) -> TypeError;
      - a non-Tensor item -> TypeError;
      - no params at all (an empty list or an empty generator) -> ValueError;
      - a Tensor with requires_grad=False -> ValueError;
      - the same Tensor object twice -> ValueError. Detection is by identity:
        two distinct params with equal data are fine;
      - lr < 0 -> ValueError (lr == 0 is allowed and moves nothing);
      - SGD momentum outside [0, 1) -> ValueError;
      - an Adam beta outside [0, 1) -> ValueError (0 is allowed);
      - Adam eps <= 0 -> ValueError.
  - A constructor that raises leaves every param's data and grad unchanged.
  - State (velocities, moments, step counters) belongs to one optimizer
    instance: two optimizers never share it.

step()
  - Updates every param whose .grad is not None. A param with grad None is
    skipped entirely: its data and its optimizer state do not change. When
    every grad is None, step() does nothing and does not raise.
  - Updates param.data IN PLACE: the same ndarray object before and after,
    so its shape and float64 dtype are kept. This holds for 0-d params too.
  - Never modifies .grad: the same array object with the same values.
  - Optimizer state never aliases a grad array. Tensor.backward() adds into
    an existing .grad in place, so a later in-place change to a grad array
    must not leak into the state of an earlier step.
  - SGD, with a velocity v per param (starting at zeros):
        v = momentum * v + g
        data -= lr * v
    With momentum 0 this is data -= lr * g.
  - Adam, with moments m and v (starting at zeros) and a step counter t per
    param, t incremented only when that param is stepped:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        data -= lr * m_hat / (sqrt(v_hat) + eps)
    eps is added outside the square root. A zero gradient on a fresh param
    moves nothing (no 0 / 0).

zero_grad()
  - Sets .grad = None on every managed param, and on no other tensor.

Used together with Linear, a loss, backward() and zero_grad() between steps,
both optimizers follow a plain-NumPy forward / backward / update loop step for
step. No step() raises a RuntimeWarning: this file turns every RuntimeWarning
into a failure.

Duplicates are rejected rather than silently deduplicated: stepping one param
twice per step() would double its update and its Adam counter, Module
.parameters() already removes duplicates so a repeat is a caller bug, and
torch.optim warns that it will become an error.

Expected values come from hand-computed numbers and independent plain-NumPy
loops written in this file. Gradients change from step to step: with a
constant gradient Adam moves by about lr every step, which would hide a
missing bias correction. Params that must keep separate state have the same
shape and different gradients, so a shared buffer gives wrong numbers instead
of a broadcast error.

Not covered by this contract (and not tested): zero-size params, a grad whose
shape or dtype differs from the param's data, non-leaf tensors, the type of lr
(bool, str, int), the length or type of betas, nan or inf grads, positional
use of the hyperparameters, which error wins when two arguments are bad at
once, param groups, state_dict, nesterov, dampening, weight decay, amsgrad and
a full training loop (the next roadmap step).
"""

import gc

import numpy as np
import pytest

from autograd.tensor import Tensor
from nn.linear import Linear
from nn.losses import cross_entropy, mse_loss
from nn.module import Parameter
from nn.optim import SGD, Adam

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

# ------------------------------------------------------------------ references


def make_param(values):
    return Parameter(np.array(values, dtype=np.float64))


def sgd_update(x, v, g, lr, momentum):
    """One plain-NumPy SGD step. Returns the new (x, v)."""
    v = momentum * v + g
    return x - lr * v, v


def adam_update(x, m, v, g, t, lr, b1, b2, eps):
    """One plain-NumPy Adam step at step count t (1-based). Returns the new (x, m, v)."""
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g**2
    m_hat = m / (1 - b1**t)
    v_hat = v / (1 - b2**t)
    return x - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def reference_sgd(x0, grads, lr, momentum=0.0):
    """Plain-NumPy SGD over a list of gradients, one per step."""
    x = np.array(x0, dtype=np.float64)
    v = np.zeros_like(x)
    for g in grads:
        x, v = sgd_update(x, v, g, lr, momentum)
    return x


def reference_adam(x0, grads, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
    """Plain-NumPy Adam over a list of gradients, one per step."""
    x = np.array(x0, dtype=np.float64)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t, g in enumerate(grads, start=1):
        x, m, v = adam_update(x, m, v, g, t, lr, *betas, eps)
    return x


X0 = np.array([[1.0, -1.0, 0.5], [2.0, 0.25, -3.0]])
GRADS = [
    np.array([[0.5, -2.0, 0.1], [1.5, -0.3, 0.8]]),
    np.array([[-1.0, 0.5, 0.3], [0.2, 2.5, -0.6]]),
    np.array([[2.0, 1.0, -0.4], [-0.7, 0.9, 1.2]]),
]
OTHER_GRADS = [np.array([[0.3, 1.1, -0.9], [-2.0, 0.4, 0.05]]) * (k + 1) for k in range(3)]

# Each entry: a factory taking params, and the matching plain-NumPy reference.
OPTIMIZERS = [
    pytest.param(
        lambda ps: SGD(ps, lr=0.1),
        lambda x0, grads: reference_sgd(x0, grads, lr=0.1),
        id="sgd",
    ),
    pytest.param(
        lambda ps: SGD(ps, lr=0.1, momentum=0.9),
        lambda x0, grads: reference_sgd(x0, grads, lr=0.1, momentum=0.9),
        id="sgd-momentum",
    ),
    pytest.param(
        lambda ps: Adam(ps, lr=0.1, betas=(0.8, 0.9)),
        lambda x0, grads: reference_adam(x0, grads, lr=0.1, betas=(0.8, 0.9)),
        id="adam",
    ),
]

# For behaviour that does not depend on optimizer state.
FACTORIES = [
    pytest.param(lambda ps: SGD(ps, lr=0.1), id="sgd"),
    pytest.param(lambda ps: Adam(ps, lr=0.1), id="adam"),
]


def run_steps(opt, param, grads):
    """Set each gradient (a fresh copy) on param and call opt.step() once per gradient."""
    for g in grads:
        param.grad = g.copy()
        opt.step()


# ------------------------------------------------------------------ construction


@pytest.mark.parametrize("make", FACTORIES)
@pytest.mark.parametrize(
    "empty",
    [pytest.param(lambda: [], id="list"), pytest.param(lambda: (p for p in []), id="generator")],
)
def test_no_params_raise_value_error(make, empty):
    with pytest.raises(ValueError):
        make(empty())


@pytest.mark.parametrize("make", FACTORIES)
def test_bare_param_instead_of_an_iterable_raises_type_error(make):
    with pytest.raises(TypeError):
        make(make_param([1.0]))


@pytest.mark.parametrize("make", FACTORIES)
def test_non_tensor_param_raises_type_error(make):
    with pytest.raises(TypeError):
        make([make_param([1.0]), np.array([2.0])])


@pytest.mark.parametrize("make", FACTORIES)
def test_param_that_does_not_require_grad_raises_value_error(make):
    with pytest.raises(ValueError):
        make([make_param([1.0]), Tensor([2.0])])


@pytest.mark.parametrize("make", FACTORIES)
def test_same_param_twice_raises_value_error(make):
    p, q = make_param([1.0]), make_param([2.0])

    with pytest.raises(ValueError):
        make([p, q, p])


@pytest.mark.parametrize("make", FACTORIES)
def test_distinct_params_with_equal_data_are_all_accepted(make):
    a, b = make_param([1.0, 2.0]), make_param([1.0, 2.0])
    opt = make([a, b])
    a.grad, b.grad = np.array([1.0, 1.0]), np.array([-1.0, -1.0])

    opt.step()

    assert np.all(a.data < [1.0, 2.0])
    assert np.all(b.data > [1.0, 2.0])


def test_tensor_that_requires_grad_is_accepted():
    p = Tensor([1.0], requires_grad=True)
    p.grad = np.array([2.0])

    SGD([p], lr=0.5).step()

    np.testing.assert_allclose(p.data, [0.0])


@pytest.mark.parametrize("cls", [SGD, Adam])
def test_negative_lr_raises_value_error(cls):
    with pytest.raises(ValueError):
        cls([make_param([1.0])], lr=-0.01)


@pytest.mark.parametrize("cls", [SGD, Adam])
def test_lr_of_zero_is_accepted_and_moves_nothing(cls):
    p = make_param([1.0, 2.0])
    opt = cls([p], lr=0.0)

    p.grad = np.array([3.0, -4.0])
    opt.step()

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


@pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.5])
def test_sgd_momentum_outside_zero_to_one_raises_value_error(momentum):
    with pytest.raises(ValueError):
        SGD([make_param([1.0])], lr=0.1, momentum=momentum)


@pytest.mark.parametrize("betas", [(1.0, 0.999), (0.9, 1.0), (-0.1, 0.999), (0.9, -0.1)])
def test_adam_beta_outside_zero_to_one_raises_value_error(betas):
    with pytest.raises(ValueError):
        Adam([make_param([1.0])], betas=betas)


@pytest.mark.parametrize("eps", [0.0, -1e-8])
def test_adam_non_positive_eps_raises_value_error(eps):
    with pytest.raises(ValueError):
        Adam([make_param([1.0])], eps=eps)


def test_adam_betas_of_zero_use_only_the_current_grad():
    p = make_param([1.0, 1.0])
    opt = Adam([p], lr=0.1, betas=(0.0, 0.0))

    # with no history every step is lr * g / (|g| + eps), about lr * sign(g)
    p.grad = np.array([0.5, -2.0])
    opt.step()
    p.grad = np.array([3.0, 0.25])
    opt.step()

    np.testing.assert_allclose(p.data, [0.8, 1.0], atol=1e-6)


@pytest.mark.parametrize(
    "make_bad",
    [
        pytest.param(lambda ps: SGD(ps, lr=-1.0), id="sgd-negative-lr"),
        pytest.param(lambda ps: Adam(ps, eps=0.0), id="adam-zero-eps"),
    ],
)
def test_failed_constructor_leaves_params_unchanged(make_bad):
    p = make_param([1.0, 2.0])
    data, grad = p.data, np.array([0.5, -0.5])
    p.grad = grad

    with pytest.raises(ValueError):
        make_bad([p])

    assert p.data is data
    assert p.grad is grad
    np.testing.assert_array_equal(p.data, [1.0, 2.0])
    np.testing.assert_array_equal(p.grad, [0.5, -0.5])


# ------------------------------------------------------------------ SGD


def test_sgd_step_subtracts_lr_times_grad():
    p = make_param([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    p.grad = np.array([[0.5, -1.0, 2.0], [0.0, 3.0, -0.5]])

    SGD([p], lr=0.1).step()

    assert p.shape == (2, 3)
    np.testing.assert_allclose(p.data, [[0.95, 2.1, 2.8], [4.0, 4.7, 6.05]])


def test_sgd_without_momentum_uses_only_the_current_grad():
    p = make_param(X0)
    opt = SGD([p], lr=0.1)

    run_steps(opt, p, GRADS)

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

    assert p.shape == (1,)
    np.testing.assert_allclose(after_first, [0.9])
    np.testing.assert_allclose(p.data, [0.625])


def test_sgd_keeps_a_separate_velocity_per_param():
    a, b = make_param(X0), make_param(X0)
    opt = SGD([a, b], lr=0.1, momentum=0.9)

    for ga, gb in zip(GRADS, OTHER_GRADS):
        a.grad, b.grad = ga.copy(), gb.copy()
        opt.step()

    np.testing.assert_allclose(a.data, reference_sgd(X0, GRADS, lr=0.1, momentum=0.9))
    np.testing.assert_allclose(b.data, reference_sgd(X0, OTHER_GRADS, lr=0.1, momentum=0.9))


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
    assert p.shape == (1,)
    np.testing.assert_allclose(after_second, [x2])
    np.testing.assert_allclose(p.data, [x3])


def test_adam_adds_a_large_eps_outside_the_square_root():
    p = make_param(X0)
    opt = Adam([p], lr=0.05, betas=(0.8, 0.9), eps=0.1)

    run_steps(opt, p, GRADS)

    expected = reference_adam(X0, GRADS, lr=0.05, betas=(0.8, 0.9), eps=0.1)
    np.testing.assert_allclose(p.data, expected, rtol=1e-10)


def test_adam_defaults_are_lr_1e3_betas_09_0999_eps_1e8():
    p = make_param(X0)
    opt = Adam([p])

    run_steps(opt, p, GRADS)

    np.testing.assert_allclose(p.data, reference_adam(X0, GRADS), rtol=1e-10)


def test_adam_keeps_separate_moments_and_counter_per_param():
    a, b = make_param(X0), make_param(X0)
    opt = Adam([a, b], lr=0.1, betas=(0.8, 0.9))

    for ga, gb in zip(GRADS, OTHER_GRADS):
        a.grad, b.grad = ga.copy(), gb.copy()
        opt.step()

    np.testing.assert_allclose(a.data, reference_adam(X0, GRADS, lr=0.1, betas=(0.8, 0.9)))
    np.testing.assert_allclose(b.data, reference_adam(X0, OTHER_GRADS, lr=0.1, betas=(0.8, 0.9)))


def test_adam_param_first_stepped_late_starts_its_counter_at_one():
    a, b = make_param([0.0]), make_param([0.0])
    opt = Adam([a, b], lr=0.1, betas=(0.5, 0.75))
    grads_a = [np.array([1.0]), np.array([-1.0]), np.array([2.0])]

    for g in grads_a:
        a.grad = g.copy()
        opt.step()
    b.grad = np.array([3.0])
    opt.step()

    # b's first real step uses t = 1, so it moves by lr * sign(g)
    np.testing.assert_allclose(b.data, [-0.1], rtol=1e-6)
    expected_a = reference_adam([0.0], grads_a + [grads_a[-1]], lr=0.1, betas=(0.5, 0.75))
    np.testing.assert_allclose(a.data, expected_a)


def test_adam_skipped_steps_leave_moments_and_counter_untouched():
    p = make_param(X0)
    opt = Adam([p], lr=0.1, betas=(0.6, 0.7), eps=0.01)

    p.grad = GRADS[0].copy()
    opt.step()
    p.grad = None
    opt.step()
    opt.step()
    p.grad = GRADS[1].copy()
    opt.step()

    expected = reference_adam(X0, GRADS[:2], lr=0.1, betas=(0.6, 0.7), eps=0.01)
    np.testing.assert_allclose(p.data, expected, rtol=1e-10)


def test_adam_all_zero_gradient_on_a_fresh_param_moves_nothing():
    p = make_param([1.0, 2.0])
    p.grad = np.zeros(2)

    Adam([p], lr=0.1).step()

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


# ------------------------------------------------------------------ shared behaviour


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_step_updates_data_in_place_keeping_shape_and_dtype(make, reference):
    p = make_param(X0)
    original = p.data
    opt = make([p])

    run_steps(opt, p, GRADS)

    assert p.data is original
    assert p.data.shape == (2, 3)
    assert p.data.dtype == np.float64
    np.testing.assert_allclose(p.data, reference(X0, GRADS))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_step_on_a_0d_param_updates_it_in_place(make, reference):
    p = make_param(2.0)
    original = p.data
    opt = make([p])
    grads = [np.array(0.5), np.array(-1.5), np.array(0.25)]

    run_steps(opt, p, grads)

    assert p.data is original
    assert isinstance(p.data, np.ndarray)
    assert p.data.shape == ()
    np.testing.assert_allclose(p.data, reference(2.0, grads))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_step_never_modifies_grad(make, reference):
    p = make_param(X0)
    grad = GRADS[0].copy()
    p.grad = grad
    opt = make([p])

    opt.step()
    opt.step()

    assert p.grad is grad
    np.testing.assert_array_equal(grad, GRADS[0])


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_state_does_not_follow_in_place_changes_to_grad(make, reference):
    p = make_param(X0)
    opt = make([p])
    grad = GRADS[0].copy()
    p.grad = grad

    opt.step()
    grad += GRADS[1]  # what backward() does to an existing .grad
    opt.step()

    np.testing.assert_allclose(p.data, reference(X0, [GRADS[0], GRADS[0] + GRADS[1]]))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_param_with_grad_none_is_skipped(make, reference):
    stepped, skipped = make_param(X0), make_param(X0)
    opt = make([stepped, skipped])

    stepped.grad = GRADS[0].copy()
    opt.step()

    np.testing.assert_array_equal(skipped.data, X0)
    assert skipped.grad is None
    np.testing.assert_allclose(stepped.data, reference(X0, GRADS[:1]))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_step_with_every_grad_none_changes_nothing(make, reference):
    p = make_param(X0)
    opt = make([p])

    opt.step()
    opt.step()
    np.testing.assert_array_equal(p.data, X0)
    run_steps(opt, p, GRADS)

    np.testing.assert_allclose(p.data, reference(X0, GRADS))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_state_belongs_to_one_optimizer_instance(make, reference):
    first, second = make_param(X0), make_param(X0)
    run_steps(make([first]), first, GRADS)

    run_steps(make([second]), second, OTHER_GRADS[:1])

    np.testing.assert_allclose(second.data, reference(X0, OTHER_GRADS[:1]))


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
def test_generator_params_are_materialised_once(make, reference):
    a, b = make_param(X0), make_param(X0)
    opt = make(p for p in [a, b])

    for ga, gb in zip(GRADS, OTHER_GRADS):
        a.grad, b.grad = ga.copy(), gb.copy()
        opt.step()
    opt.zero_grad()

    np.testing.assert_allclose(a.data, reference(X0, GRADS))
    np.testing.assert_allclose(b.data, reference(X0, OTHER_GRADS))
    assert a.grad is None
    assert b.grad is None


@pytest.mark.parametrize("make", FACTORIES)
def test_zero_grad_clears_managed_grads_only(make):
    a, b, other = make_param([1.0]), make_param([2.0, 3.0]), make_param([4.0])
    a.grad, b.grad, other.grad = np.array([1.0]), np.array([1.0, 1.0]), np.array([5.0])
    opt = make([a, b])

    opt.zero_grad()

    assert a.grad is None
    assert b.grad is None
    np.testing.assert_array_equal(other.grad, [5.0])


# ------------------------------------------------------------------ with Linear and a loss

# N, in_features and out_features all differ, so a wrong transpose or count shows.
N, IN, OUT = 5, 4, 3
X = np.random.default_rng(1).normal(size=(N, IN))
Y = np.random.default_rng(2).normal(size=(N, OUT))
CLASSES = np.array([2, 0, 1, 2, 1])


def mse_grads(w, b):
    """Plain-NumPy loss and gradients of mean((x @ w + b - y)**2)."""
    diff = X @ w + b - Y
    dpred = 2 * diff / diff.size
    return np.mean(diff**2), X.T @ dpred, dpred.sum(axis=0)


def cross_entropy_grads(w, b):
    """Plain-NumPy loss and gradients of the mean cross-entropy of x @ w + b."""
    z = X @ w + b
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    one_hot = np.eye(OUT)[CLASSES]
    loss = -np.mean(np.log(p[np.arange(N), CLASSES]))
    dz = (p - one_hot) / N
    return loss, X.T @ dz, dz.sum(axis=0)


def train_linear(opt_factory, loss_fn, steps):
    """Train a seeded Linear(IN, OUT) with zero_grad() between steps.

    Returns the initial (weight, bias), the final (weight, bias) and the losses.
    """
    layer = Linear(IN, OUT, rng=np.random.default_rng(0))
    start = (layer.weight.data.copy(), layer.bias.data.copy())
    opt = opt_factory(layer.parameters())
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        target = Y if loss_fn is mse_loss else CLASSES
        loss = loss_fn(layer(X), target)
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
        gc.collect()
    return start, (layer.weight.data, layer.bias.data), losses


def test_sgd_momentum_on_linear_and_mse_matches_a_numpy_loop():
    (w, b), (w_out, b_out), _ = train_linear(
        lambda ps: SGD(ps, lr=0.1, momentum=0.9), mse_loss, steps=3
    )

    vw, vb = np.zeros_like(w), np.zeros_like(b)
    for _ in range(3):
        _, gw, gb = mse_grads(w, b)
        w, vw = sgd_update(w, vw, gw, lr=0.1, momentum=0.9)
        b, vb = sgd_update(b, vb, gb, lr=0.1, momentum=0.9)

    assert w_out.shape == (IN, OUT)
    assert b_out.shape == (OUT,)
    np.testing.assert_allclose(w_out, w, rtol=1e-10)
    np.testing.assert_allclose(b_out, b, rtol=1e-10)


def test_adam_on_linear_and_cross_entropy_matches_a_numpy_loop():
    (w, b), (w_out, b_out), _ = train_linear(
        lambda ps: Adam(ps, lr=0.05, betas=(0.8, 0.9)), cross_entropy, steps=3
    )

    mw, vw, mb, vb = np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)
    for t in range(1, 4):
        _, gw, gb = cross_entropy_grads(w, b)
        w, mw, vw = adam_update(w, mw, vw, gw, t, lr=0.05, b1=0.8, b2=0.9, eps=1e-8)
        b, mb, vb = adam_update(b, mb, vb, gb, t, lr=0.05, b1=0.8, b2=0.9, eps=1e-8)

    assert w_out.shape == (IN, OUT)
    assert b_out.shape == (OUT,)
    np.testing.assert_allclose(w_out, w, rtol=1e-10)
    np.testing.assert_allclose(b_out, b, rtol=1e-10)


@pytest.mark.parametrize("make, reference", OPTIMIZERS)
@pytest.mark.parametrize("loss_fn", [mse_loss, cross_entropy], ids=["mse", "cross-entropy"])
def test_loss_goes_down_on_a_fixed_seed(make, reference, loss_fn):
    _, (w_out, b_out), losses = train_linear(make, loss_fn, steps=10)

    reference_loss = mse_grads if loss_fn is mse_loss else cross_entropy_grads
    assert losses[-1] < losses[0]
    assert reference_loss(w_out, b_out)[0] < losses[0]

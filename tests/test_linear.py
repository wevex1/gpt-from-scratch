"""Layer 2 tests, step 2: the Linear layer.

Contract
--------
    from nn.linear import Linear

Linear(in_features, out_features, bias=True, rng=None)
  - A subclass of Module.
  - in_features and out_features must be a Python int or a NumPy integer
    (np.integer, e.g. np.int64(4)). Anything else, bool included, raises
    TypeError. A value <= 0 raises ValueError, for NumPy integers too. These
    errors are raised by the constructor.
  - rng is an optional np.random.Generator. The weights are drawn from it: the
    same seed gives identical weights, different seeds give different weights,
    and two layers built one after the other from one shared generator get
    different weights. With rng omitted (or None) the layer is still built,
    from unseeded randomness, so two such layers differ.
  - weight: Parameter of shape (in_features, out_features), uniform in
    [-b, b] with b = 1 / sqrt(in_features).
  - bias: Parameter of shape (out_features,), all zeros. With bias=False,
    self.bias is None and parameters() holds only the weight.
  - parameters() order: weight, then bias.

forward(x) = x @ weight + bias (no bias term when bias=False)
  - x is a Tensor or anything Tensor accepts (list, int / float32 / float64
    array) of shape (..., in_features): 1-D, 2-D or with more leading dims.
    The output is a float64 Tensor of shape (..., out_features); the trailing
    dim is kept even when out_features == 1. An empty batch (0, in_features)
    gives an empty (0, out_features) output.
  - The output requires grad, even for a constant x.
  - Input errors are raised when the layer is called: a last dim other than
    in_features, or a 0-d x, raises ValueError; x = None raises TypeError.

Gradients
  - backward() reaches weight and bias (the bias grad is summed over every
    leading dim) and, when x is a Tensor with requires_grad=True, x. A
    Tensor x without requires_grad keeps grad None.
  - Backward through an empty batch gives zero grads of full shape (not None)
    for weight and bias.
  - Usual leaf rules hold: backward() twice accumulates, zero_grad() restarts,
    and a layer applied twice in one graph receives both contributions.

Backward tests weight the output with non-uniform coefficients and use
in_features != out_features, so a missing transpose cannot hide. Expected
values come from hand-computed numbers, closed forms in plain NumPy and
grad_check.

Not covered by this contract (and not tested): an int seed or any other
non-Generator passed as rng, the global NumPy random state, np.bool_ feature
counts, whether the bound is closed or half-open, which error wins when two
arguments are bad at once, in_features / out_features attributes on the
layer, positional use of bias and rng, and whether forward mutates x.
"""

import numpy as np
import pytest

from autograd.gradcheck import grad_check
from autograd.tensor import Tensor
from nn.linear import Linear
from nn.module import Module, Parameter

# ------------------------------------------------------------------ helpers


def make_layer(in_features=4, out_features=3, seed=0, bias=True):
    return Linear(in_features, out_features, bias=bias, rng=np.random.default_rng(seed))


def set_params(layer, weight, bias=None):
    """Overwrite the layer's parameters in place with known values."""
    layer.weight.data[...] = weight
    if bias is not None:
        layer.bias.data[...] = bias


def coeffs_for(shape):
    """Distinct non-uniform weights for the output, so the upstream grad is not all ones."""
    size = int(np.prod(shape))
    return np.linspace(-1.5, 2.0, size).reshape(shape)


W43 = np.array(
    [
        [0.1, -0.2, 0.3],
        [0.4, 0.5, -0.6],
        [-0.7, 0.8, 0.9],
        [1.0, -1.1, 1.2],
    ]
)
B3 = np.array([0.5, -1.0, 2.0])


# ------------------------------------------------------------------ construction


def test_linear_is_a_module_with_weight_then_bias_parameters():
    layer = make_layer(4, 3)

    params = layer.parameters()

    assert isinstance(layer, Module)
    assert isinstance(layer.weight, Parameter)
    assert isinstance(layer.bias, Parameter)
    assert len(params) == 2
    assert params[0] is layer.weight
    assert params[1] is layer.bias


def test_weight_has_shape_in_by_out_and_bias_is_zeros_of_shape_out():
    layer = make_layer(4, 3)

    assert layer.weight.shape == (4, 3)
    assert layer.bias.shape == (3,)
    np.testing.assert_array_equal(layer.bias.data, np.zeros(3))


def test_without_bias_bias_is_none_and_only_weight_is_a_parameter():
    layer = make_layer(4, 3, bias=False)

    params = layer.parameters()

    assert layer.bias is None
    assert len(params) == 1
    assert params[0] is layer.weight


def test_weights_lie_within_the_bound_and_reach_both_ends():
    # b = 1 / sqrt(16) = 0.25; in != out so a bound from out_features would show.
    layer = make_layer(16, 500, seed=1)
    bound = 0.25

    w = layer.weight.data

    assert np.all(np.abs(w) <= bound)
    assert w.max() > 0.95 * bound
    assert w.min() < -0.95 * bound


def test_weights_are_uniform_with_mean_zero():
    layer = make_layer(16, 500, seed=2)

    w = layer.weight.data

    # uniform on [-0.25, 0.25]: mean 0, std 0.25 / sqrt(3) ~ 0.1443
    assert abs(w.mean()) < 0.01
    assert abs(w.std() - 0.25 / np.sqrt(3)) < 0.005


def test_same_seed_gives_identical_weights():
    a = make_layer(seed=42)
    b = make_layer(seed=42)

    np.testing.assert_array_equal(a.weight.data, b.weight.data)


def test_different_seeds_give_different_weights():
    a = make_layer(seed=1)
    b = make_layer(seed=2)

    assert not np.array_equal(a.weight.data, b.weight.data)


def test_layers_from_one_shared_rng_get_different_weights():
    rng = np.random.default_rng(7)

    first = Linear(4, 3, rng=rng)
    second = Linear(4, 3, rng=rng)

    assert not np.array_equal(first.weight.data, second.weight.data)


def test_without_rng_layers_are_valid_and_differ():
    first = Linear(5, 2)
    second = Linear(5, 2, rng=None)

    for layer in (first, second):
        assert layer.weight.shape == (5, 2)
        assert np.all(np.abs(layer.weight.data) <= 1 / np.sqrt(5))
    assert not np.array_equal(first.weight.data, second.weight.data)


def test_numpy_integer_feature_counts_are_accepted():
    layer = Linear(np.int64(4), np.int32(3), rng=np.random.default_rng(0))

    assert layer.weight.shape == (4, 3)
    assert layer.bias.shape == (3,)


@pytest.mark.parametrize("bad", [True, False, 2.0, np.float64(3.0), "3", None])
def test_non_integer_feature_count_raises_type_error(bad):
    with pytest.raises(TypeError):
        Linear(bad, 3)
    with pytest.raises(TypeError):
        Linear(3, bad)


@pytest.mark.parametrize("bad", [0, -1, np.int64(0)])
def test_non_positive_feature_count_raises_value_error(bad):
    with pytest.raises(ValueError):
        Linear(bad, 3)
    with pytest.raises(ValueError):
        Linear(3, bad)


# ------------------------------------------------------------------ forward


def test_forward_on_hand_computed_values():
    layer = make_layer(2, 3)
    set_params(layer, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.0, -0.5])

    out = layer(Tensor([[1.0, -1.0], [2.0, 0.5]]))

    # row 0: [1 - 4, 2 - 5, 3 - 6] + b; row 1: [2 + 2, 4 + 2.5, 6 + 3] + b
    assert isinstance(out, Tensor)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, [[-2.5, -3.0, -3.5], [4.5, 6.5, 8.5]])


def test_forward_matches_matmul_plus_bias_for_a_batch():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.arange(8.0).reshape(2, 4) - 3.0

    out = layer(Tensor(x))

    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


@pytest.mark.parametrize("shape", [(4,), (1, 4), (2, 5, 4)])
def test_forward_keeps_leading_dims(shape):
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.random.default_rng(3).normal(size=shape)

    out = layer(Tensor(x))

    assert out.shape == shape[:-1] + (3,)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


def test_forward_without_bias_is_a_plain_matmul():
    layer = make_layer(4, 3, bias=False)
    set_params(layer, W43)
    x = np.array([[1.0, 0.0, -1.0, 2.0], [0.5, 2.0, 1.0, -1.0]])

    out = layer(Tensor(x))

    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, x @ W43)


def test_forward_accepts_lists_integer_and_float32_arrays():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.array([[1, 2, 3, 4], [0, -1, 0, 1]])
    expected = x.astype(np.float64) @ W43 + B3

    for data in (x.tolist(), x, x.astype(np.float32)):
        out = layer(data)

        assert isinstance(out, Tensor)
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out.data, expected)


def test_in_features_of_one():
    layer = make_layer(1, 3)
    set_params(layer, [[2.0, -1.0, 0.5]], [1.0, 1.0, 1.0])

    out = layer(Tensor([[3.0], [-1.0]]))

    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, [[7.0, -2.0, 2.5], [-1.0, 2.0, 0.5]])


def test_out_features_of_one_keeps_the_trailing_dim():
    layer = make_layer(4, 1)
    set_params(layer, [[1.0], [2.0], [3.0], [4.0]], [0.5])

    out = layer(Tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, -1.0, 0.0]]))

    assert out.shape == (2, 1)
    np.testing.assert_allclose(out.data, [[10.5], [-1.5]])


def test_empty_batch_gives_an_empty_output():
    layer = make_layer(4, 3)

    out = layer(Tensor(np.zeros((0, 4))))

    assert out.shape == (0, 3)


def test_output_requires_grad_even_for_a_constant_input():
    layer = make_layer(4, 3)

    out = layer(np.ones((2, 4)))

    assert out.requires_grad is True


@pytest.mark.parametrize(
    "x",
    [np.ones((2, 3)), np.ones(5), np.ones((2, 4, 1)), [[1.0, 2.0, 3.0]], np.array(2.0), 2.0],
    ids=["2d", "1d", "3d", "list", "0d-array", "scalar"],
)
def test_bad_input_shape_raises_value_error(x):
    layer = make_layer(4, 3)

    with pytest.raises(ValueError):
        layer(x)


def test_none_input_raises_type_error():
    layer = make_layer(4, 3)

    with pytest.raises(TypeError):
        layer(None)


# ------------------------------------------------------------------ backward


def test_gradients_for_a_1d_input_match_hand_computed_values():
    layer = make_layer(2, 3)
    set_params(layer, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.0, -0.5])
    x = Tensor([2.0, -1.0], requires_grad=True)
    c = np.array([1.0, -2.0, 0.5])

    (layer(x) * c).sum().backward()

    # d/dW = outer(x, c), d/db = c, d/dx = W @ c = [1 - 4 + 1.5, 4 - 10 + 3]
    assert layer.weight.grad.shape == (2, 3)
    assert layer.bias.grad.shape == (3,)
    assert x.grad.shape == (2,)
    np.testing.assert_allclose(layer.weight.grad, [[2.0, -4.0, 1.0], [-1.0, 2.0, -0.5]])
    np.testing.assert_allclose(layer.bias.grad, [1.0, -2.0, 0.5])
    np.testing.assert_allclose(x.grad, [-1.5, -3.0])


def test_gradients_match_closed_form_for_a_batch():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x_data = np.random.default_rng(4).normal(size=(5, 4))
    x = Tensor(x_data, requires_grad=True)
    c = coeffs_for((5, 3))

    (layer(x) * c).sum().backward()

    assert layer.weight.grad.shape == (4, 3)
    assert layer.bias.grad.shape == (3,)
    assert x.grad.shape == (5, 4)
    np.testing.assert_allclose(layer.weight.grad, x_data.T @ c)
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=0))
    np.testing.assert_allclose(x.grad, c @ W43.T)


def test_bias_gradient_is_summed_over_all_leading_dims():
    layer = make_layer(4, 3)
    x_data = np.random.default_rng(5).normal(size=(2, 3, 4))
    c = coeffs_for((2, 3, 3))

    (layer(Tensor(x_data)) * c).sum().backward()

    assert layer.weight.grad.shape == (4, 3)
    assert layer.bias.grad.shape == (3,)
    np.testing.assert_allclose(layer.weight.grad, np.einsum("abi,abo->io", x_data, c))
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=(0, 1)))


def test_untracked_input_keeps_grad_none_and_params_still_get_grads():
    layer = make_layer(4, 3)
    x_data = np.arange(8.0).reshape(2, 4) - 2.0
    x = Tensor(x_data)
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()

    assert x.grad is None
    np.testing.assert_allclose(layer.weight.grad, x_data.T @ c)
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=0))


def test_backward_without_bias_reaches_weight_and_input():
    layer = make_layer(4, 3, bias=False)
    set_params(layer, W43)
    x_data = np.random.default_rng(6).normal(size=(2, 4))
    x = Tensor(x_data, requires_grad=True)
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()

    np.testing.assert_allclose(layer.weight.grad, x_data.T @ c)
    np.testing.assert_allclose(x.grad, c @ W43.T)


def test_backward_through_an_empty_batch_gives_zero_grads():
    layer = make_layer(4, 3)
    x = Tensor(np.zeros((0, 4)), requires_grad=True)

    layer(x).sum().backward()

    assert layer.weight.grad is not None
    assert layer.bias.grad is not None
    np.testing.assert_array_equal(layer.weight.grad, np.zeros((4, 3)))
    np.testing.assert_array_equal(layer.bias.grad, np.zeros(3))
    assert x.grad.shape == (0, 4)


def test_grad_check_on_weight_bias_and_input():
    layer = make_layer(4, 3, seed=6)
    layer.bias.data[...] = [0.3, -0.2, 0.1]
    x = Tensor(np.random.default_rng(7).normal(size=(3, 4)))
    c = coeffs_for((3, 3))

    def f(w, b, inp):
        return (layer(inp).tanh() * c).sum()

    assert grad_check(f, [layer.weight, layer.bias, x])


def test_backward_twice_doubles_param_grads():
    layer = make_layer(4, 3)
    x = Tensor(np.random.default_rng(8).normal(size=(2, 4)))
    c = coeffs_for((2, 3))
    loss = (layer(x) * c).sum()

    loss.backward()
    loss.backward()

    np.testing.assert_allclose(layer.weight.grad, 2 * x.data.T @ c)
    np.testing.assert_allclose(layer.bias.grad, 2 * c.sum(axis=0))


def test_zero_grad_then_backward_gives_a_single_gradient():
    layer = make_layer(4, 3)
    x = Tensor(np.random.default_rng(9).normal(size=(2, 4)))
    c = coeffs_for((2, 3))
    (layer(x) * c).sum().backward()

    layer.zero_grad()
    assert layer.weight.grad is None
    assert layer.bias.grad is None
    (layer(x) * c).sum().backward()

    np.testing.assert_allclose(layer.weight.grad, x.data.T @ c)
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=0))


def test_same_layer_applied_twice_accumulates_both_paths():
    layer = make_layer(3, 3, seed=10)
    layer.bias.data[...] = [0.2, -0.1, 0.4]
    w = layer.weight.data.copy()
    b = layer.bias.data.copy()
    x = Tensor(np.array([[1.0, -2.0, 0.5]]))
    c = np.array([[1.0, 2.0, -3.0]])

    (layer(layer(x)) * c).sum().backward()

    # h = x W + b, y = h W + b: dL/dh = c W^T
    h = x.data @ w + b
    dh = c @ w.T
    np.testing.assert_allclose(layer.weight.grad, x.data.T @ dh + h.T @ c)
    np.testing.assert_allclose(layer.bias.grad, dh.sum(axis=0) + c.sum(axis=0))


def test_two_layers_chain_gradient_to_the_input():
    first = make_layer(4, 3, seed=11)
    second = make_layer(3, 2, seed=12)
    x = Tensor(np.random.default_rng(13).normal(size=(2, 4)), requires_grad=True)
    c = coeffs_for((2, 2))

    (second(first(x)) * c).sum().backward()

    expected_x = c @ second.weight.data.T @ first.weight.data.T
    assert x.grad.shape == (2, 4)
    np.testing.assert_allclose(x.grad, expected_x)

"""Layer 2 tests, step 2: the Linear layer.

Contract
--------
    from nn.linear import Linear

Linear(in_features, out_features, bias=True, rng=None)
  - A Module. rng is an optional np.random.Generator; the default is
    np.random.default_rng().
  - weight: Parameter of shape (in_features, out_features), drawn from rng
    uniform in [-bound, bound] with bound = 1 / sqrt(in_features). The same
    seeded rng gives identical weights, different seeds give different
    weights, and the weights are not all equal or zero.
  - bias: Parameter of shape (out_features,), initialised to zeros. With
    bias=False, self.bias is None and parameters() holds only the weight.
  - parameters() order: weight, then bias.
  - forward(x) = x @ weight + bias. x is a Tensor or array-like with ndim >= 1
    and last dim == in_features; the output shape is
    x.shape[:-1] + (out_features,). A 1-D x works. A mismatched last dim
    raises ValueError.
  - The output is a float64 Tensor that requires grad. Gradients reach weight
    and bias (the bias grad is summed over the batch dims) and, when x is
    tracked, x. An untracked x keeps grad None.
  - Errors: in_features or out_features that is not an int raises TypeError
    (bool counts as not an int); an int <= 0 raises ValueError.

Backward tests weight the output with non-uniform coefficients and use
in_features != out_features, so a missing transpose cannot hide. Expected
gradients come from closed forms computed in plain NumPy and from grad_check.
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


def test_linear_is_a_module():
    assert isinstance(make_layer(), Module)


def test_weight_is_a_parameter_of_shape_in_by_out():
    layer = make_layer(4, 3)

    assert isinstance(layer.weight, Parameter)
    assert layer.weight.shape == (4, 3)
    assert layer.weight.data.dtype == np.float64


def test_bias_is_a_zero_parameter_of_shape_out():
    layer = make_layer(4, 3)

    assert isinstance(layer.bias, Parameter)
    assert layer.bias.shape == (3,)
    np.testing.assert_array_equal(layer.bias.data, np.zeros(3))


def test_parameters_are_weight_then_bias():
    layer = make_layer()

    params = layer.parameters()

    assert len(params) == 2
    assert params[0] is layer.weight
    assert params[1] is layer.bias


def test_without_bias_bias_is_none_and_only_weight_is_a_parameter():
    layer = make_layer(bias=False)

    params = layer.parameters()

    assert layer.bias is None
    assert len(params) == 1
    assert params[0] is layer.weight


def test_weights_lie_within_the_init_bound_and_fill_it():
    layer = make_layer(4, 1000, seed=1)
    bound = 1 / np.sqrt(4)

    w = layer.weight.data

    assert np.all(np.abs(w) <= bound)
    assert np.max(w) > 0.9 * bound
    assert np.min(w) < -0.9 * bound


def test_weights_are_roughly_uniform_with_mean_near_zero():
    layer = make_layer(16, 500, seed=2)

    w = layer.weight.data

    # uniform on [-0.25, 0.25]: mean 0, std 0.25 / sqrt(3) ~ 0.144
    assert abs(w.mean()) < 0.01
    assert abs(w.std() - 0.25 / np.sqrt(3)) < 0.01


def test_weights_are_not_all_equal():
    w = make_layer(3, 2).weight.data

    assert np.unique(w).size == w.size


def test_same_seed_gives_identical_weights():
    a = make_layer(seed=42)
    b = make_layer(seed=42)

    np.testing.assert_array_equal(a.weight.data, b.weight.data)


def test_different_seeds_give_different_weights():
    a = make_layer(seed=1)
    b = make_layer(seed=2)

    assert not np.array_equal(a.weight.data, b.weight.data)


def test_weights_are_drawn_from_the_given_rng():
    rng = np.random.default_rng(7)

    first = Linear(4, 3, rng=rng)
    second = Linear(4, 3, rng=rng)

    assert not np.array_equal(first.weight.data, second.weight.data)


def test_default_rng_gives_a_valid_layer():
    layer = Linear(5, 2)

    assert layer.weight.shape == (5, 2)
    assert np.all(np.abs(layer.weight.data) <= 1 / np.sqrt(5))


@pytest.mark.parametrize("bad", [True, 2.0, "3", None])
def test_non_int_feature_count_raises_type_error(bad):
    with pytest.raises(TypeError):
        Linear(bad, 3)
    with pytest.raises(TypeError):
        Linear(3, bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_feature_count_raises_value_error(bad):
    with pytest.raises(ValueError):
        Linear(bad, 3)
    with pytest.raises(ValueError):
        Linear(3, bad)


# ------------------------------------------------------------------ forward


def test_forward_matches_matmul_plus_bias_for_a_batch():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.arange(8.0).reshape(2, 4) - 3.0

    out = layer(Tensor(x))

    assert isinstance(out, Tensor)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


def test_forward_on_hand_computed_values():
    layer = make_layer(2, 3)
    set_params(layer, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.0, -0.5])

    out = layer(Tensor([[1.0, -1.0]]))

    np.testing.assert_allclose(out.data, [[-2.5, -3.0, -3.5]])


def test_forward_accepts_a_1d_input():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.array([1.0, -2.0, 0.5, 3.0])

    out = layer(Tensor(x))

    assert out.shape == (3,)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


def test_forward_keeps_leading_batch_dims():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.random.default_rng(3).normal(size=(2, 5, 4))

    out = layer(Tensor(x))

    assert out.shape == (2, 5, 3)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


def test_forward_with_a_batch_of_one():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.array([[1.0, 2.0, 3.0, 4.0]])

    out = layer(Tensor(x))

    assert out.shape == (1, 3)
    np.testing.assert_allclose(out.data, x @ W43 + B3)


def test_forward_with_an_empty_batch_gives_an_empty_output():
    layer = make_layer(4, 3)

    out = layer(Tensor(np.zeros((0, 4))))

    assert out.shape == (0, 3)


def test_forward_without_bias_is_a_plain_matmul():
    layer = make_layer(4, 3, bias=False)
    set_params(layer, W43)
    x = np.array([[1.0, 0.0, -1.0, 2.0]])

    out = layer(Tensor(x))

    np.testing.assert_allclose(out.data, x @ W43)


def test_forward_accepts_lists_and_integer_arrays():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = np.array([[1, 2, 3, 4], [0, -1, 0, 1]])

    from_list = layer(x.tolist())
    from_ints = layer(x)

    assert from_list.data.dtype == np.float64
    np.testing.assert_allclose(from_list.data, x @ W43 + B3)
    np.testing.assert_allclose(from_ints.data, x @ W43 + B3)


def test_float32_input_gives_float64_output():
    layer = make_layer(4, 3)
    x = np.ones((2, 4), dtype=np.float32)

    out = layer(x)

    assert out.data.dtype == np.float64


def test_in_features_of_one():
    layer = make_layer(1, 3)
    set_params(layer, [[2.0, -1.0, 0.5]], [1.0, 1.0, 1.0])

    out = layer(Tensor([[3.0], [-1.0]]))

    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.data, [[7.0, -2.0, 2.5], [-1.0, 2.0, 0.5]])


def test_out_features_of_one():
    layer = make_layer(4, 1)
    x = np.ones((3, 4))

    out = layer(Tensor(x))

    assert out.shape == (3, 1)


@pytest.mark.parametrize("shape", [(2, 3), (5,), (2, 4, 1)])
def test_mismatched_last_dim_raises_value_error(shape):
    layer = make_layer(4, 3)

    with pytest.raises(ValueError):
        layer(Tensor(np.ones(shape)))


def test_output_requires_grad_even_for_a_constant_input():
    layer = make_layer()

    out = layer(np.ones((2, 4)))

    assert out.requires_grad is True


def test_changing_weight_data_changes_the_output():
    layer = make_layer(4, 3)
    x = Tensor(np.ones((1, 4)))

    layer.weight.data[...] = 0.0
    layer.bias.data[...] = [1.0, 2.0, 3.0]

    np.testing.assert_allclose(layer(x).data, [[1.0, 2.0, 3.0]])


# ------------------------------------------------------------------ backward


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
    x = Tensor(np.random.default_rng(5).normal(size=(2, 3, 4)))
    c = coeffs_for((2, 3, 3))

    (layer(x) * c).sum().backward()

    assert layer.bias.grad.shape == (3,)
    assert layer.weight.grad.shape == (4, 3)
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=(0, 1)))
    np.testing.assert_allclose(layer.weight.grad, np.einsum("abi,abo->io", x.data, c), rtol=1e-12)


def test_gradients_for_a_1d_input():
    layer = make_layer(4, 3)
    set_params(layer, W43, B3)
    x = Tensor([1.0, -2.0, 0.5, 3.0], requires_grad=True)
    c = np.array([2.0, -1.0, 0.5])

    (layer(x) * c).sum().backward()

    assert layer.weight.grad.shape == (4, 3)
    assert x.grad.shape == (4,)
    np.testing.assert_allclose(layer.weight.grad, np.outer(x.data, c))
    np.testing.assert_allclose(layer.bias.grad, c)
    np.testing.assert_allclose(x.grad, W43 @ c)


def test_constant_input_keeps_grad_none_but_params_get_grads():
    layer = make_layer(4, 3)
    x = Tensor(np.ones((2, 4)))

    (layer(x) * coeffs_for((2, 3))).sum().backward()

    assert x.grad is None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None


def test_array_input_still_gives_param_grads():
    layer = make_layer(4, 3)
    x = np.arange(8.0).reshape(2, 4)
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()

    np.testing.assert_allclose(layer.weight.grad, x.T @ c)
    np.testing.assert_allclose(layer.bias.grad, c.sum(axis=0))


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
    w = layer.weight.data.copy()
    x = Tensor(np.array([[1.0, -2.0, 0.5]]))
    c = np.array([[1.0, 2.0, -3.0]])

    (layer(layer(x)) * c).sum().backward()

    # h = x W + b, y = h W + b, b = 0 at init
    h = x.data @ w
    expected_w = x.data.T @ (c @ w.T) + h.T @ c
    expected_b = (c @ w.T).sum(axis=0) + c.sum(axis=0)
    np.testing.assert_allclose(layer.weight.grad, expected_w)
    np.testing.assert_allclose(layer.bias.grad, expected_b)


def test_two_layers_chain_gradient_to_the_input():
    first = make_layer(4, 3, seed=11)
    second = make_layer(3, 2, seed=12)
    x = Tensor(np.random.default_rng(13).normal(size=(2, 4)), requires_grad=True)
    c = coeffs_for((2, 2))

    (second(first(x)) * c).sum().backward()

    expected_x = c @ second.weight.data.T @ first.weight.data.T
    assert x.grad.shape == (2, 4)
    np.testing.assert_allclose(x.grad, expected_x)

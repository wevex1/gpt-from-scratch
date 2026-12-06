"""Layer 3 tests, step 1: the Linear layer ported to PyTorch.

Contract
--------
    from cnn.linear import Linear

Linear(in_features, out_features, bias=True, generator=None)
  - A subclass of torch.nn.Module with no child modules.
  - in_features and out_features must be a Python int or a NumPy integer
    (np.integer, e.g. np.int64(4)). Anything else, bool included, raises
    TypeError. A value <= 0 raises ValueError, for NumPy integers too. These
    errors are raised by the constructor.
  - generator is an optional torch.Generator. The weights are drawn from it:
    the same seed gives identical weights, different seeds give different
    weights, and two layers built one after the other from one shared
    generator get different weights. With generator omitted (or None) the
    layer is still built, from torch's global randomness, so two such layers
    differ.
  - weight: torch.nn.Parameter of shape (in_features, out_features), the same
    layout as the Layer 2 layer and NOT torch.nn.Linear's (out, in). Uniform
    in [-b, b] with b = 1 / sqrt(in_features).
  - bias: torch.nn.Parameter of shape (out_features,), all zeros. With
    bias=False, self.bias is None and parameters() holds only the weight.
  - parameters() order: weight, then bias. state_dict keys: "weight", "bias"
    (just "weight" with bias=False).
  - Parameters use torch's default dtype (float32). layer.double() and
    layer.to(torch.float64) give float64 Parameters.
  - The learner writes the math: the layer does not use torch.nn.Linear,
    torch.nn.functional.linear or a similar ready-made layer.

forward(x) = x @ weight + bias (no bias term when bias=False)
  - x is a torch.Tensor of shape (..., in_features): 1-D, 2-D or with more
    leading dims. The output has shape (..., out_features); the trailing dim
    is kept even when out_features == 1. An empty batch (0, in_features)
    gives an empty (0, out_features) output.
  - A last dim other than in_features, or a 0-d x, raises ValueError or
    RuntimeError (torch's own error is fine; no custom validation needed).
    A failed call leaves the layer unchanged and usable.

Gradients
  - backward() reaches weight and bias (the bias grad is summed over every
    leading dim) and, when x requires grad, x. An x without requires_grad
    keeps grad None.
  - Backward through an empty batch gives zero grads of full shape.
  - Usual torch leaf rules hold: two backward passes accumulate, zero_grad()
    restarts, and a layer applied twice in one graph receives both
    contributions.

Backward tests weight the output with non-uniform coefficients and use
in_features != out_features, so a missing transpose cannot hide. Expected
values come from hand-computed numbers, closed forms, torch.autograd.gradcheck
in float64, torch.nn.functional.linear with weight.T, and the Layer 2 NumPy
layer (nn.linear.Linear) with the same weights.

Not covered by this contract (and not tested): non-tensor inputs (lists,
arrays, numbers, None), a dtype mismatch between x and the layer, devices
other than CPU, an int seed or any other non-Generator passed as generator,
torch integer tensors or np.bool_ as feature counts, whether the bound is
closed or half-open, which error wins when two arguments are bad at once,
in_features / out_features attributes on the layer, positional use of bias
and generator, and whether forward mutates x.
"""

import numpy as np
import pytest
import torch

from autograd.tensor import Tensor
from cnn.linear import Linear
from nn.linear import Linear as NumpyLinear

# ------------------------------------------------------------------ helpers


def make_layer(in_features=4, out_features=3, seed=0, bias=True):
    generator = torch.Generator().manual_seed(seed)
    return Linear(in_features, out_features, bias=bias, generator=generator)


def set_params(layer, weight, bias=None):
    """Overwrite the layer's parameters in place with known values."""
    with torch.no_grad():
        layer.weight.copy_(torch.as_tensor(weight, dtype=layer.weight.dtype))
        if bias is not None:
            layer.bias.copy_(torch.as_tensor(bias, dtype=layer.bias.dtype))


def coeffs_for(shape, dtype=torch.float64):
    """Distinct non-uniform weights for the output, so the upstream grad is not all ones."""
    size = int(np.prod(shape))
    return torch.linspace(-1.5, 2.0, size, dtype=dtype).reshape(shape)


def randn(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


W43 = torch.tensor(
    [
        [0.1, -0.2, 0.3],
        [0.4, 0.5, -0.6],
        [-0.7, 0.8, 0.9],
        [1.0, -1.1, 1.2],
    ],
    dtype=torch.float64,
)
B3 = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)


# ------------------------------------------------------------------ construction


def test_linear_is_a_torch_module_with_weight_then_bias_parameters():
    layer = make_layer(4, 3)

    params = list(layer.parameters())

    assert isinstance(layer, torch.nn.Module)
    assert isinstance(layer.weight, torch.nn.Parameter)
    assert isinstance(layer.bias, torch.nn.Parameter)
    assert len(params) == 2
    assert params[0] is layer.weight
    assert params[1] is layer.bias
    assert list(layer.state_dict()) == ["weight", "bias"]
    assert list(layer.children()) == []


def test_weight_is_in_by_out_and_bias_is_zeros_in_the_default_dtype():
    layer = make_layer(4, 3)

    assert layer.weight.shape == (4, 3)
    assert layer.bias.shape == (3,)
    assert layer.weight.dtype == torch.get_default_dtype()
    assert layer.bias.dtype == torch.get_default_dtype()
    torch.testing.assert_close(layer.bias.detach(), torch.zeros(3))


def test_without_bias_bias_is_none_and_only_weight_is_a_parameter():
    layer = make_layer(4, 3, bias=False)

    params = list(layer.parameters())

    assert layer.bias is None
    assert len(params) == 1
    assert params[0] is layer.weight
    assert list(layer.state_dict()) == ["weight"]


def test_weights_lie_within_the_bound_and_reach_both_ends():
    # b = 1 / sqrt(16) = 0.25 exactly; in != out so a bound from out_features would show.
    layer = make_layer(16, 500, seed=1)
    bound = 0.25

    w = layer.weight.detach()

    assert torch.all(w.abs() <= bound)
    assert w.max() > 0.95 * bound
    assert w.min() < -0.95 * bound


def test_weights_are_uniform_with_mean_zero():
    layer = make_layer(16, 500, seed=2)

    w = layer.weight.detach().double()

    # uniform on [-0.25, 0.25]: mean 0, std 0.25 / sqrt(3) ~ 0.1443
    assert abs(w.mean().item()) < 0.01
    assert abs(w.std().item() - 0.25 / np.sqrt(3)) < 0.005


def test_same_seed_gives_identical_weights():
    a = make_layer(seed=42)
    b = make_layer(seed=42)

    assert torch.equal(a.weight, b.weight)


def test_different_seeds_give_different_weights():
    a = make_layer(seed=1)
    b = make_layer(seed=2)

    assert not torch.equal(a.weight, b.weight)


def test_layers_from_one_shared_generator_get_different_weights():
    generator = torch.Generator().manual_seed(7)

    first = Linear(4, 3, generator=generator)
    second = Linear(4, 3, generator=generator)

    assert not torch.equal(first.weight, second.weight)


def test_without_generator_layers_are_valid_and_differ():
    torch.manual_seed(0)

    first = Linear(4, 2)
    second = Linear(4, 2, generator=None)

    for layer in (first, second):
        assert layer.weight.shape == (4, 2)
        assert torch.all(layer.weight.detach().abs() <= 0.5)
    assert not torch.equal(first.weight, second.weight)


def test_numpy_integer_feature_counts_are_accepted():
    layer = Linear(np.int64(4), np.int32(3), generator=torch.Generator().manual_seed(0))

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


@pytest.mark.parametrize("convert", ["double", "to"])
def test_layer_converts_to_float64(convert):
    layer = make_layer(4, 3)
    expected = layer.weight.detach().double()

    layer = layer.double() if convert == "double" else layer.to(torch.float64)
    out = layer(torch.ones(2, 4, dtype=torch.float64))

    for param in (layer.weight, layer.bias):
        assert isinstance(param, torch.nn.Parameter)
        assert param.dtype == torch.float64
    torch.testing.assert_close(layer.weight.detach(), expected)
    assert out.dtype == torch.float64


# ------------------------------------------------------------------ forward


def test_forward_on_hand_computed_values():
    layer = make_layer(2, 3)
    set_params(layer, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.0, -0.5])

    out = layer(torch.tensor([[1.0, -1.0], [2.0, 0.5]]))

    # row 0: [1 - 4, 2 - 5, 3 - 6] + b; row 1: [2 + 2, 4 + 2.5, 6 + 3] + b
    assert isinstance(out, torch.Tensor)
    assert out.shape == (2, 3)
    torch.testing.assert_close(out, torch.tensor([[-2.5, -3.0, -3.5], [4.5, 6.5, 8.5]]))


@pytest.mark.parametrize("shape", [(4,), (1, 4), (5, 4), (2, 5, 4)])
def test_forward_matches_functional_linear_with_transposed_weight(shape):
    layer = make_layer(4, 3).double()
    set_params(layer, W43, B3)
    x = randn(*shape, seed=3)

    out = layer(x)

    assert out.shape == shape[:-1] + (3,)
    torch.testing.assert_close(out, torch.nn.functional.linear(x, W43.T, B3))


def test_forward_without_bias_is_a_plain_matmul():
    layer = make_layer(4, 3, bias=False).double()
    set_params(layer, W43)
    x = torch.tensor([[1.0, 0.0, -1.0, 2.0], [0.5, 2.0, 1.0, -1.0]], dtype=torch.float64)

    out = layer(x)

    assert out.shape == (2, 3)
    torch.testing.assert_close(out, x @ W43)


def test_in_features_of_one():
    layer = make_layer(1, 3)
    set_params(layer, [[2.0, -1.0, 0.5]], [1.0, 1.0, 1.0])

    out = layer(torch.tensor([[3.0], [-1.0]]))

    assert out.shape == (2, 3)
    torch.testing.assert_close(out, torch.tensor([[7.0, -2.0, 2.5], [-1.0, 2.0, 0.5]]))


def test_out_features_of_one_keeps_the_trailing_dim():
    layer = make_layer(4, 1)
    set_params(layer, [[1.0], [2.0], [3.0], [4.0]], [0.5])

    out = layer(torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, -1.0, 0.0]]))

    assert out.shape == (2, 1)
    torch.testing.assert_close(out, torch.tensor([[10.5], [-1.5]]))


def test_empty_batch_gives_an_empty_output():
    layer = make_layer(4, 3)

    out = layer(torch.zeros(0, 4))

    assert out.shape == (0, 3)


@pytest.mark.parametrize(
    "x",
    [torch.ones(2, 3), torch.ones(5), torch.ones(2, 4, 1), torch.tensor(2.0)],
    ids=["2d", "1d", "3d", "0d"],
)
def test_bad_input_shape_raises(x):
    layer = make_layer(4, 3)

    with pytest.raises((ValueError, RuntimeError)):
        layer(x)


def test_failed_call_leaves_the_layer_unchanged_and_usable():
    layer = make_layer(4, 3)
    weight_before = layer.weight.detach().clone()

    with pytest.raises((ValueError, RuntimeError)):
        layer(torch.ones(2, 5))
    out = layer(torch.ones(2, 4))

    assert torch.equal(layer.weight.detach(), weight_before)
    assert layer.weight.grad is None
    assert layer.bias.grad is None
    assert out.shape == (2, 3)


def test_forward_does_not_use_functional_linear(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("torch.nn.functional.linear must not be used")

    monkeypatch.setattr(torch.nn.functional, "linear", forbidden)
    layer = make_layer(4, 3)

    out = layer(torch.ones(2, 4))

    assert out.shape == (2, 3)


# ------------------------------------------------------------------ backward


def test_gradients_for_a_1d_input_match_hand_computed_values():
    layer = make_layer(2, 3)
    set_params(layer, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.0, -0.5])
    x = torch.tensor([2.0, -1.0], requires_grad=True)
    c = torch.tensor([1.0, -2.0, 0.5])

    (layer(x) * c).sum().backward()

    # d/dW = outer(x, c), d/db = c, d/dx = W @ c = [1 - 4 + 1.5, 4 - 10 + 3]
    assert layer.weight.grad.shape == (2, 3)
    assert layer.bias.grad.shape == (3,)
    assert x.grad.shape == (2,)
    torch.testing.assert_close(
        layer.weight.grad, torch.tensor([[2.0, -4.0, 1.0], [-1.0, 2.0, -0.5]])
    )
    torch.testing.assert_close(layer.bias.grad, torch.tensor([1.0, -2.0, 0.5]))
    torch.testing.assert_close(x.grad, torch.tensor([-1.5, -3.0]))


def test_gradients_match_closed_form_for_a_batch():
    layer = make_layer(4, 3).double()
    set_params(layer, W43, B3)
    x = randn(5, 4, seed=4).requires_grad_()
    c = coeffs_for((5, 3))

    (layer(x) * c).sum().backward()

    assert layer.weight.grad.shape == (4, 3)
    assert layer.bias.grad.shape == (3,)
    assert x.grad.shape == (5, 4)
    torch.testing.assert_close(layer.weight.grad, x.detach().T @ c)
    torch.testing.assert_close(layer.bias.grad, c.sum(dim=0))
    torch.testing.assert_close(x.grad, c @ W43.T)


def test_bias_gradient_is_summed_over_all_leading_dims():
    layer = make_layer(4, 3).double()
    x = randn(2, 3, 4, seed=5)
    c = coeffs_for((2, 3, 3))

    (layer(x) * c).sum().backward()

    assert layer.weight.grad.shape == (4, 3)
    assert layer.bias.grad.shape == (3,)
    torch.testing.assert_close(layer.weight.grad, torch.einsum("abi,abo->io", x, c))
    torch.testing.assert_close(layer.bias.grad, c.sum(dim=(0, 1)))


def test_untracked_input_keeps_grad_none_and_params_still_get_grads():
    layer = make_layer(4, 3).double()
    x = torch.arange(8.0, dtype=torch.float64).reshape(2, 4) - 2.0
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()

    assert x.grad is None
    torch.testing.assert_close(layer.weight.grad, x.T @ c)
    torch.testing.assert_close(layer.bias.grad, c.sum(dim=0))


def test_backward_without_bias_reaches_weight_and_input():
    layer = make_layer(4, 3, bias=False).double()
    set_params(layer, W43)
    x = randn(2, 4, seed=6).requires_grad_()
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()

    torch.testing.assert_close(layer.weight.grad, x.detach().T @ c)
    torch.testing.assert_close(x.grad, c @ W43.T)


def test_backward_through_an_empty_batch_gives_zero_grads():
    layer = make_layer(4, 3)
    x = torch.zeros(0, 4, requires_grad=True)

    layer(x).sum().backward()

    assert layer.weight.grad is not None
    assert layer.bias.grad is not None
    torch.testing.assert_close(layer.weight.grad, torch.zeros(4, 3))
    torch.testing.assert_close(layer.bias.grad, torch.zeros(3))
    assert x.grad.shape == (0, 4)


def test_gradcheck_on_weight_bias_and_input():
    layer = make_layer(4, 3, seed=6).double()
    weight = layer.weight.detach().clone().requires_grad_()
    bias = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64, requires_grad=True)
    x = randn(3, 4, seed=7).requires_grad_()
    c = coeffs_for((3, 3))

    def f(inp, w, b):
        out = torch.func.functional_call(layer, {"weight": w, "bias": b}, (inp,))
        return out.tanh() * c

    assert torch.autograd.gradcheck(f, (x, weight, bias))


def test_two_backward_passes_accumulate():
    layer = make_layer(4, 3).double()
    x = randn(2, 4, seed=8)
    c = coeffs_for((2, 3))

    (layer(x) * c).sum().backward()
    (layer(x) * c).sum().backward()

    torch.testing.assert_close(layer.weight.grad, 2 * x.T @ c)
    torch.testing.assert_close(layer.bias.grad, 2 * c.sum(dim=0))


def test_zero_grad_then_backward_gives_a_single_gradient():
    layer = make_layer(4, 3).double()
    x = randn(2, 4, seed=9)
    c = coeffs_for((2, 3))
    (layer(x) * c).sum().backward()

    layer.zero_grad()
    assert layer.weight.grad is None
    assert layer.bias.grad is None
    (layer(x) * c).sum().backward()

    torch.testing.assert_close(layer.weight.grad, x.T @ c)
    torch.testing.assert_close(layer.bias.grad, c.sum(dim=0))


def test_same_layer_applied_twice_accumulates_both_paths():
    layer = make_layer(3, 3, seed=10).double()
    set_params(layer, layer.weight.detach(), [0.2, -0.1, 0.4])
    w = layer.weight.detach().clone()
    b = layer.bias.detach().clone()
    x = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64)
    c = torch.tensor([[1.0, 2.0, -3.0]], dtype=torch.float64)

    (layer(layer(x)) * c).sum().backward()

    # h = x W + b, y = h W + b: dL/dh = c W^T
    h = x @ w + b
    dh = c @ w.T
    torch.testing.assert_close(layer.weight.grad, x.T @ dh + h.T @ c)
    torch.testing.assert_close(layer.bias.grad, dh.sum(dim=0) + c.sum(dim=0))


# ------------------------------------------------------------------ cross-check and use


def test_matches_the_numpy_layer_in_outputs_and_gradients():
    np_layer = NumpyLinear(4, 3, rng=np.random.default_rng(11))
    np_layer.bias.data[...] = [0.3, -0.2, 0.1]
    layer = make_layer(4, 3).double()
    set_params(layer, np_layer.weight.data, np_layer.bias.data)
    x_data = np.random.default_rng(12).normal(size=(5, 4))
    c_data = np.linspace(-1.5, 2.0, 15).reshape(5, 3)
    np_x = Tensor(x_data, requires_grad=True)
    x = torch.tensor(x_data, requires_grad=True)

    np_out = np_layer(np_x)
    (np_out * c_data).sum().backward()
    out = layer(x)
    (out * torch.from_numpy(c_data)).sum().backward()

    assert out.shape == np_out.shape
    np.testing.assert_allclose(out.detach().numpy(), np_out.data)
    np.testing.assert_allclose(layer.weight.grad.numpy(), np_layer.weight.grad)
    np.testing.assert_allclose(layer.bias.grad.numpy(), np_layer.bias.grad)
    np.testing.assert_allclose(x.grad.numpy(), np_x.grad)


def test_trains_with_sgd_and_the_loss_drops():
    torch.manual_seed(0)
    layer = make_layer(4, 2, seed=13)
    x = torch.randn(64, 4, generator=torch.Generator().manual_seed(14))
    true_w = torch.tensor([[1.0, -2.0], [0.5, 0.0], [-1.0, 1.5], [2.0, 0.25]])
    y = x @ true_w + torch.tensor([0.5, -1.0])
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)

    losses = []
    for _ in range(100):
        optimizer.zero_grad()
        loss = ((layer(x) - y) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < 0.01 * losses[0]

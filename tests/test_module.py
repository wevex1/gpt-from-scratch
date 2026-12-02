"""Layer 2 tests, step 1: Module base class and parameters.

Contract
--------
    from nn.module import Module, Parameter

Parameter(data)
  - A subclass of Tensor that always has requires_grad=True. The signature is
    Parameter(data): there is no requires_grad argument.
  - It follows the same input rules as Tensor: data is copied into a float64
    array, its grad starts as None, and Parameter(None) raises TypeError.
  - It is a leaf of the autograd graph: used in Tensor ops, it receives its
    gradient from backward() like any tracked Tensor.

Module
  - Base class for every layer and model. Subclasses call super().__init__()
    and set their parameters and sub-modules as attributes.
  - __call__(*args, **kwargs) returns self.forward(*args, **kwargs).
  - The base forward raises NotImplementedError.
  - parameters() returns a new list of the Parameter objects reachable from
    the module's attributes:
      - attributes that are Parameters,
      - attributes that are Modules (recursively, any depth),
      - Parameters and Modules inside list or tuple attributes.
    Order is deterministic: attribute assignment order, depth first.
    Each Parameter object appears once even if it is reachable several times
    (identity, not equality), at the position where it is first reached.
    A plain Tensor attribute, even with requires_grad=True, is NOT a parameter.
    Other attributes (floats, arrays, strings, None) are ignored. A module with
    no parameters returns [].
  - Attributes are looked at when parameters() is called: a Parameter assigned
    after __init__ is found, and a Parameter replaced by reassigning its
    attribute is no longer listed.
  - The returned Parameters are the live objects: changing .data through them
    changes what the module computes.
  - zero_grad() sets .grad = None (None, not zeros, the same convention as
    Tensor.zero_grad) on every parameter of the module, recursively. It is
    safe before any backward(), and the next backward() gives a fresh gradient.

Not covered by this contract (and not tested): dict attributes, lists nested
inside lists, Parameter(Tensor) and Parameter(Parameter).
"""

import numpy as np
import pytest

from autograd.gradcheck import grad_check
from autograd.tensor import Tensor
from nn.module import Module, Parameter

# ------------------------------------------------------------------ helpers


class Scale(Module):
    """y = x * w, with one Parameter w. Passing an existing Parameter shares it."""

    def __init__(self, value):
        super().__init__()
        self.w = value if isinstance(value, Parameter) else Parameter(value)

    def forward(self, x):
        return x * self.w


class Chain(Module):
    """Applies a list of modules in order."""

    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Empty(Module):
    pass


def assert_same_objects(actual, expected):
    """A list with the same objects as expected, position by position (identity)."""
    assert isinstance(actual, list)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a is e


# ------------------------------------------------------------------ Parameter


def test_parameter_is_a_tensor_that_requires_grad_with_no_grad_yet():
    p = Parameter([1.0, 2.0])

    assert isinstance(p, Tensor)
    assert p.requires_grad is True
    assert p.grad is None


def test_parameter_stores_integer_data_as_float64_with_its_shape():
    p = Parameter(np.array([[1, 2, 3]]))

    assert isinstance(p.data, np.ndarray)
    assert p.data.dtype == np.float64
    assert p.shape == (1, 3)
    np.testing.assert_array_equal(p.data, [[1.0, 2.0, 3.0]])


def test_parameter_accepts_a_0d_value():
    p = Parameter(2.5)

    assert p.shape == ()
    assert p.requires_grad is True


def test_parameter_copies_its_input_array():
    source = np.array([1.0, 2.0])

    p = Parameter(source)
    source[0] = 99.0

    np.testing.assert_array_equal(p.data, [1.0, 2.0])


def test_parameter_rejects_none_like_tensor():
    with pytest.raises(TypeError):
        Parameter(None)


def test_parameter_receives_weighted_gradient_through_backward():
    p = Parameter([1.0, -2.0, 3.0])
    coeffs = np.array([0.5, 2.0, -1.0])

    (p * p * coeffs).sum().backward()

    # d/dp sum(c * p^2) = 2 * c * p = [1, -8, -6]
    assert p.grad.shape == (3,)
    np.testing.assert_allclose(p.grad, [1.0, -8.0, -6.0])


def test_op_result_with_a_parameter_requires_grad_and_constant_gets_no_grad():
    p = Parameter([2.0, 3.0])
    x = Tensor([4.0, 5.0])

    out = p * x
    (out * np.array([1.0, -1.0])).sum().backward()

    assert out.requires_grad is True
    assert x.grad is None
    np.testing.assert_allclose(p.grad, [4.0, -5.0])


# ------------------------------------------------------------------ __call__ and forward


def test_base_forward_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        Module().forward(Tensor(1.0))


def test_calling_a_base_module_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        Module()(Tensor(1.0))


def test_call_returns_forward_output():
    layer = Scale(3.0)

    out = layer(Tensor([1.0, 2.0]))

    assert out.shape == (2,)
    np.testing.assert_allclose(out.data, [3.0, 6.0])


def test_call_passes_positional_and_keyword_arguments_to_forward():
    class Recorder(Module):
        def forward(self, a, b, *, c=0):
            return (a, b, c)

    assert Recorder()(1, b=2, c=3) == (1, 2, 3)


# ------------------------------------------------------------------ parameters()


def test_module_without_parameters_returns_empty_list():
    assert Empty().parameters() == []


def test_direct_parameters_come_in_assignment_order():
    class Two(Module):
        def __init__(self):
            super().__init__()
            self.second = Parameter([2.0])
            self.first = Parameter([1.0])

    m = Two()

    assert_same_objects(m.parameters(), [m.second, m.first])


def test_plain_tensor_attribute_that_requires_grad_is_not_a_parameter():
    class Mixed(Module):
        def __init__(self):
            super().__init__()
            self.buffer = Tensor([1.0], requires_grad=True)
            self.w = Parameter([2.0])

    m = Mixed()

    assert_same_objects(m.parameters(), [m.w])


def test_non_tensor_attributes_are_ignored():
    class Mixed(Module):
        def __init__(self):
            super().__init__()
            self.rate = 0.5
            self.w = Parameter([1.0])
            self.label = "x"
            self.mask = np.array([1.0, 0.0])
            self.nothing = None

    m = Mixed()

    assert_same_objects(m.parameters(), [m.w])


def test_nested_modules_are_collected_depth_first():
    class Inner(Module):
        def __init__(self):
            super().__init__()
            self.a = Parameter([1.0])
            self.b = Parameter([2.0])

    class Outer(Module):
        def __init__(self):
            super().__init__()
            self.first = Parameter([0.0])
            self.inner = Inner()
            self.last = Parameter([3.0])

    m = Outer()

    assert_same_objects(m.parameters(), [m.first, m.inner.a, m.inner.b, m.last])


def test_three_levels_of_nesting_are_collected():
    leaf = Scale(1.0)
    middle = Chain([leaf])
    top = Chain([middle])

    assert_same_objects(top.parameters(), [leaf.w])


def test_modules_in_a_list_attribute_are_collected_in_list_order():
    layers = [Scale(1.0), Scale(2.0), Scale(3.0)]
    model = Chain(layers)

    assert_same_objects(model.parameters(), [layers[0].w, layers[1].w, layers[2].w])


def test_parameters_and_modules_in_a_tuple_attribute_are_collected():
    class Holder(Module):
        def __init__(self):
            super().__init__()
            self.items = (Parameter([1.0]), Scale(2.0), "ignored", 4.0)

    m = Holder()

    assert_same_objects(m.parameters(), [m.items[0], m.items[1].w])


def test_shared_parameter_appears_once_at_first_position():
    shared = Parameter([1.0])

    class Sharing(Module):
        def __init__(self):
            super().__init__()
            self.a = shared
            self.other = Parameter([2.0])
            self.b = shared

    m = Sharing()

    assert_same_objects(m.parameters(), [shared, m.other])


def test_same_submodule_stored_twice_contributes_its_parameters_once():
    layer = Scale(2.0)
    other = Scale(5.0)
    model = Chain([layer, other, layer])

    assert_same_objects(model.parameters(), [layer.w, other.w])


def test_parameter_shared_by_two_submodules_is_listed_once():
    first = Scale(2.0)
    second = Scale(first.w)
    model = Chain([first, second])

    assert_same_objects(model.parameters(), [first.w])


def test_parameters_with_equal_values_are_all_listed():
    class Twins(Module):
        def __init__(self):
            super().__init__()
            self.a = Parameter([1.0])
            self.b = Parameter([1.0])

    m = Twins()

    assert_same_objects(m.parameters(), [m.a, m.b])


def test_parameter_assigned_after_init_is_found():
    m = Empty()

    m.w = Parameter([1.0, 2.0])

    assert_same_objects(m.parameters(), [m.w])


def test_reassigned_attribute_lists_only_the_new_parameter():
    m = Scale(1.0)
    old = m.w

    m.w = Parameter(2.0)

    params = m.parameters()
    assert_same_objects(params, [m.w])
    assert all(p is not old for p in params)


def test_parameters_returns_a_new_list_each_call():
    m = Scale(1.0)

    first = m.parameters()
    first.append("junk")

    assert_same_objects(m.parameters(), [m.w])


def test_changing_data_through_parameters_changes_the_forward_output():
    m = Scale(2.0)
    x = Tensor([1.0, 3.0])

    m.parameters()[0].data[...] = 10.0

    np.testing.assert_allclose(m(x).data, [10.0, 30.0])


# ------------------------------------------------------------------ zero_grad()


def test_zero_grad_sets_every_nested_parameter_grad_to_none():
    inner = Chain([Scale(2.0), Scale(3.0)])
    model = Chain([inner, Scale(4.0)])
    model(Tensor([1.0, 2.0])).sum().backward()
    assert len(model.parameters()) == 3
    assert all(p.grad is not None for p in model.parameters())

    model.zero_grad()

    assert all(p.grad is None for p in model.parameters())


def test_zero_grad_before_any_backward_leaves_grads_none():
    # Fails for an implementation that zeroes in place (p.grad[...] = 0) on a None grad.
    model = Chain([Scale(2.0), Scale(3.0)])

    model.zero_grad()

    assert all(p.grad is None for p in model.parameters())


def test_zero_grad_on_a_module_without_parameters_does_nothing():
    m = Empty()

    m.zero_grad()

    assert m.parameters() == []


def test_zero_grad_does_not_touch_plain_tensor_attributes():
    class Mixed(Module):
        def __init__(self):
            super().__init__()
            self.buffer = Tensor([1.0], requires_grad=True)
            self.w = Parameter([2.0])

    m = Mixed()
    m.buffer.grad = np.array([7.0])
    m.w.grad = np.array([5.0])

    m.zero_grad()

    assert m.w.grad is None
    np.testing.assert_array_equal(m.buffer.grad, [7.0])


def test_backward_twice_accumulates_and_zero_grad_restarts():
    model = Chain([Scale(2.0), Scale(3.0)])
    x = Tensor([1.0, -2.0])
    coeffs = np.array([0.5, 4.0])

    (model(x) * coeffs).sum().backward()
    (model(x) * coeffs).sum().backward()
    doubled = [p.grad.copy() for p in model.parameters()]
    model.zero_grad()
    (model(x) * coeffs).sum().backward()

    # out = x * w1 * w2 with w1 = 2, w2 = 3.
    # d/dw1 = sum(c * x * w2) = (0.5 * 1 + 4 * -2) * 3 = -22.5
    # d/dw2 = sum(c * x * w1) = (0.5 * 1 + 4 * -2) * 2 = -15
    single = [-22.5, -15.0]
    for grad, expected in zip(doubled, single):
        np.testing.assert_allclose(grad, 2 * expected)
    for p, expected in zip(model.parameters(), single):
        assert p.grad.shape == ()
        np.testing.assert_allclose(p.grad, expected)


# ------------------------------------------------------------------ gradients through modules


def test_shared_parameter_used_twice_gets_both_contributions():
    first = Scale(2.0)
    second = Scale(first.w)
    model = Chain([first, second])
    x = Tensor([1.0, 4.0])
    coeffs = np.array([3.0, -0.5])

    (model(x) * coeffs).sum().backward()

    # out = c * x * w * w with w = 2, d/dw = sum(c * x * 2w) = (3 * 1 - 0.5 * 4) * 4 = 4
    assert first.w.grad.shape == ()
    np.testing.assert_allclose(first.w.grad, 4.0)


class Affine(Module):
    """y = tanh(x @ W + b) with W of shape (in, out) and b of shape (out,)."""

    def __init__(self, weight, bias):
        super().__init__()
        self.W = Parameter(weight)
        self.b = Parameter(bias)

    def forward(self, x):
        return (x @ self.W + self.b).tanh()


def make_affine():
    weight = np.array([[0.1, -0.4, 0.3], [0.2, 0.5, -0.6]])
    bias = np.array([0.05, -0.1, 0.2])
    return Affine(weight, bias)


def test_custom_module_gradients_match_hand_computed_values():
    model = make_affine()
    model.W.data[...] = 0.0
    model.b.data[...] = 0.0
    x = Tensor([[1.0, 2.0]])
    coeffs = np.array([[1.0, -2.0, 0.5]])

    (model(x) * coeffs).sum().backward()

    # With W = 0 and b = 0 the pre-activation is 0, so tanh' = 1:
    # d/db = c and d/dW = x^T @ c.
    assert model.W.grad.shape == (2, 3)
    assert model.b.grad.shape == (3,)
    np.testing.assert_allclose(model.b.grad, [1.0, -2.0, 0.5])
    np.testing.assert_allclose(model.W.grad, [[1.0, -2.0, 0.5], [2.0, -4.0, 1.0]])


def test_custom_module_gradients_pass_grad_check():
    model = make_affine()
    x = Tensor([[1.0, -2.0], [0.5, 3.0], [-1.5, 0.25], [2.0, 1.0]])
    coeffs = np.array([[1.0, -2.0, 0.5], [0.3, 1.5, -1.0], [2.0, 0.1, -0.7], [-1.2, 0.4, 0.9]])

    def loss(weight, bias):
        return (model(x) * coeffs).sum()

    assert grad_check(loss, [model.W, model.b])
    assert model.W.grad.shape == (2, 3)
    assert model.b.grad.shape == (3,)
    assert x.grad is None

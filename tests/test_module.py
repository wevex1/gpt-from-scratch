"""Layer 2 tests, step 1: Module and Parameter.

Contract
--------
    from nn.module import Module, Parameter

Parameter(data)
  - A subclass of Tensor that always has requires_grad=True. The signature is
    Parameter(data): there is no requires_grad argument.

Module
  - Base class for every layer and model. Subclasses call super().__init__()
    and set their parameters and sub-modules as attributes.
  - __call__(*args, **kwargs) returns self.forward(*args, **kwargs).
  - The base forward raises NotImplementedError.
  - parameters() returns a list of the Parameter objects reachable from the
    module's attributes:
      - attributes that are Parameters,
      - attributes that are Modules (recursively),
      - Parameters and Modules inside list or tuple attributes.
    Order is deterministic: attribute assignment order, depth first.
    Each Parameter object appears once even if it is reachable several times
    (identity, not equality). A plain Tensor attribute with requires_grad=True
    is NOT a parameter. Other attributes (floats, arrays, strings) are
    ignored. A module with no parameters returns [].
  - The returned Parameters are the live objects: changing .data through them
    changes what the module computes.
  - zero_grad() sets .grad = None on every parameter of the module,
    recursively (None, not zeros).

Not covered by this contract (and not tested): dict attributes, lists nested
inside lists, and re-assigning an attribute after construction.
"""

import numpy as np
import pytest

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


def assert_same_objects(actual, expected):
    """Same length and the same objects, position by position (identity)."""
    assert isinstance(actual, list)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a is e


# ------------------------------------------------------------------ Parameter


def test_parameter_is_a_tensor_that_requires_grad():
    p = Parameter([1.0, 2.0])

    assert isinstance(p, Tensor)
    assert p.requires_grad is True
    assert p.grad is None


def test_parameter_converts_integer_data_to_float64():
    p = Parameter(np.array([[1, 2, 3]]))

    assert p.data.dtype == np.float64
    assert p.shape == (1, 3)
    np.testing.assert_array_equal(p.data, [[1.0, 2.0, 3.0]])


def test_parameter_accepts_a_0d_value():
    p = Parameter(2.5)

    assert p.shape == ()
    assert p.requires_grad is True


def test_parameter_receives_gradient_through_backward():
    p = Parameter([1.0, -2.0, 3.0])
    coeffs = np.array([0.5, 2.0, -1.0])

    (p * p * coeffs).sum().backward()

    assert p.grad.shape == (3,)
    np.testing.assert_allclose(p.grad, 2 * np.array([1.0, -2.0, 3.0]) * coeffs)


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

    np.testing.assert_allclose(out.data, [3.0, 6.0])


def test_call_passes_positional_and_keyword_arguments_to_forward():
    class Recorder(Module):
        def forward(self, a, b, *, c=0):
            return (a, b, c)

    assert Recorder()(1, b=2, c=3) == (1, 2, 3)


# ------------------------------------------------------------------ parameters()


def test_module_without_parameters_returns_empty_list():
    class Empty(Module):
        def __init__(self):
            super().__init__()
            self.factor = 2.0
            self.name = "empty"
            self.table = np.ones(3)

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


def test_non_parameter_attributes_are_ignored():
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
    assert all(p.grad is not None for p in model.parameters())

    model.zero_grad()

    assert all(p.grad is None for p in model.parameters())


def test_zero_grad_on_a_module_without_parameters_does_nothing():
    class Empty(Module):
        pass

    Empty().zero_grad()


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

    # out = x * 2 * 3; d/dw1 = sum(c * x * 3), d/dw2 = sum(c * x * 2)
    single = [np.sum(coeffs * x.data * 3.0), np.sum(coeffs * x.data * 2.0)]
    for grad, expected in zip(doubled, single):
        np.testing.assert_allclose(grad, 2 * expected)
    for p, expected in zip(model.parameters(), single):
        assert p.grad.shape == ()
        np.testing.assert_allclose(p.grad, expected)


def test_shared_parameter_used_twice_gets_both_contributions():
    first = Scale(2.0)
    second = Scale(first.w)
    model = Chain([first, second])
    x = Tensor([1.0, 4.0])

    model(x).sum().backward()

    # out = x * w * w with w = 2, d/dw = sum(2 * w * x) = 4 * 5 = 20
    np.testing.assert_allclose(first.w.grad, 20.0)

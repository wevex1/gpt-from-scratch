from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike

Operand = Union["Tensor", ArrayLike]  # what an operator accepts on either side
Axes = Union[int, tuple[int, ...], None]  # np.sum-style axis argument


class Tensor:
    """A float64 array that remembers how it was computed, for reverse-mode autodiff.

    Operations build a graph: each result keeps its parents in `_prev` and a
    `_backward` closure that pushes its `grad` to them. backward() on a scalar
    result runs those closures in reverse order. A result requires grad when any
    parent does. Numbers, lists and numpy arrays on either side of an operator
    become constant (untracked) tensors; `__array_ufunc__ = None` makes numpy
    defer to the reflected operators, so `array + tensor` stays a Tensor.

    Things to know:
    - Do not change `.data` in place between a forward pass and the matching
      backward(): the backward rules of *, /, ** and @ read the operands' data
      when backward() runs. An optimizer step after backward() is fine.
    - `.grad` is updated in place, so a reference `g = x.grad` follows later
      backward() calls. Use `x.grad.copy()` to keep a snapshot.
    - If backward() raises partway, some grads are already filled. Call
      zero_grad() before trying again.
    - A finished graph is freed by Python's cyclic garbage collector, not right
      away (each closure and its output point at each other). In a training loop
      call gc.collect() once per iteration to keep peak memory low.
    - Division by zero, log(0), log of a negative number and mean over a
      zero-length axis follow numpy: inf or nan with a RuntimeWarning, and a nan
      spreads into the gradients.
    - Not implemented: comparison (no __eq__, so tensors hash by identity, which
      the graph relies on), len(), indexing, in-place operators (`a += b`
      rebinds `a`), `.T`, `reshape(2, 3)` (pass a tuple) and Tensor exponents.
    """

    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        """data: anything numpy can turn into floats (None, str and Tensor are rejected).
        requires_grad: track gradients for this tensor; also True when any child does.
        _children, _op: graph wiring, set by the operations, not by users.
        """
        if data is None or isinstance(data, (str, Tensor)):
            raise TypeError(f"Tensor data must be numeric, got {type(data).__name__}")

        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad) or any(c.requires_grad for c in _children)
        self.grad = None
        self._prev = tuple(_children)
        self._op = _op
        self._backward = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def backward(self) -> None:
        """Back-propagate from this scalar tensor.

        Raises ValueError unless the tensor is 0-d, and RuntimeError if it does not
        require grad. Intermediate grads are rebuilt on every call; leaf grads
        accumulate, so a second call adds one more full gradient. Use zero_grad()
        to start over.
        """
        if self.ndim > 0:
            raise ValueError(f"backward() needs a scalar output, got shape {self.shape}")
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")

        order = []
        visited = set()
        for parent in self._prev:
            self._build_order(parent, visited, order)

        for node in order:
            if node._backward is not None:
                node.grad = np.zeros_like(node.data)

        if self._backward is None:
            self.accumulate_grad(np.ones_like(self.data))
        else:
            self.grad = np.ones_like(self.data)
        order.append(self)

        while order:
            node = order.pop()
            if node._backward is None:
                continue

            node._backward()

    @staticmethod
    def _build_order(node: Tensor, visited: set[Tensor], order: list[Tensor]) -> None:
        """Walk the graph from `node` and append every tracked node to `order`,
        parents before children. `visited` is shared so each node is handled once.
        """
        stack = [(node, False)]
        while stack:
            current, expanded = stack.pop()

            if expanded:
                if current.requires_grad:
                    order.append(current)
                continue

            if current in visited:
                continue

            visited.add(current)
            stack.append((current, True))
            for parent in current._prev:
                if parent not in visited:
                    stack.append((parent, False))

    def zero_grad(self) -> None:
        """Set grad to None on this tensor and every tensor reachable through _prev."""
        visited = set()
        stack = [self]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            node.grad = None
            stack.extend(node._prev)

    def convert_to_tensor(self, other: Operand) -> Tensor:
        """Return `other` as a Tensor; numbers and arrays become constant (untracked) tensors."""
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return other

    def accumulate_grad(self, contribution: np.ndarray) -> None:
        """Add `contribution` into grad after reducing it to this tensor's shape
        (see unbroadcast). Does nothing if the tensor does not require grad.
        """
        if not self.requires_grad:
            return

        if self.grad is None:
            self.grad = np.zeros_like(self.data)

        contribution = unbroadcast(contribution, self.data.shape)
        self.grad += contribution

    def __add__(self, other: Operand) -> Tensor:
        """self + other with numpy broadcasting. Both operands receive the incoming
        gradient, summed back to each operand's own shape.
        """
        other = self.convert_to_tensor(other)
        out = Tensor(self.data + other.data, _children=(self, other), _op="+")

        def backward_fn():
            self.accumulate_grad(out.grad)
            other.accumulate_grad(out.grad)

        out._backward = backward_fn
        return out

    def __sub__(self, other: Operand) -> Tensor:
        """self - other. d/dself = grad, d/dother = -grad."""
        other = self.convert_to_tensor(other)
        out = Tensor(self.data - other.data, _children=(self, other), _op="-")

        def backward_fn():
            self.accumulate_grad(out.grad)
            if other.requires_grad:
                other.accumulate_grad(-out.grad)

        out._backward = backward_fn
        return out

    def __truediv__(self, other: Operand) -> Tensor:
        """self / other. d/dself = grad / other, d/dother = -grad * self / other**2."""
        other = self.convert_to_tensor(other)
        out = Tensor(self.data / other.data, _children=(self, other), _op="/")

        def backward_fn():
            if self.requires_grad:
                self.accumulate_grad(other.data**-1 * out.grad)
            if other.requires_grad:
                other.accumulate_grad((-self.data / other.data**2) * out.grad)

        out._backward = backward_fn
        return out

    def __mul__(self, other: Operand) -> Tensor:
        """self * other. d/dself = grad * other, d/dother = grad * self."""
        other = self.convert_to_tensor(other)
        out = Tensor(self.data * other.data, _children=(self, other), _op="*")

        def backward_fn():
            if self.requires_grad:
                self.accumulate_grad(other.data * out.grad)
            if other.requires_grad:
                other.accumulate_grad(self.data * out.grad)

        out._backward = backward_fn
        return out

    def __pow__(self, exponent: float | np.ndarray) -> Tensor:
        """self ** exponent for a number or ndarray exponent. The exponent gets no
        gradient. d/dself = exponent * self**(exponent - 1), taken as 0 where exponent == 0.
        Raises TypeError for any other exponent type, including a Tensor, so
        `2 ** x` is not supported.
        """
        if not isinstance(exponent, (int, float, np.number, np.ndarray)):
            raise TypeError(f"exponent must be a number or ndarray, got {type(exponent).__name__}")

        out = Tensor(self.data**exponent, _children=(self,), _op="**")

        def backward_fn():
            with np.errstate(divide="ignore", invalid="ignore"):
                local = np.where(exponent == 0, 0.0, exponent * self.data ** (exponent - 1))

            self.accumulate_grad(local * out.grad)

        out._backward = backward_fn
        return out

    def __neg__(self) -> Tensor:
        out = Tensor(-self.data, _children=(self,), _op="neg")

        def backward_fn():
            self.accumulate_grad(-out.grad)

        out._backward = backward_fn

        return out

    def __matmul__(self, other: Operand) -> Tensor:
        return self.matmul(other)

    def __radd__(self, other: Operand) -> Tensor:
        return self + other

    def __rmul__(self, other: Operand) -> Tensor:
        return self * other

    def __rsub__(self, other: Operand) -> Tensor:
        other = self.convert_to_tensor(other)
        return other - self

    def __rtruediv__(self, other: Operand) -> Tensor:
        other = self.convert_to_tensor(other)
        return other / self

    def __rmatmul__(self, other: Operand) -> Tensor:
        other = self.convert_to_tensor(other)
        return other.matmul(self)

    def sum(self, axis: Axes = None, keepdims: bool = False) -> Tensor:
        """Sum over `axis` (None = all, an int or a tuple, negatives allowed), like np.sum.
        The gradient is copied back to every element that was summed.
        """
        data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(data, _children=(self,), _op="sum")

        def backward_fn():
            axes = _reduction_axes(axis, self.ndim)
            contribution = out.grad
            if not keepdims:
                contribution = np.expand_dims(contribution, axes)

            self.accumulate_grad(np.broadcast_to(contribution, self.shape))

        out._backward = backward_fn

        return out

    def mean(self, axis: Axes = None, keepdims: bool = False) -> Tensor:
        """Mean over `axis`, built as sum / count, so each element gets 1 / count of the
        gradient. The returned node is the division, so self is not in its _prev.
        """
        total = self.sum(axis, keepdims)
        axes = _reduction_axes(axis, self.ndim)
        result = total / Tensor(np.prod(np.take(self.shape, axes)))

        return result

    def reshape(self, shape: int | tuple[int, ...]) -> Tensor:
        """Same elements in row-major order with a new `shape` (one -1 is allowed).
        Raises ValueError if the sizes differ. The gradient is reshaped back.
        """
        if np.prod(self.shape) != np.prod(shape) and np.prod(shape) > 0:
            raise ValueError(f"cannot reshape {self.shape} into {shape}")

        data = np.reshape(self.data, shape)
        out = Tensor(data, _children=(self,), _op="reshape")

        def backward_fn():
            grad = out.grad.reshape(self.shape)
            self.accumulate_grad(grad)

        out._backward = backward_fn
        return out

    def transpose(self, axes: tuple[int, ...] | None = None) -> Tensor:
        """Permute the axes (default: reverse them), like np.transpose. The gradient
        goes back through the inverse permutation (argsort of axes). Needs numpy >= 2.0
        for normalize_axis_tuple.
        """
        if axes is None:
            axes = tuple(reversed(range(self.ndim)))

        if self.ndim != 0:
            axes = np.lib.array_utils.normalize_axis_tuple(axes, self.ndim)

        data = np.transpose(self.data, axes)
        out = Tensor(data, _children=(self,), _op="transpose")

        def backward_fn():
            inverse_axes = np.argsort(axes)
            grad = out.grad.transpose(inverse_axes)
            self.accumulate_grad(grad)

        out._backward = backward_fn
        return out

    def matmul(self, other: Operand) -> Tensor:
        """self @ other with np.matmul semantics: 1-D operands, batched and broadcast
        batch dimensions. Raises ValueError for scalars or mismatched shapes.
        d/dself = grad @ other^T and d/dother = self^T @ grad, where ^T swaps the
        last two axes; 1-D operands are promoted for the product and squeezed back.
        """
        other = self.convert_to_tensor(other)
        out = Tensor(self.data @ other.data, _children=(self, other), _op="@")

        def backward_fn():
            lhs = self.data
            rhs = other.data
            grad_out = out.grad

            if rhs.ndim == 1:
                rhs = np.expand_dims(rhs, axis=-1)
                grad_out = np.expand_dims(grad_out, axis=-1)

            if lhs.ndim == 1:
                lhs = np.expand_dims(lhs, axis=-2)
                grad_out = np.expand_dims(grad_out, axis=-2)

            if self.requires_grad:
                lhs_grad = grad_out @ np.swapaxes(rhs, -2, -1)
                if self.ndim == 1:
                    lhs_grad = np.squeeze(lhs_grad, -2)
                self.accumulate_grad(lhs_grad)

            if other.requires_grad:
                rhs_grad = np.swapaxes(lhs, -2, -1) @ grad_out
                if other.ndim == 1:
                    rhs_grad = np.squeeze(rhs_grad, -1)
                other.accumulate_grad(rhs_grad)

        out._backward = backward_fn
        return out

    def relu(self) -> Tensor:
        """max(0, x). The gradient at exactly 0 is 0."""
        out = Tensor(np.maximum(0, self.data), _children=(self,), _op="relu")

        def backward_fn():
            mask = self.data > 0
            self.accumulate_grad(out.grad * mask)

        out._backward = backward_fn
        return out

    def tanh(self) -> Tensor:
        """tanh(x). d/dx = 1 - tanh(x)**2."""
        out = Tensor(np.tanh(self.data), _children=(self,), _op="tanh")

        def backward_fn():
            self.accumulate_grad(out.grad * (1 - out.data**2))

        out._backward = backward_fn
        return out

    def exp(self) -> Tensor:
        """exp(x). d/dx = exp(x). Overflows to inf for large x, as in numpy."""
        out = Tensor(np.exp(self.data), _children=(self,), _op="exp")

        def backward_fn():
            self.accumulate_grad(out.grad * out.data)

        out._backward = backward_fn
        return out

    def log(self) -> Tensor:
        """Natural log. d/dx = 1 / x. Only meaningful for x > 0: log(0) is -inf and
        log of a negative number is nan, as in numpy.
        """
        out = Tensor(np.log(self.data), _children=(self,), _op="log")

        def backward_fn():
            self.accumulate_grad(out.grad / self.data)

        out._backward = backward_fn
        return out


def _reduction_axes(axis: Axes, ndim: int) -> Axes:
    """The axes to reduce over: every axis when `axis` is None, otherwise `axis` unchanged."""
    if axis is None:
        axis = tuple(range(ndim))
    return axis


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum `grad` down to `shape`, undoing numpy broadcasting: extra leading axes are
    summed away, and axes where `shape` has size 1 are summed with keepdims.
    Returns a new array. Raises ValueError if grad cannot be reduced to `shape`.
    """
    reduced = grad.copy()
    while reduced.ndim > len(shape):
        reduced = reduced.sum(axis=0)

    if reduced.shape == shape:
        return reduced

    for i in range(len(shape)):
        if shape[i] == 1:
            reduced = reduced.sum(axis=i, keepdims=True)

    if reduced.shape != tuple(shape):
        raise ValueError(f"cannot reduce a gradient of shape {grad.shape} to shape {tuple(shape)}")

    return reduced

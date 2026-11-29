"""Numerical gradient checking (central differences) for the Tensor autodiff."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autograd.tensor import Tensor

DEFAULT_EPS = 1e-6
DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-4


def numerical_grad(
    f: Callable[..., Tensor], inputs: Sequence[Tensor], eps: float = DEFAULT_EPS
) -> list[np.ndarray]:
    """Central-difference gradient of the scalar function f at `inputs`.

    For every element of every input: (f(x + eps) - f(x - eps)) / (2 * eps), with
    only that element nudged. Returns one float64 array per input, shaped like
    that input. Each element's original value is written back exactly, even if f
    raises. Only forward passes run: .grad and requires_grad are never touched.
    Raises ValueError if f does not return a scalar Tensor, and TypeError if any
    input's data is not float64.
    """
    for tensor in inputs:
        if tensor.data.dtype != np.float64:
            raise TypeError(f"numerical_grad needs float64 data, got {tensor.data.dtype}")

    numerical_grads = [np.zeros_like(x.data) for x in inputs]

    for i, tensor in enumerate(inputs):
        for idx in np.ndindex(tensor.shape):
            saved = tensor.data[idx]

            try:
                tensor.data[idx] += eps
                loss_plus = f(*inputs)
                tensor.data[idx] = saved - eps
                loss_minus = f(*inputs)

            finally:
                tensor.data[idx] = saved

            if loss_plus.ndim != 0:
                raise ValueError(f"f must return a scalar Tensor, got shape {loss_plus.shape}")

            numerical_grads[i][idx] = (loss_plus.data - loss_minus.data) / (2 * eps)

    return numerical_grads


def grad_check(
    f: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = DEFAULT_EPS,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> bool:
    """True if the analytic gradient (from backward) matches numerical_grad for every input.

    The comparison is np.allclose per element: |analytic - numeric| <= atol +
    rtol * |numeric|. A gradient of the wrong shape is a mismatch.

    A grad that backward never reached counts as zeros. That is sound: if f really
    depends on the input, the numerical gradient is not zero and the check fails;
    an input that f ignores passes.

    Side effects on `inputs`: requires_grad is forced on during the call and
    restored afterwards, and each .grad is reset and then holds this call's
    analytic gradient (None if backward never reached it). If f or backward
    raises, the original .grad values are put back. The data is never changed.
    f should depend only on `inputs`: any other tracked tensor it uses also
    receives gradients from backward.

    Raises ValueError if f does not return a scalar Tensor. Written for this
    project's numpy-backed Tensor; for torch tensors use torch.autograd.gradcheck.
    """
    original_requires_grad = [t.requires_grad for t in inputs]
    original_grads = [t.grad for t in inputs]

    for tensor in inputs:
        tensor.requires_grad = True
        tensor.grad = None

    try:
        loss = f(*inputs)
        if loss.ndim != 0:
            raise ValueError(f"f must return a scalar Tensor, got shape {loss.shape}")

        if loss.requires_grad:
            loss.backward()

        numerical_grads = numerical_grad(f, inputs, eps)
        gradients_match = True
        for i, tensor in enumerate(inputs):
            if tensor.grad is None:
                analytic_grad = np.zeros(tensor.shape)
            else:
                analytic_grad = tensor.grad

            if tensor.shape != analytic_grad.shape:
                gradients_match = False
                break

            if not np.allclose(analytic_grad, numerical_grads[i], atol=atol, rtol=rtol):
                gradients_match = False
                break

    except Exception:
        for t, original in zip(inputs, original_grads):
            t.grad = original
        raise

    finally:
        for t, flag in zip(inputs, original_requires_grad):
            t.requires_grad = flag

    return gradients_match

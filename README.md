# From-scratch GPT

A learning project: a GPT built from scratch in four layers.

1. Autograd (NumPy): a small reverse-mode automatic differentiation engine.
2. A neural-network library (NumPy).
3. A CNN (PyTorch).
4. A transformer / GPT (PyTorch).

The plan and progress live in [ROADMAP.md](ROADMAP.md). Layer 1 is built, tested and
reviewed; the Layer 1 quiz and the rebuild from memory come next.

## Layout

```
autograd/
  tensor.py     Tensor: float64 data, a computation graph, backward()
  gradcheck.py  numerical_grad and grad_check (central differences)
tests/          pytest suite (one file per area, shared helpers in helpers.py)
pyproject.toml  ruff settings (line length 100, double quotes)
pytest.ini      pytest settings
```

## Setup and checks

Python 3.10 was used. NumPy 2.0 or newer is required.

```
pip install -r requirements.txt
python -m pytest              # run the tests
ruff check .                  # lint
ruff format --check .         # formatting
```

## Example

```python
from autograd.tensor import Tensor
from autograd.gradcheck import grad_check

x = Tensor([[1.0, 2.0], [3.0, 4.0]])  # constant data
w = Tensor([[0.5], [-1.0]], requires_grad=True)  # a parameter

loss = ((x @ w).tanh() ** 2).mean()
loss.backward()

print(loss.data)  # 0.8963505671965956
print(w.grad)  # [[-0.2423] [-0.4321]]
print(x.grad)  # None: x does not require grad

# compare backward() with a numerical gradient
print(grad_check(lambda w: ((x @ w).tanh() ** 2).mean(), [w]))  # True
```

Supported operations: `+ - * / **` (with numbers or arrays on either side), unary minus,
`@`, `sum`, `mean`, `reshape`, `transpose`, `relu`, `tanh`, `exp`, `log`, with numpy
broadcasting.

## Things to know

- A result requires grad when any of its inputs does. Plain numbers, lists and arrays are
  constants and never get a `.grad`.
- `backward()` works on a scalar. Leaf gradients accumulate across calls, so call
  `zero_grad()` between steps.
- `backward()` raises if the tensor does not require grad.
- A finished graph is freed by Python's garbage collector, not immediately. In a training
  loop, call `gc.collect()` once per iteration.
- More detail, including what is not implemented, is in the `Tensor` docstring in
  `autograd/tensor.py`.

## How the code is developed

Tests are written first, from a contract (signatures, shapes, expected behaviour). The
learner writes the implementation. See `CLAUDE.md` for the working rules.

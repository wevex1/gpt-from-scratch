# From-scratch GPT (learning project)

Read ROADMAP.md at the start of every session and say where we are.

## Goal
A from-scratch GPT, built in four layers: (1) autograd, (2) NN library, (3) CNN, (4) transformer.

## Roles
- The learner writes ALL core code. Claude never writes implementation code for the learner.
- Claude writes tests, reviews code, explains concepts, and quizzes.

## Hint ladder
nudge -> hint -> explanation -> full solution. Move up one rung at a time. Give the full solution only when the learner explicitly asks for it.

## Test-first
- Tests are written from a contract (function signatures, shapes, expected behavior) before the implementation exists.
- When a test fails, explain the failure and point to where to look. Never fix a failing test by editing the learner's implementation.
- Only change a test if the test itself is wrong, and say so.

## End of each layer
Quiz first, then the learner rebuilds the layer from memory.

## Commands
```
pip install -r requirements.txt
python -m pytest                                   # whole suite (pytest.ini sets pythonpath=. and testpaths=tests)
python -m pytest tests/test_matmul.py              # one file
python -m pytest tests/test_matmul.py::test_name   # one test
ruff check .                                       # lint (E, F, W; line length 100)
ruff format --check .                              # formatting (double quotes)
```

## Architecture
- `autograd/tensor.py`: `Tensor` wraps a float64 NumPy array plus a dynamic computation graph. Each op builds its result with a `backward_fn` closure; `backward()` walks a topological order (`_build_order`) and accumulates into `.grad`. `unbroadcast` reduces gradients back to operand shapes. A result `requires_grad` if any input does; plain numbers and arrays are constants.
- `autograd/gradcheck.py`: `numerical_grad` / `grad_check` (central differences). Use it to verify any new op or layer.
- `nn/module.py`: Layer 2 in progress. `Parameter(Tensor)` and `Module` (with `__call__` -> `forward`) are stubs; Linear, losses, optimizers and the training loop are not written yet.
- `tests/`: one file per area, shared NumPy reference helpers in `tests/helpers.py` (`numeric_grad`, `sum_to_shape`). Layer 2 tests are written before the learner's implementation exists, so expect red tests until it is written.

## Gotchas
- Leaf grads accumulate across `backward()` calls; call `zero_grad()` between steps.
- Finished graphs are freed by the garbage collector, not immediately: call `gc.collect()` once per iteration in training loops.
- `.vscode/` and `settings.json` are gitignored.

## Conventions
- Python, pytest, small focused commits (conventional commit format).
- NumPy for layers 1-2, PyTorch from layer 3 onward.
- No emojis in code, comments or docs.
- Commit only when asked.

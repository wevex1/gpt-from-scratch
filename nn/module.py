from typing import Any

from autograd.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data) -> None:
        self.requires_grad = True


class Module:

    def __init__(self) -> None:
        pass

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        return self.forward(*args, **kwds)
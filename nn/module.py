from typing import Any

from numpy.typing import ArrayLike

from autograd.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data: ArrayLike) -> None:
        super().__init__(data, requires_grad=True)


class Module:
    def __call__(self, *args: Any, **kwds: Any) -> Any:
        return self.forward(*args, **kwds)

    def forward(self, *args: Any, **kwds: Any) -> Any:
        raise NotImplementedError

    def _collect_parameters(self, att: Any) -> list[Parameter]:
        if isinstance(att, Parameter):
            return [att]

        elif isinstance(att, Module):
            return att.parameters()

        elif isinstance(att, (list, tuple)):
            temp = []
            for x in att:
                temp.extend(self._collect_parameters(x))

            return temp

        return []

    def parameters(self) -> list[Parameter]:
        temp = []
        for att in vars(self).values():
            temp.extend(self._collect_parameters(att))

        visited = set()
        out = []
        for x in temp:
            if x in visited:
                pass

            else:
                visited.add(x)
                out.append(x)

        return out

    def zero_grad(self) -> None:
        parameters = self.parameters()

        for p in parameters:
            p.grad = None

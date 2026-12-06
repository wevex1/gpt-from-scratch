import numpy as np
import torch

from torch.nn import Module, Parameter


class Linear(Module):
    def _check_positive_ints(self, values, types):
        for value in values:
            if not isinstance(value, types) or isinstance(value, bool):
                raise TypeError("in_features and out_features must be integers")

            if value <= 0:
                raise ValueError("in_features and out_features must be positive")

    def __init__(
        self,
        in_features: np.integer | int,
        out_features: np.integer | int,
        bias=True,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        self._check_positive_ints((in_features, out_features), (int, np.integer))

        self.in_features = in_features
        self.out_features = out_features

        b = 1 / np.sqrt(in_features)
        weight = torch.empty(in_features, out_features).uniform_(-b, b, generator=generator)
        self.weight = Parameter(weight)
        self.bias = Parameter(torch.zeros(out_features))
        if not bias:
            self.bias = None

    def forward(self, x):
        bias = 0 if self.bias is None else self.bias

        return x @ self.weight + bias

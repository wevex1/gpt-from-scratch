import numpy as np

from nn.module import Module, Parameter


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
        bias: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__()

        self._check_positive_ints((in_features, out_features), (int, np.integer))

        self.in_features = in_features
        self.out_features = out_features

        rng = rng if rng is not None else np.random.default_rng()
        b = 1 / np.sqrt(in_features)
        self.weight = Parameter(rng.uniform(-b, b, (in_features, out_features)))
        self.bias = Parameter(np.zeros((out_features,))) if bias else None

    def forward(self, x):
        bias = 0 if self.bias is None else self.bias

        return x @ self.weight + bias

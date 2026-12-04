import numpy as np

from autograd.tensor import Tensor


class Optimizer:
    """Base class: validates and stores the params and the learning rate."""

    def __init__(self, params, lr) -> None:
        params = list(params)
        if not params:
            raise ValueError("params must not be empty")

        if not all(isinstance(x, Tensor) for x in params):
            raise TypeError("params must contain only Tensors")

        if any(not x.requires_grad for x in params):
            raise ValueError("every param must require grad")

        if self.detect_duplicates(params):
            raise ValueError("params must not contain the same Tensor twice")

        if lr < 0:
            raise ValueError("lr must not be negative")

        self.params = params
        self.lr = lr

    def detect_duplicates(self, params):
        visited = set()

        for x in params:
            if x in visited:
                return True

            visited.add(x)

        return False

    def zero_grad(self):
        for param in self.params:
            param.grad = None


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum."""

    def __init__(self, params, lr, momentum=0.0):
        super().__init__(params, lr)

        if momentum < 0 or momentum >= 1:
            raise ValueError("momentum must be in the range [0, 1)")

        self.momentum = momentum
        self.velocity = [np.zeros(param.shape) for param in self.params]

    def step(self):
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            self.velocity[i] = self.momentum * self.velocity[i] + param.grad
            param.data -= self.lr * self.velocity[i]


class Adam(Optimizer):
    """Adam: running averages of the gradient and its square, with bias correction."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr)

        if any((beta < 0 or beta >= 1) for beta in betas):
            raise ValueError("betas must be in the range [0, 1)")

        if eps <= 0:
            raise ValueError("eps must be positive")

        self.betas = betas
        self.eps = eps
        self.t = [0] * len(self.params)
        self.m = [np.zeros(param.shape) for param in self.params]
        self.v = [np.zeros(param.shape) for param in self.params]

    def step(self):
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            b1 = self.betas[0]
            b2 = self.betas[1]

            self.t[i] = self.t[i] + 1
            self.m[i] = b1 * self.m[i] + (1 - b1) * param.grad
            self.v[i] = b2 * self.v[i] + (1 - b2) * param.grad * param.grad
            m_hat = self.m[i] / (1 - b1 ** self.t[i])
            v_hat = self.v[i] / (1 - b2 ** self.t[i])
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

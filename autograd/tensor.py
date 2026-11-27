import numpy as np

class Tensor:
    def __init__(self, data, requires_grad=False, _children=(), _op='', _backward=None):
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self.ndim = self.data.ndim
        self.shape = self.data.shape
        self._prev = set(_children)
        self._op = _op
        self._backward = _backward


    def backward(self):
        if self.ndim > 0:
            raise ValueError

        self.grad = np.ones_like(self.data)
        order = []
        visited = set()
        for parent in self._prev:
            self.build_order(parent, visited, order)

        order.append(self)

        while order:
            node = order.pop()
            if node._backward is None:
                continue

            node._backward()


    def build_order(self, node, visited, order):
        if node in visited:
            return

        visited.add(node)
        for parent in node._prev:
            self.build_order(parent, visited, order)

        if node.requires_grad:
            order.append(node)


    def zero_grad(self, node=None, visited=None):
        visited = set() if visited is None else visited

        if node is None:
            node = self

        if node in visited:
            return

        node.grad = None
        visited.add(node)
        for parent in node._prev:
            self.zero_grad(parent, visited)


    def convert_to_tensor(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return other


    def accumulate_grad(self, contribution):
        if not self.requires_grad:
            return

        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += contribution

    def __add__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        result = Tensor(self.data + other.data, _op='+')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            self.accumulate_grad(result.grad)
            other.accumulate_grad(result.grad)

        result._backward = backward
        return result
    

    def __sub__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        result = Tensor(self.data - other.data, _op='-')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            self.accumulate_grad(result.grad)
            other.accumulate_grad(-result.grad)

        result._backward = backward
        return result


    def __truediv__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        result = Tensor(self.data / other.data, _op='/')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            self.accumulate_grad(other.data**-1 * result.grad)
            other.accumulate_grad((-self.data/other.data**2) * result.grad)

        result._backward = backward
        return result

    
    def __mul__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        result = Tensor(self.data * other.data, _op='*')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            self.accumulate_grad(other.data * result.grad)
            other.accumulate_grad(self.data * result.grad)

        result._backward = backward
        return result


    def __pow__(self, other):
        result = Tensor(self.data**other, _op='**')
        result.requires_grad = self.requires_grad
        result._prev = (self,)

        def backward():
            self.accumulate_grad((other * (self.data**(other-1)) * result.grad))

        result._backward = backward
        return result


    def __neg__(self):
        result = Tensor(-self.data, self.requires_grad, _op="*(-1)")
        result._prev = (self,)

        def backward():
            self.accumulate_grad(-result.grad)

        result._backward = backward

        return result


    def __radd__(self, other):
        return self + other


    def __rmul__(self, other):
        return self * other


    def __rsub__(self, other):
        other = self.convert_to_tensor(other)
        result = Tensor(other.data - self.data, _op='-')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            other.accumulate_grad(result.grad)
            self.accumulate_grad(-result.grad)

        result._backward = backward
        return result


    def __rtruediv__(self, other):
        other = self.convert_to_tensor(other)
        result = Tensor(other.data / self.data, _op='/')
        result.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        result._prev = (self, other)

        def backward():
            other.accumulate_grad(self.data**-1 * result.grad)
            self.accumulate_grad((-other.data/self.data**2) * result.grad)

        result._backward = backward
        return result



    
def unbroadcast(grad, shape):
    return 0
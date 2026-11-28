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

        contribution = unbroadcast(contribution, self.data.shape)
        self.grad += contribution

    def __add__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        out = Tensor(self.data + other.data, _op='+')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            self.accumulate_grad(out.grad)
            other.accumulate_grad(out.grad)

        out._backward = backward
        return out
    

    def __sub__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        out = Tensor(self.data - other.data, _op='-')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            self.accumulate_grad(out.grad)
            other.accumulate_grad(-out.grad)

        out._backward = backward
        return out


    def __truediv__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        out = Tensor(self.data / other.data, _op='/')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            self.accumulate_grad(other.data**-1 * out.grad)
            other.accumulate_grad((-self.data/other.data**2) * out.grad)

        out._backward = backward
        return out

    
    def __mul__(self, other: "Tensor"):
        other = self.convert_to_tensor(other)
        out = Tensor(self.data * other.data, _op='*')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            self.accumulate_grad(other.data * out.grad)
            other.accumulate_grad(self.data * out.grad)

        out._backward = backward
        return out


    def __pow__(self, other):
        out = Tensor(self.data**other, _op='**')
        out.requires_grad = self.requires_grad
        out._prev = (self,)

        def backward():
            self.accumulate_grad((other * (self.data**(other-1)) * out.grad))

        out._backward = backward
        return out


    def __neg__(self):
        out = Tensor(-self.data, self.requires_grad, _op="*(-1)")
        out._prev = (self,)

        def backward():
            self.accumulate_grad(-out.grad)

        out._backward = backward

        return out


    def __radd__(self, other):
        return self + other


    def __rmul__(self, other):
        return self * other


    def __rsub__(self, other):
        other = self.convert_to_tensor(other)
        out = Tensor(other.data - self.data, _op='-')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            other.accumulate_grad(out.grad)
            self.accumulate_grad(-out.grad)

        out._backward = backward
        return out


    def __rtruediv__(self, other):
        other = self.convert_to_tensor(other)
        out = Tensor(other.data / self.data, _op='/')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            other.accumulate_grad(self.data**-1 * out.grad)
            self.accumulate_grad((-other.data/self.data**2) * out.grad)

        out._backward = backward
        return out


    def sum(self, axis=None, keepdims=False):
        data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(data,requires_grad=self.requires_grad)
        
        def backward():
            axes = normalize(axis, self.ndim)
            contribution = out.grad
            if not keepdims:
                contribution = np.expand_dims(contribution, axes)

            self.accumulate_grad(contribution)

        out._prev = (self,)
        out._op = 'sum'
        out._backward = backward
        
        return out


    def mean(self, axis=None, keepdims=False):
        out = self.sum(axis, keepdims)
        axes = normalize(axis, self.ndim)
        result = out / Tensor(np.prod(np.take(self.shape, axes)))

        return result
            

    def reshape(self, shape):
        return 0

    def transpose(self, axis=None):
        return 0


        
def normalize(axis, ndim):
    if axis is None:
        axis = tuple(range(ndim))
    return axis

    
def unbroadcast(grad, shape):
    out = grad.copy()
    while out.ndim > len(shape):
        out = out.sum(axis=0)

    if out.shape == shape:
        return out

    for i in range(len(shape)):
        if shape[i] == 1:
            out = out.sum(axis=i, keepdims=True)

    return out
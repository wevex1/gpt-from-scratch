import numpy as np

class Tensor:
    __array_ufunc__ = None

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

        for node in order:
            if node._backward is not None and node.requires_grad:
                node.grad = np.zeros_like(node.data)

        order.append(self)

        while order:
            node = order.pop()
            if node._backward is None:
                continue

            node._backward()


    def build_order(self, node, visited, order):
        stack = [(node, False)]
        while stack:
            current, expanded = stack.pop()

            if expanded:
                if current.requires_grad:
                    order.append(current)
                continue

            if current in visited:
                continue

            if current._backward is not None:
                current.grad = np.zeros_like(current.data)

            visited.add(current)
            stack.append((current, True))
            for parent in current._prev:
                if parent not in visited:
                    stack.append((parent, False))


    def zero_grad(self):
        visited = set()
        stack = [self]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            node.grad = None
            stack.extend(node._prev)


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


    def __matmul__(self, other):
        return self.matmul(other)


    def __radd__(self, other):
        return self + other


    def __rmul__(self, other):
        return self * other


    def __rsub__(self, other):
        other = self.convert_to_tensor(other)
        return other - self


    def __rtruediv__(self, other):
        other = self.convert_to_tensor(other)
        return other / self


    def __rmatmul__(self, other):
        other = self.convert_to_tensor(other)
        return other.matmul(self)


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
        if np.prod(self.shape) != np.prod(shape) and np.prod(shape) > 0:
            raise ValueError

        data = self.data.copy()
        data = np.reshape(data, shape)
        out = Tensor(data, self.requires_grad, (self,), _op="reshape")

        def backward():
            grad = out.grad.reshape(self.shape)
            self.accumulate_grad(grad)

        out._backward = backward
        return out
    

    def transpose(self, axes=None):
        if axes is None:
            axes = tuple(reversed(range(self.ndim)))

        if self.ndim != 0:
            axes = np.lib.array_utils.normalize_axis_tuple(axes, self.ndim)
        
        data = self.data.copy()
        data = np.transpose(data, axes)
        out = Tensor(data, self.requires_grad, (self,), _op="transpose")

        def backward():
            q = np.argsort(axes)
            grad = out.grad.transpose(q)
            self.accumulate_grad(grad)

        out._backward = backward
        return out


    def matmul(self, other):
        other = self.convert_to_tensor(other)
        out = Tensor(self.data @ other.data, _op='@')
        out.requires_grad = self.requires_grad if self.requires_grad else other.requires_grad
        out._prev = (self, other)

        def backward():
            a = self.data
            b = other.data
            g = out.grad

            if b.ndim == 1:
                b = np.expand_dims(b, axis=-1)
                g = np.expand_dims(g, axis=-1)

            if a.ndim == 1:
                a = np.expand_dims(a, axis=-2)
                g = np.expand_dims(g, axis=-2)

            da = g @ np.swapaxes(b, -2, -1)
            db = np.swapaxes(a, -2, -1) @ g
            
            if self.ndim == 1:
                da = np.squeeze(da, -2)
            if other.ndim == 1:
                db = np.squeeze(db, -1)

            self.accumulate_grad(da)
            other.accumulate_grad(db)


        out._backward = backward
        return out


    def relu(self):
        out = Tensor(np.maximum(0, self.data), self.requires_grad)
        out._op = "ReLU"
        out._prev = (self, )

        def backward():
            mask = self.data > 0
            self.accumulate_grad(out.grad * mask)

                
        out._backward = backward
        return out

    
    def tanh(self):
        out = Tensor(np.tanh(self.data), self.requires_grad)
        out._op = "tanh"
        out._prev = (self, )

        def backward():
            self.accumulate_grad(out.grad * (1 - out.data**2))

                
        out._backward = backward
        return out


    def exp(self):
        out = Tensor(np.exp(self.data), self.requires_grad)
        out._op = "exp"
        out._prev = (self, )

        def backward():
            self.accumulate_grad(out.grad * out.data)

                
        out._backward = backward
        return out

    
    def log(self):
        out = Tensor(np.log(self.data), self.requires_grad)
        out._op = "log"
        out._prev = (self, )

        def backward():
            self.accumulate_grad(out.grad / self.data)

                
        out._backward = backward
        return out

        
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
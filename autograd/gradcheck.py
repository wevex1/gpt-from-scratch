import numpy as np

def numerical_grad(f, inputs, eps=1e-6):
    grad = [np.zeros_like(x.data, dtype=x.data.dtype) for x in inputs]

    for i, tensor in enumerate(inputs):
        for idx in np.ndindex(tensor.shape):
            saved = tensor.data[idx]

            try:
                tensor.data[idx] += eps
                f1 = f(*inputs)
                tensor.data[idx] = saved - eps
                f2 = f(*inputs)

            finally:
                tensor.data[idx] = saved


            if f1.ndim != 0 or f2.ndim != 0:
                raise ValueError

            grad[i][idx] = (f1.data - f2.data) / (2 * eps)
    
    return grad

def grad_check(f, inputs, eps=1e-6, atol=1e-5, rtol=1e-4):
    flags = [t.requires_grad for t in inputs]

    for tensor in inputs:
        tensor.requires_grad = True
        tensor.grad = None


    try:
        loss = f(*inputs)
        if loss.ndim != 0:
            raise ValueError

        loss.backward()
        grad = numerical_grad(f, inputs, eps)
        ok = True
        for i, tensor in enumerate(inputs):
            temp_grad = np.zeros(tensor.shape) if tensor.grad is None else tensor.grad
            if tensor.shape != temp_grad.shape:
                ok = False
                break

            if not np.allclose(temp_grad, grad[i], atol=atol, rtol=rtol):
                ok = False
                break

    finally:
        for t, flag in zip(inputs, flags):
            t.requires_grad = flag

    return ok

    

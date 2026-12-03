import numpy as np

from autograd.tensor import Tensor

def softmax_prep(logits, axis):
    if logits is None:
        raise TypeError

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)

    if logits.ndim < 1:
        raise ValueError

    return logits - np.max(logits.data, axis, keepdims=True)


def softmax(logits, axis=-1):
    tensor = softmax_prep(logits, axis)
    exp = tensor.exp()        
    total = exp.sum(axis, keepdims=True)
    prob = exp / total

    return prob


def log_softmax(logits, axis=-1):
    tensor = softmax_prep(logits, axis)
    total = tensor.exp().sum(axis, keepdims=True)
    
    return tensor - total.log()


def mse_loss(pred, target):
    if pred is None or target is None:
        raise TypeError

    if not isinstance(pred, Tensor):
        pred = Tensor(pred)

    if not isinstance(target, Tensor):
        target = Tensor(target)

    else:
        target.requires_grad = False
    
    if pred.shape != target.shape or pred.data.size == 0:
        raise ValueError
    
    square = (pred - target) ** 2
    return square.mean()



def cross_entropy(logits, targets):
    targets = np.asarray(targets)
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("expected integers")

    if logits is None or targets is None:
        raise TypeError  

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)
    
    if logits.ndim != 2 or targets.shape != (logits.shape[0],) or logits.shape[0] == 0:
        raise ValueError
    
    if np.any((targets < 0) | (targets >= logits.shape[1])):
        raise ValueError 
    
    matrix = np.zeros(logits.shape)
    matrix[np.arange(len(targets)), targets] = 1

    entropy = - (matrix * log_softmax(logits)).sum() / len(targets)
    entropy.requires_grad = logits.requires_grad

    return entropy
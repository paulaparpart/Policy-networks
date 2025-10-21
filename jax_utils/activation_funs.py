#%%

import jax.numpy as np
from jax import grad, jit, vmap

#%%

# These might be useful for speed tests

@jit
def ReLU(x):
    """A simple rectified linear activation function"""
    return np.maximum(0,x)

@jit
def sigmoid(x):
    """Implementation of the sigmoid function"""
    return 1/(1+np.exp(-x))

@jit
def softmax(x):
    """Implements the softmax activation function"""
    elements = np.exp(x)
    exp_sum = np.sum(elements)
    return elements / exp_sum

@jit
def tanh(x):
    """Implements the tanh activation function"""
    pos = np.exp(x)
    neg = np.exp(-x)
    return (pos-neg) / (pos + neg)

# %%

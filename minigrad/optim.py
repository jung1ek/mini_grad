from abc import ABC

from minigrad import nn
from minigrad.tensor import Tensor
import numpy as np


class Optimizer(ABC, nn.Module):
    """Base class for optimizers."""

    def __init__(self):
        self.parameters: list[nn.Parameter]
        self.rate: float
        self.t: int = 0

    def step(self):
        """Update parameters based on gradients. This method should be implemented by subclasses."""
        raise NotImplementedError

    def zero_grad(self):
        for param in self.parameters:
            param.grad = None

    def clip_grad_norm(self, max_norm):
        """
        Clips gradient norm of an iterable of parameters.
        The norm is computed over all gradients together, as if they were
        concatenated into a single vector. Gradients are modified in-place.
        Arguments:
            parameters (Iterable[Tensor]): an iterable of Tensors that will have gradients normalized
            max_norm (float or int): max norm of the gradients
        Returns:
            Total norm of the parameters (viewed as a single vector).
        """
        grads = [param for param in self.parameters if param.grad is not None]
        total = float(
            np.sqrt(sum(float((param.grad.numpy() ** 2).sum()) for param in grads))
        )  # Compute the total norm of the gradients

        # If the total norm exceeds the max_norm, scale the gradients down
        if total > max_norm:
            scale = max_norm / (total + 1e-12)
            for param in grads:
                param.grad = Tensor(
                    (param.grad.numpy() * scale).astype(np.float32),
                    device=param.device,
                    requires_grad=False,
                )
        return total


class SGD(Optimizer):

    def __init__(self, parameters: nn.Parameter, rate=0.001):
        """Stochastic Gradient Descent optimizer.
        Args:
            parameters (list of nn.Parameter): The parameters to optimize.
            rate (float): The learning rate.
        """
        self.parameters = parameters
        self.rate = rate

    def step(self):
        for param in self.parameters:
            update = param.value.data - (self.rate * param.value.grad.data)
            param.update(Tensor(update))


class SGDMomentum(Optimizer):

    def __init__(self, parameters: nn.Parameter, rate=0.001, momentum=0.9):
        """SGD with momentum optimizer.
        Args:
            parameters (list of nn.Parameter): The parameters to optimize.
            rate (float): The learning rate.
            momentum (float): The momentum factor.
        """
        self.parameters = parameters
        self.rate = rate
        self.momentum = momentum
        self.v = [Tensor.zeros_like(param.value) for param in parameters]

    def step(self):
        for i, param in enumerate(self.parameters):
            vt = self.momentum * self.v[i].data + param.value.grad.data
            self.v[i] = Tensor(vt)
            update = param.value.data - self.rate * vt
            param.update(Tensor(update))


class RMSprop(Optimizer):

    def __init__(self, parameters: nn.Parameter, rate=0.001, beta=0.9):
        """
        RMSprop optimizer.
        Args:
            parameters (list of nn.Parameter): The parameters to optimize.
            rate (float): The learning rate.
            beta (float): The exponential decay rate for the moving average of squared gradients.
        """
        self.parameters = parameters
        self.g = [Tensor.zeros_like(param.value) for param in parameters]
        self.beta = beta
        self.rate = rate
        self.eps = 1e-5

    def step(self):
        for i, param in enumerate(self.parameters):
            grad = param.value.grad.data
            gt = self.beta * self.g[i].data + (1 - self.beta) * grad**2
            self.g[i] = Tensor(gt)
            update = param.value.data - (self.rate * grad / (np.sqrt(gt) + self.eps))
            param.update(Tensor(update))


class Adam(Optimizer):

    def __init__(
        self, parameters: nn.Parameter, rate=0.001, b1=0.9, b2=0.99, weight_decay=0.0
    ):
        """
        Adam optimizer.
        Args:
            parameters (list of nn.Parameter): The parameters to optimize.
            rate (float): The learning rate.
            b1 (float): The exponential decay rate for the first moment estimates.
            b2 (float): The exponential decay rate for the second moment estimates.
            weight_decay (float): Weight decay (L2 penalty).
        """
        self.parameters = parameters
        self.b1 = b1
        self.b2 = b2
        self.rate = rate
        self.m = [Tensor.zeros_like(param.value) for param in parameters]
        self.v = [Tensor.zeros_like(param.value) for param in parameters]
        self.t = 0
        self.weight_decay = weight_decay

    def step(self):
        self.t += 1
        for i, param in enumerate(self.parameters):
            grad = param.value.grad.data
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data
            mt = self.m[i].data * self.b1 + (1 - self.b1) * grad
            vt = self.v[i].data * self.b2 + (1 - self.b2) * grad**2
            self.m[i] = Tensor(mt)
            self.v[i] = Tensor(vt)
            mh = mt / (1 - self.b1**self.t)
            vh = vt / (1 - self.b2**self.t)
            update = param.value.data - (self.rate * mh / (np.sqrt(vh) + 1e-5))
            param.update(Tensor(update))

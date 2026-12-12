"""Side-by-side comparison of a simple model with and without checkpointing.

Run:
    python -m pytest tests/checkpoint_compare_test.py -q

The test checks two things:
  1. checkpointing does not change the outputs or the gradients;
  2. the checkpointed forward graph retains much less forward state.
"""

import unittest
from copy import deepcopy

import numpy as np

from minigrad import Tensor, nn, checkpoint


class Stack(nn.Module):
    """A simple model: a stack of Linear -> ReLU blocks."""

    def __init__(self, d, depth):
        super().__init__()
        self.layers = [nn.Linear(d, d) for _ in range(depth)]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x).relu()
        return x


def _forward(model, x_numpy, use_checkpoint):
    for p in model.parameters():
        p.grad = None
    x = Tensor(x_numpy.copy(), requires_grad=True)
    y = x
    for layer in model.layers:
        y = checkpoint(layer, y) if use_checkpoint else layer(y)
    return y


def _run(model, x_numpy, use_checkpoint):
    y = _forward(model, x_numpy, use_checkpoint)
    (y * y).mean().backward()
    grads = [p.grad.numpy().copy() for p in model.parameters()]
    return y.numpy().copy(), grads


def _retained_bytes(y):
    """Approximate bytes of forward tensors saved by the autograd graph."""
    total = 0
    seen = set()

    def walk(t):
        nonlocal total
        if id(t) in seen:
            return
        seen.add(id(t))
        ctx = getattr(t, "_ctx", None)
        if ctx is None:
            return
        for saved in getattr(ctx, "saved_tensors", ()):
            total += int(np.prod(saved.shape)) * 4
        for parent in getattr(ctx, "parents", ()):
            walk(parent)

    walk(y)
    return total


class TestCheckpointComparison(unittest.TestCase):
    def setUp(self):
        self.d, self.depth = 32, 8
        np.random.seed(0)
        self.base = Stack(self.d, self.depth)
        self.x = np.random.randn(4, self.d).astype(np.float32)

    def test_same_outputs_and_gradients(self):
        plain = deepcopy(self.base)
        ckpt = deepcopy(self.base)

        y_plain, g_plain = _run(plain, self.x, use_checkpoint=False)
        y_ckpt, g_ckpt = _run(ckpt, self.x, use_checkpoint=True)

        np.testing.assert_allclose(y_plain, y_ckpt, atol=1e-5)

        plain_grads = [g for g in g_plain if g is not None]
        ckpt_grads = [g for g in g_ckpt if g is not None]
        assert len(plain_grads) == len(ckpt_grads)
        for a, b in zip(plain_grads, ckpt_grads):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)

    def test_retains_less_forward_state(self):
        plain = deepcopy(self.base)
        ckpt = deepcopy(self.base)

        y_plain = _forward(plain, self.x, use_checkpoint=False)
        y_ckpt = _forward(ckpt, self.x, use_checkpoint=True)

        plain_bytes = _retained_bytes(y_plain)
        ckpt_bytes = _retained_bytes(y_ckpt)

        # checkpointing keeps only the block boundaries, not the inner graph
        self.assertLess(ckpt_bytes * 2, plain_bytes)

    def test_no_grad_is_a_passthrough(self):
        model = deepcopy(self.base)
        x = Tensor(self.x)
        ref = model(x).numpy()
        with Tensor.no_grad():
            out = checkpoint(model, x)
        assert out._ctx is None
        np.testing.assert_allclose(ref, out.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

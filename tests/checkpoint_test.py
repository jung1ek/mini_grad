import unittest
from copy import deepcopy

import numpy as np

from minigrad import Tensor, nn, checkpoint


class Block(nn.Module):
    def __init__(self, d, dropout=0.0):
        super().__init__()
        self.l1 = nn.Linear(d, 2 * d)
        self.l2 = nn.Linear(2 * d, d)
        self.dropout = dropout

    def forward(self, x):
        h = self.l1(x).relu()
        if self.dropout:
            h = h.dropout(self.dropout)
        return self.l2(h)


class ParamBlock(nn.Module):
    """Uses an externally shared parameter both inside and outside forward."""

    def __init__(self, d, shared):
        super().__init__()
        self.shared = shared

    def forward(self, x):
        return (x @ self.shared).relu()


def _collect(layer, x, mask=None, seed=42):
    for p in layer.parameters():
        p.grad = None
    if x is not None:
        x.grad = None
    np.random.seed(seed)
    y = layer(x, mask) if mask is not None else layer(x)
    (y * y).mean().backward()
    grads = [None if p.grad is None else p.grad.numpy().copy() for p in layer.parameters()]
    return y, grads


def _assert_grads_match(a, b, atol=1e-4):
    assert len(a) == len(b)
    for ga, gb in zip(a, b):
        if ga is None or gb is None:
            assert ga is None and gb is None
        else:
            np.testing.assert_allclose(ga, gb, atol=atol, rtol=1e-3)


class TestCheckpoint(unittest.TestCase):

    def setUp(self):
        self.d = 16
        self.B, self.S = 2, 5
        np.random.seed(123)
        self.base = Block(self.d)
        self.x = np.random.randn(self.B, self.S, self.d).astype(np.float32)

    def test_grad_parity(self):
        l1, l2 = deepcopy(self.base), deepcopy(self.base)
        x1, x2 = Tensor(self.x.copy(), requires_grad=True), Tensor(self.x.copy(), requires_grad=True)

        y1, g1 = _collect(l1, x1)
        y2, g2 = _collect(l2, x2, seed=42)
        # second run must be checkpointed
        for p in l2.parameters():
            p.grad = None
        x2.grad = None
        np.random.seed(42)
        y2 = checkpoint(l2, x2)
        (y2 * y2).mean().backward()
        g2 = [None if p.grad is None else p.grad.numpy().copy() for p in l2.parameters()]

        np.testing.assert_allclose(y1.numpy(), y2.numpy(), atol=1e-5)
        _assert_grads_match(g1, g2)
        np.testing.assert_allclose(x1.grad.numpy(), x2.grad.numpy(), atol=1e-4)

    def test_dropout_determinism(self):
        Tensor.training = True
        try:
            np.random.seed(7)
            base = Block(self.d, dropout=0.5)
            l1, l2 = deepcopy(base), deepcopy(base)
            x1 = Tensor(self.x.copy(), requires_grad=True)
            x2 = Tensor(self.x.copy(), requires_grad=True)

            y1, g1 = _collect(l1, x1, seed=11)

            for p in l2.parameters():
                p.grad = None
            x2.grad = None
            np.random.seed(11)
            y2 = checkpoint(l2, x2)
            (y2 * y2).mean().backward()
            g2 = [None if p.grad is None else p.grad.numpy().copy() for p in l2.parameters()]

            np.testing.assert_allclose(y1.numpy(), y2.numpy(), atol=1e-5)
            _assert_grads_match(g1, g2)
            np.testing.assert_allclose(x1.grad.numpy(), x2.grad.numpy(), atol=1e-4)
        finally:
            Tensor.training = False

    def test_no_grad_path(self):
        layer = deepcopy(self.base)
        x = Tensor(self.x)
        ref = layer(x).numpy()
        with Tensor.no_grad():
            out = checkpoint(layer, x)
        assert out._ctx is None
        np.testing.assert_allclose(ref, out.numpy(), atol=1e-6)

    def test_shared_param_inside_and_outside(self):
        np.random.seed(5)
        shared = nn.Parameter(Tensor.randn(self.d, self.d))
        block = ParamBlock(self.d, shared)

        def run(ckpt):
            shared.grad = None
            t = Tensor(self.x.copy(), requires_grad=True)
            inner = checkpoint(block, t) if ckpt else block(t)
            # shared param also used outside the checkpointed block
            outer = inner @ shared
            (outer * outer).mean().backward()
            return shared.grad.numpy().copy()

        g_plain = run(False)
        g_ckpt = run(True)
        np.testing.assert_allclose(g_plain, g_ckpt, atol=1e-4, rtol=1e-3)

    def test_grads_are_materialized(self):
        # Backward must realize gradients eagerly; otherwise a parameter grad
        # keeps the whole lazy expression graph alive and realizing it later
        # (e.g. in the optimizer) can spike memory.
        layer = deepcopy(self.base)
        x = Tensor(self.x.copy(), requires_grad=True)
        (layer(x) * layer(x)).mean().backward()
        for p in layer.parameters():
            if p.grad is not None:
                assert p.grad.lazydata.realized is not None
        assert x.grad.lazydata.realized is not None

    def test_multi_layer_stack(self):
        np.random.seed(3)
        base = [Block(self.d) for _ in range(3)]
        plain = deepcopy(base)
        ckpt = deepcopy(base)

        x1 = Tensor(self.x.copy(), requires_grad=True)
        x2 = Tensor(self.x.copy(), requires_grad=True)
        y1 = x1
        for layer in plain:
            y1 = layer(y1)
        (y1 * y1).mean().backward()

        y2 = x2
        for layer in ckpt:
            y2 = checkpoint(layer, y2)
        (y2 * y2).mean().backward()

        np.testing.assert_allclose(y1.numpy(), y2.numpy(), atol=1e-5)
        np.testing.assert_allclose(x1.grad.numpy(), x2.grad.numpy(), atol=1e-4)
        for pl, cl in zip(plain, ckpt):
            _assert_grads_match(
                [None if p.grad is None else p.grad.numpy() for p in pl.parameters()],
                [None if p.grad is None else p.grad.numpy() for p in cl.parameters()],
            )


def _gpu_available():
    try:
        import pyopencl as cl

        return len(
            sum([p.get_devices(cl.device_type.GPU) for p in cl.get_platforms()], [])
        ) > 0
    except Exception:
        return False


class _GPULinear(nn.Module):
    def __init__(self, d, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((d, d), dtype=np.float32)
        self.w = nn.Parameter(Tensor(w).to("gpu"))

    def forward(self, x):
        return (x @ self.w).relu()


@unittest.skipUnless(_gpu_available(), "no GPU device available")
class TestCheckpointGPU(unittest.TestCase):

    def test_gpu_grad_parity(self):
        d = 32
        base = _GPULinear(d, seed=0)
        xb = np.random.default_rng(1).standard_normal((4, 8, d), dtype=np.float32)

        l1, l2 = deepcopy(base), deepcopy(base)
        x1 = Tensor(xb.copy(), requires_grad=True).to("gpu")
        x2 = Tensor(xb.copy(), requires_grad=True).to("gpu")

        y1 = l1(x1)
        (y1 * y1).mean().backward()
        g1, xg1 = l1.w.grad.numpy().copy(), x1.grad.numpy().copy()

        print(type(l2))
        y2 = checkpoint(l2, x2)
        (y2 * y2).mean().backward()
        g2, xg2 = l2.w.grad.numpy().copy(), x2.grad.numpy().copy()

        np.testing.assert_allclose(y1.numpy(), y2.numpy(), atol=1e-5)
        np.testing.assert_allclose(g1, g2, atol=1e-4, rtol=1e-3)
        np.testing.assert_allclose(xg1, xg2, atol=1e-4, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()

"""GPU parity tests for the operations needed by ViT, ResNet and DQN.

These are deliberately *operation-level* tests (not end-to-end model tests):

* ViT: layer norm, gelu (already covered elsewhere), softmax/masked-fill,
  embedding/gather, dropout, strided patch-embedding conv, cross entropy.
* ResNet: conv2d with bias / large stride, max/avg pooling, global average
  pooling, batch-norm math built from mean/var/sqrt, flatten+linear, cat.
* DQN: linear/relu (covered elsewhere), MSE regression loss, max along an axis,
  gather for action selection, detach/no_grad target networks, optimizers,
  state_dict / save-load / deepcopy device preservation.
"""

import copy
import os
import tempfile
import unittest

import numpy as np
import torch

import minigrad
from minigrad import Tensor, nn, optim

GPU = minigrad.gpu_available()
TORCH_DEV = "cuda" if torch.cuda.is_available() else "cpu"
skip_gpu = unittest.skipUnless(GPU, "OpenCL GPU not available")


def check_ops(
    arrays,
    my_fxn,
    torch_fxn,
    atol=1e-4,
    rtol=1e-3,
    grad=True,
    grad_atol=1e-4,
    grad_rtol=1e-3,
    requires_grad=None,
):
    """Compare ``my_fxn`` on GPU tensors against ``torch_fxn`` on host/GPU."""
    if requires_grad is None:
        requires_grad = [True] * len(arrays)
    mt = [
        Tensor(a.copy(), requires_grad=r).to("gpu")
        for a, r in zip(arrays, requires_grad)
    ]
    tt = [
        torch.tensor(a.copy(), requires_grad=r, device=TORCH_DEV)
        for a, r in zip(arrays, requires_grad)
    ]

    out = my_fxn(*mt)
    ref = torch_fxn(*tt)
    np.testing.assert_allclose(
        out.numpy(), ref.detach().cpu().numpy(), atol=atol, rtol=rtol
    )

    if not grad:
        return
    out.square().mean().backward()
    ref.square().mean().backward()
    for mine, their in zip(mt, tt):
        if their.grad is None:
            continue
        np.testing.assert_allclose(
            mine.grad.numpy(),
            their.grad.detach().cpu().numpy(),
            atol=grad_atol,
            rtol=grad_rtol,
        )


@skip_gpu
class TestLayerNorm(unittest.TestCase):
    def test_layer_norm(self):
        x = np.random.RandomState(0).randn(2, 5, 8).astype(np.float32)
        check_ops(
            [x],
            lambda x: x.layer_norm(),
            lambda x: torch.nn.functional.layer_norm(x, (8,)),
            atol=1e-5,
        )

    def test_layer_norm_affine(self):
        rng = np.random.RandomState(1)
        x = rng.randn(2, 5, 8).astype(np.float32)
        gamma = rng.randn(8).astype(np.float32)
        beta = rng.randn(8).astype(np.float32)
        check_ops(
            [x, gamma, beta],
            lambda x, g, b: x.layer_norm() * g + b,
            lambda x, g, b: torch.nn.functional.layer_norm(x, (8,)) * g + b,
            atol=1e-4,
            grad_atol=2e-4,
        )


@skip_gpu
class TestPooling(unittest.TestCase):
    def test_max_pool2d(self):
        for k in [(2, 2), (3, 3)]:
            x = np.random.RandomState(k[0]).randn(2, 3, 9, 9).astype(np.float32)
            check_ops(
                [x],
                lambda x, k=k: x.max_pool2d(k),
                lambda x, k=k: torch.nn.functional.max_pool2d(x, k),
                atol=1e-5,
            )

    def test_avg_pool2d(self):
        for k in [(2, 2), (3, 3)]:
            x = np.random.RandomState(k[1]).randn(2, 3, 9, 9).astype(np.float32)
            check_ops(
                [x],
                lambda x, k=k: x.avg_pool2d(k),
                lambda x, k=k: torch.nn.functional.avg_pool2d(x, k),
                atol=1e-5,
            )

    def test_global_avg_pool_and_flatten(self):
        # ResNet head: global average pool + flatten.
        x = np.random.RandomState(2).randn(2, 4, 5, 5).astype(np.float32)
        check_ops(
            [x],
            lambda x: x.mean(axis=(2, 3)).flatten(1),
            lambda x: x.mean(dim=(2, 3)).flatten(1),
            atol=1e-5,
        )

    def test_var_std_multi_axis(self):
        # Batch-norm primitives: variance/std over (N, H, W) with keepdim.
        x = np.random.RandomState(3).randn(2, 4, 5, 5).astype(np.float32)
        check_ops(
            [x],
            lambda x: x.var(axis=(2, 3), keepdim=True).sqrt(),
            lambda x: x.var(dim=(2, 3), keepdim=True, unbiased=False).sqrt(),
            atol=1e-5,
            grad_atol=2e-4,
        )


@skip_gpu
class TestBatchNormMath(unittest.TestCase):
    def test_batch_norm_primitives(self):
        # ResNet BatchNorm2d (train mode) expressed with framework primitives.
        rng = np.random.RandomState(4)
        x = rng.randn(2, 4, 5, 5).astype(np.float32)
        gamma = rng.randn(4).astype(np.float32)
        beta = rng.randn(4).astype(np.float32)

        def mine(x, g, b):
            mu = x.mean(axis=(0, 2, 3), keepdim=True)
            var = x.var(axis=(0, 2, 3), keepdim=True)
            return (
                (x - mu).div((var + 1e-5).sqrt()) * g.reshape(1, -1, 1, 1)
                + b.reshape(1, -1, 1, 1)
            )

        check_ops(
            [x, gamma, beta],
            mine,
            lambda x, g, b: torch.nn.functional.batch_norm(
                x, None, None, g, b, True, 0.1, 1e-5
            ),
            atol=1e-4,
            grad_atol=5e-4,
        )


@skip_gpu
class TestConv(unittest.TestCase):
    def test_conv2d_bias(self):
        rng = np.random.RandomState(5)
        x = rng.randn(2, 3, 9, 9).astype(np.float32)
        w = rng.randn(4, 3, 3, 3).astype(np.float32)
        b = rng.randn(4).astype(np.float32)
        check_ops(
            [x, w, b],
            lambda x, w, b: x.conv2d(w, bias=b, padding=1),
            lambda x, w, b: torch.nn.functional.conv2d(x, w, b, padding=1),
            atol=1e-3,
            grad_atol=1e-3,
        )

    def test_conv2d_patch_embedding(self):
        # ViT patch embedding: kernel_size == stride == patch.
        rng = np.random.RandomState(6)
        x = rng.randn(2, 3, 16, 16).astype(np.float32)
        w = rng.randn(8, 3, 4, 4).astype(np.float32)
        check_ops(
            [x, w],
            lambda x, w: x.conv2d(w, stride=4),
            lambda x, w: torch.nn.functional.conv2d(x, w, stride=4),
            atol=1e-3,
            grad_atol=1e-3,
        )

    def test_conv2d_1x1(self):
        # ResNet bottleneck 1x1 projections.
        rng = np.random.RandomState(7)
        x = rng.randn(2, 6, 7, 7).astype(np.float32)
        w = rng.randn(4, 6, 1, 1).astype(np.float32)
        b = rng.randn(4).astype(np.float32)
        check_ops(
            [x, w, b],
            lambda x, w, b: x.conv2d(w, bias=b),
            lambda x, w, b: torch.nn.functional.conv2d(x, w, b),
            atol=1e-3,
            grad_atol=1e-3,
        )


@skip_gpu
class TestAttentionOps(unittest.TestCase):
    def test_masked_fill_broadcast(self):
        rng = np.random.RandomState(8)
        x = rng.randn(2, 2, 3, 3).astype(np.float32)
        mask = np.triu(np.ones((3, 3), dtype=np.bool_), k=1)[None, None]
        check_ops(
            [x, mask.astype(np.float32)],
            lambda x, m: x.masked_fill_(
                Tensor(m.numpy() > 0.5, dtype=np.bool_, requires_grad=False), -1e9
            ),
            lambda x, m: x.masked_fill(m > 0.5, -1e9),
            atol=1e-5,
            requires_grad=[True, False],
        )

    def test_max_keepdim_softmax(self):
        # Softmax subtracts a max along the last axis; check axis reduce+keepdim.
        x = np.random.RandomState(9).randn(3, 5, 7).astype(np.float32)
        check_ops(
            [x],
            lambda x: x.max(axis=-1, keepdim=True),
            lambda x: x.max(dim=-1, keepdim=True).values,
            atol=1e-5,
        )


@skip_gpu
class TestLosses(unittest.TestCase):
    def test_cross_entropy_index_targets(self):
        rng = np.random.RandomState(10)
        logits = rng.randn(4, 7).astype(np.float32)
        targets = np.array([1, 0, 6, 3], dtype=np.int64)
        loss = nn.CrossEntropyLoss()

        def mine(l):
            return loss.forward(l, Tensor(targets, dtype=np.int64))

        check_ops(
            [logits],
            mine,
            lambda l: torch.nn.functional.cross_entropy(
                l, torch.tensor(targets, device=TORCH_DEV)
            ),
            atol=1e-5,
            grad_atol=2e-4,
        )

    def test_cross_entropy_ignore_index(self):
        rng = np.random.RandomState(11)
        logits = rng.randn(4, 7).astype(np.float32)
        targets = np.array([1, -100, 6, 3], dtype=np.int64)
        loss = nn.CrossEntropyLoss(ignore_index=-100)

        def mine(l):
            return loss.forward(l, Tensor(targets, dtype=np.int64))

        check_ops(
            [logits],
            mine,
            lambda l: torch.nn.functional.cross_entropy(
                l, torch.tensor(targets, device=TORCH_DEV), ignore_index=-100
            ),
            atol=1e-5,
            grad_atol=2e-4,
        )

    def test_cross_entropy_one_hot_targets(self):
        rng = np.random.RandomState(12)
        logits = rng.randn(4, 7).astype(np.float32)
        onehot = np.eye(7, dtype=np.float32)[np.array([1, 0, 6, 3])]
        loss = nn.CrossEntropyLoss()
        check_ops(
            [logits, onehot],
            lambda l, y: loss.forward(l, y),
            lambda l, y: torch.nn.functional.cross_entropy(l, y.argmax(-1)),
            atol=1e-5,
            grad_atol=2e-4,
            requires_grad=[True, False],
        )

    def test_mse_loss(self):
        # DQN value regression loss.
        rng = np.random.RandomState(13)
        a = rng.randn(4, 3).astype(np.float32)
        b = rng.randn(4, 3).astype(np.float32)
        check_ops(
            [a, b],
            lambda a, b: (a - b).square().mean(),
            lambda a, b: ((a - b) ** 2).mean(),
            atol=1e-6,
        )


@skip_gpu
class TestIndexingOps(unittest.TestCase):
    def test_gather_dim0(self):
        # DQN: gather the Q-values of the chosen actions.
        rng = np.random.RandomState(14)
        table = rng.randn(10, 4).astype(np.float32)
        idx = rng.randint(0, 10, size=(3, 2)).astype(np.int64)
        check_ops(
            [table],
            lambda t: t.gather(0, idx),
            lambda t: t[torch.tensor(idx, device=TORCH_DEV)],
            atol=1e-5,
            grad_atol=2e-4,
        )

    def test_max_axis(self):
        # DQN: greedy action value, max over the action axis.
        x = np.random.RandomState(15).randn(4, 6).astype(np.float32)
        check_ops(
            [x],
            lambda x: x.max(axis=-1),
            lambda x: x.max(dim=-1).values,
            atol=1e-5,
        )

    def test_embedding_module(self):
        # ViT token embedding: gather + embedding gradient.
        rng = np.random.RandomState(16)
        vocab, d_model, batch, seq = 20, 8, 3, 5
        weights = rng.randn(vocab, d_model).astype(np.float32)
        ids = rng.randint(0, vocab, size=(batch, seq))

        emb = nn.Embedding(vocab, d_model)
        emb.embedding = nn.Parameter(Tensor(weights.copy()))
        emb.to("gpu")
        ref_w = torch.tensor(weights.copy(), requires_grad=True, device=TORCH_DEV)

        out = emb(Tensor(ids))
        ref = ref_w[torch.tensor(ids, device=TORCH_DEV)]
        np.testing.assert_allclose(
            out.numpy(), ref.detach().cpu().numpy(), atol=1e-5
        )

        out.square().mean().backward()
        ref.square().mean().backward()
        np.testing.assert_allclose(
            emb.embedding.grad.numpy(),
            ref_w.grad.detach().cpu().numpy(),
            atol=2e-4,
        )


@skip_gpu
class TestDropout(unittest.TestCase):
    def test_dropout_train_and_eval(self):
        old = getattr(Tensor, "training", False)
        try:
            rng = np.random.RandomState(17)
            x = rng.randn(4, 5).astype(np.float32)
            mt = Tensor(x.copy(), requires_grad=True).to("gpu")

            Tensor.training = True
            out = mt.dropout(0.5)
            arr = out.numpy()
            kept = arr != 0
            np.testing.assert_allclose(arr[kept], x[kept] * 2, atol=1e-6)

            out.sum().backward()
            grad = mt.grad.numpy()
            np.testing.assert_allclose(grad[kept], np.full(kept.sum(), 2.0), atol=1e-6)
            self.assertTrue((grad[~kept] == 0).all())

            Tensor.training = False
            np.testing.assert_allclose(mt.dropout(0.5).numpy(), x, atol=1e-6)
        finally:
            Tensor.training = old


@skip_gpu
class TestCat(unittest.TestCase):
    def test_cat(self):
        rng = np.random.RandomState(18)
        a = rng.randn(2, 3).astype(np.float32)
        b = rng.randn(2, 4).astype(np.float32)
        check_ops(
            [a, b],
            lambda a, b: a.cat(b, dim=1),
            lambda a, b: torch.cat([a, b], dim=1),
            atol=1e-5,
        )
        c = rng.randn(4, 3).astype(np.float32)
        d = rng.randn(1, 3).astype(np.float32)
        check_ops(
            [c, d],
            lambda c, d: c.cat(d, dim=0),
            lambda c, d: torch.cat([c, d], dim=0),
            atol=1e-5,
        )


@skip_gpu
class TestOptimizers(unittest.TestCase):
    def test_optimizers_match_cpu_and_keep_device(self):
        for opt_cls in (optim.SGD, optim.SGDMomentum, optim.RMSprop, optim.Adam):
            w0 = np.random.RandomState(19).randn(5, 3).astype(np.float32)
            cpu_param = nn.Parameter(Tensor(w0.copy()))
            gpu_param = nn.Parameter(Tensor(w0.copy()).to("gpu"))
            cpu_opt = opt_cls([cpu_param], rate=0.01)
            gpu_opt = opt_cls([gpu_param], rate=0.01)

            for step in range(4):
                grad = (
                    np.random.RandomState(100 + step).randn(5, 3).astype(np.float32)
                    * 0.1
                )
                cpu_param.grad = Tensor(grad.copy())
                gpu_param.grad = Tensor(grad.copy()).to("gpu")
                cpu_opt.step()
                gpu_opt.step()

            np.testing.assert_allclose(
                cpu_param.numpy(), gpu_param.numpy(), atol=1e-5, rtol=1e-5
            )
            self.assertEqual(gpu_param.device, "gpu", opt_cls.__name__)

            gpu_opt.zero_grad()
            self.assertIsNone(gpu_param.grad)


@skip_gpu
class TestDeviceState(unittest.TestCase):
    def test_state_dict_roundtrip(self):
        np.random.seed(20)
        m = nn.Linear(8, 4)
        m.to("gpu")
        state = m.state_dict()
        for name, value in state["params"].items():
            self.assertEqual(value.device, "gpu", name)
        saved = {k: v.numpy().copy() for k, v in state["params"].items()}

        for _, p in m.named_parameters():
            p.assign(Tensor(np.zeros_like(p.numpy()), device="gpu"))
        m.load_state_dict(state)

        for name, p in m.named_parameters():
            np.testing.assert_allclose(p.numpy(), saved[name], atol=1e-6)
            self.assertEqual(p.device, "gpu", name)

    def test_save_load_gpu(self):
        np.random.seed(21)
        m = nn.Linear(8, 4)
        m.to("gpu")
        clone = copy.deepcopy(m)
        for _, p in clone.named_parameters():
            p.assign(Tensor(np.zeros_like(p.numpy()), device="gpu"))

        fd, path = tempfile.mkstemp(suffix=".pkl")
        os.close(fd)
        try:
            minigrad.save(m, path)
            minigrad.load(path, clone)
        finally:
            os.remove(path)

        for (name, p), (_, q) in zip(m.named_parameters(), clone.named_parameters()):
            np.testing.assert_allclose(p.numpy(), q.numpy(), atol=1e-6)
            self.assertEqual(q.device, "gpu", name)

    def test_deepcopy_gpu(self):
        # DQN target network: deepcopy must keep tensors on the device.
        np.random.seed(22)
        m = nn.Linear(8, 4)
        m.to("gpu")
        clone = copy.deepcopy(m)
        for _, p in clone.named_parameters():
            self.assertEqual(p.device, "gpu")

    def test_no_grad_and_detach(self):
        x = np.random.RandomState(23).randn(3, 4).astype(np.float32)
        mt = Tensor(x.copy(), requires_grad=True).to("gpu")

        with Tensor.no_grad():
            y = mt * 2
        self.assertFalse(y.requires_grad)

        detached = mt.detach()
        self.assertEqual(detached.device, "gpu")
        self.assertFalse(detached.requires_grad)

        (detached * 2).sum().backward()
        self.assertIsNone(mt.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)

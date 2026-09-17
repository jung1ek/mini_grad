import numpy as np
import torch
import unittest
from minigrad.tensor import Tensor
from minigrad import nn


def _gpu_available():
    try:
        import minigrad.llops.ops_gpu  # noqa: F401

        return True
    except Exception:
        return False


class TestGather(unittest.TestCase):
    def setUp(self):
        np.random.seed(32)

    def test_gather_dim0_forward(self):
        table = np.random.randn(8, 4).astype(np.float32)
        idx = np.array([[1, 3], [5, 7]], dtype=np.int64)
        mt = Tensor(table, requires_grad=True)
        out = mt.gather(0, Tensor(idx))
        self.assertEqual(out.shape, (2, 2, 4))
        np.testing.assert_allclose(out.numpy(), table[idx], atol=1e-5)

    def test_gather_negative_indices(self):
        table = np.random.randn(6, 3).astype(np.float32)
        idx = np.array([0, -1, -2], dtype=np.int64)
        out = Tensor(table).gather(0, Tensor(idx))
        np.testing.assert_allclose(out.numpy(), table[[0, -1, -2]], atol=1e-5)

    def test_gather_repeated_indices(self):
        table = np.random.randn(5, 3).astype(np.float32)
        idx = np.array([2, 0, 2, 2, 1], dtype=np.int64)
        mt = Tensor(table, requires_grad=True)
        out = mt.gather(0, Tensor(idx))
        np.testing.assert_allclose(out.numpy(), table[idx], atol=1e-5)
        out.square().mean().backward()
        expected = np.zeros_like(table)
        denom = out.size()
        for c in idx.tolist():  # repeated indices accumulate into the same row
            expected[c] += 2 * table[c] / denom
        np.testing.assert_allclose(mt.grad.numpy(), expected, atol=1e-5)

    def test_gather_repeated_vs_torch(self):
        table = np.random.randn(7, 4).astype(np.float32)
        idx = np.array([[1, 2, 2, 3], [0, 0, 5, 6]], dtype=np.int64)
        mt = Tensor(table, requires_grad=True)
        tt = torch.tensor(table, requires_grad=True)
        ti = torch.tensor(idx)
        out_m = mt.gather(0, Tensor(idx))
        out_t = tt[ti]  # advanced/embedding-style indexing
        np.testing.assert_allclose(out_m.numpy(), out_t.detach().numpy(), atol=1e-5)
        out_m.square().mean().backward()
        out_t.square().mean().backward()
        np.testing.assert_allclose(mt.grad.numpy(), tt.grad.numpy(), atol=1e-5)

    def test_gather_dim1(self):
        # gather along a non-zero dim: other source dims become trailing (embedding semantics)
        table = np.random.randn(4, 6).astype(np.float32)
        idx = np.random.randint(0, 6, size=(4, 3))
        out = Tensor(table).gather(1, Tensor(idx.astype(np.int64)))
        expected = table.T[idx]  # (4, 3, 4)
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)

    def test_getitem_tensor_dispatch(self):
        table = np.random.randn(10, 5).astype(np.float32)
        idx = np.array([9, 4, 4, 1], dtype=np.int32)
        out = Tensor(table)[Tensor(idx)]
        np.testing.assert_allclose(out.numpy(), table[idx], atol=1e-5)

    def test_gather_errors(self):
        t = Tensor(np.zeros((4, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            t.gather(0, Tensor(np.array([0.5, 1.0], dtype=np.float32)))
        with self.assertRaises(IndexError):
            t.gather(0, Tensor(np.array([0, 4], dtype=np.int64)))
        with self.assertRaises(IndexError):
            t.gather(0, Tensor(np.array([-5, 1], dtype=np.int64)))

    def test_embedding_uses_gather(self):
        vocab, d_model, batch, seq = 20, 8, 3, 5
        np.random.seed(7)
        vals = np.random.randn(vocab, d_model).astype(np.float32)
        ids = np.random.randint(0, vocab, size=(batch, seq))
        me = Tensor(vals, requires_grad=True)
        te = torch.tensor(vals, requires_grad=True)

        emb = nn.Embedding(vocab, d_model)
        emb.embedding = nn.Parameter(me)
        out_m = emb(Tensor(ids))
        out_t = te[torch.tensor(ids)]
        self.assertEqual(out_m.shape, (batch, seq, d_model))
        np.testing.assert_allclose(out_m.numpy(), out_t.detach().numpy(), atol=1e-5)

        out_m.square().mean().backward()
        out_t.square().mean().backward()
        np.testing.assert_allclose(me.grad.numpy(), te.grad.numpy(), atol=1e-5)


class TestSetItem(unittest.TestCase):
    def setUp(self):
        np.random.seed(32)

    def _ref(self, key, value, shape=(5, 7)):
        x = np.random.randn(*shape).astype(np.float32)
        xs = x.copy()
        xs[key] = value
        t = Tensor(x, requires_grad=True)
        t[key] = Tensor(np.asarray(value, dtype=np.float32))
        return xs, t.numpy()

    def test_int_scalar(self):
        xs, out = self._ref((2, 3), 5.0, (6, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_raw_slice(self):
        vals = np.random.randn(6, 3).astype(np.float32)
        xs, out = self._ref((slice(None), slice(2, 5)), vals, (6, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_row(self):
        vals = np.random.randn(7).astype(np.float32)
        xs, out = self._ref((1,), vals, (5, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_step0(self):
        vals = np.random.randn(5, 4).astype(np.float32)
        xs, out = self._ref((slice(None), slice(0, None, 2)), vals, (5, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_step1(self):
        vals = np.random.randn(5, 3).astype(np.float32)
        xs, out = self._ref((slice(None), slice(1, None, 2)), vals, (5, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_ellipsis_step0(self):
        vals = np.random.randn(2, 4, 5).astype(np.float32)
        xs, out = self._ref((Ellipsis, slice(0, None, 2)), vals, (2, 4, 9))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_ellipsis_step1(self):
        vals = np.random.randn(2, 4, 4).astype(np.float32)
        xs, out = self._ref((Ellipsis, slice(1, None, 2)), vals, (2, 4, 9))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_broadcast_rhs(self):
        row = np.random.randn(4).astype(np.float32)
        xs, out = self._ref((slice(None), slice(0, None, 2)), row, (5, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_reverse_slice(self):
        vals = np.random.randn(7).astype(np.float32)
        xs, out = self._ref((slice(None, None, -1),), vals, (7,))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_full_assign(self):
        vals = np.random.randn(5, 7).astype(np.float32)
        xs, out = self._ref((slice(None),), vals, (5, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_scalar_fill(self):
        xs, out = self._ref((slice(None), slice(2, 5)), 3.0, (6, 7))
        np.testing.assert_allclose(out, xs, atol=1e-5)

    def test_rope_pe_build(self):
        # classic RoPE construction pattern
        seq_len, head_dim = 12, 8
        pe = np.zeros((seq_len, head_dim), dtype=np.float32)
        pos = np.arange(seq_len, dtype=np.float32)
        freq = 1.0 / (10000.0 ** (np.arange(0, head_dim // 2, dtype=np.float32) / head_dim))
        t_freq = torch.tensor(freq)
        t_pe = torch.zeros(seq_len, head_dim)
        t_pe[:, 0::2] = torch.sin(torch.outer(torch.tensor(pos), t_freq))
        t_pe[:, 1::2] = torch.cos(torch.outer(torch.tensor(pos), t_freq))
        pe[:, 0::2] = np.sin(np.outer(pos, freq))
        pe[:, 1::2] = np.cos(np.outer(pos, freq))

        m_pe = Tensor.zeros(seq_len, head_dim, requires_grad=True)
        m_pe[:, 0::2] = Tensor(np.sin(np.outer(pos, freq)).astype(np.float32))
        m_pe[:, 1::2] = Tensor(np.cos(np.outer(pos, freq)).astype(np.float32))
        np.testing.assert_allclose(m_pe.numpy(), pe, atol=1e-5)
        np.testing.assert_allclose(m_pe.numpy(), t_pe.numpy(), atol=1e-5)

    def test_setitem_errors(self):
        t = Tensor(np.zeros((4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            t[0] = Tensor(np.ones((5, 1), dtype=np.float32))
        with self.assertRaises(IndexError):
            t[0, 0, 0] = Tensor([1.0])
        t3 = Tensor(np.zeros((4, 6, 6), dtype=np.float32))
        with self.assertRaises(NotImplementedError):
            t3[:, 0:3, 0:3] = Tensor(np.ones((4, 3, 3), dtype=np.float32))
        with self.assertRaises(IndexError):
            t3[0, 7] = Tensor([1.0])

    @unittest.skipUnless(_gpu_available(), "GPU backend not available")
    def test_gpu_setitem(self):
        x = np.random.randn(5, 7).astype(np.float32)
        vals = np.random.randn(5, 4).astype(np.float32)
        xs = x.copy()
        xs[:, 0::2] = vals
        t = Tensor(x, device="gpu")
        t[:, 0::2] = Tensor(vals, device="gpu")
        np.testing.assert_allclose(t.numpy(), xs, atol=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
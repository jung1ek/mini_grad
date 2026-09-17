import numpy as np
import torch
import unittest
from minigrad.tensor import Tensor

E = Ellipsis


def _make(shape, requires_grad=True, device="cpu"):
    a = (np.random.random(shape).astype(np.float32) + 0.5) * 3
    return a, Tensor(a.copy(), requires_grad=requires_grad, device=device)


def _torch_idx(t, expr, neg_step=False):
    if neg_step:
        return None  # torch does not allow negative step slices
    return t[expr]


def _check_fwd_and_grad(expr, shape, device="cpu"):
    """Compare values + gradients vs NumPy forward and NumPy mask reference
    gradients (torch rejects negative steps, so everything is checked against
    Numeric references which is exact for these linear-index cases)."""
    a, mt = _make(shape, device=device)
    ref = a[expr]
    refgrad = np.zeros_like(a)
    refgrad[expr] = 2 * ref

    out = mt[expr]
    np.testing.assert_allclose(
        out.realize().numpy(), ref, rtol=1e-3, atol=1e-5, err_msg=f"fwd {expr}"
    )
    (out * out).sum().backward()
    np.testing.assert_allclose(
        mt.grad.realize().numpy(),
        refgrad,
        rtol=1e-3,
        atol=1e-5,
        err_msg=f"grad {expr}",
    )


def _check_vs_torch(expr, shape, device="cpu"):
    """Compare against torch when torch supports the index (positive steps)."""
    a, mt = _make(shape, device=device)
    tt = torch.tensor(a.copy(), requires_grad=True)
    out = tt[expr]
    out.square().mean().backward()
    ret = mt[expr]
    ret.square().mean().backward()
    np.testing.assert_allclose(
        ret.realize().numpy(), out.detach().numpy(), rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        mt.grad.realize().numpy(), tt.grad.numpy(), rtol=1e-3, atol=1e-4
    )


def _gpu_available():
    try:
        Tensor(np.zeros(1, dtype=np.float32), device="gpu").realize()
        return True
    except Exception:
        return False


class TestIndexing(unittest.TestCase):
    S = (4, 5, 6)
    SOLID = (
        (1,), (2,), (-1,), (-2,),
        (slice(1, 4),), (slice(0, 5, 1),), (slice(2, 4),), (slice(-4, 4),),
        (slice(None),),
        (slice(None, None, 2),), (slice(1, None, 2),), (slice(2, None, 3),),
        (slice(1, 4, 2),),
    )

    def test_forward_values(self):
        a, mt = _make(self.S)
        for expr in self.SOLID:
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    def test_forward_ellipsis_newaxis(self):
        a, mt = _make(self.S)
        for expr in (
            (E,), (slice(1, 3), E), (E, slice(1, 3)),
            (1, E), (E, 2), (E, slice(None, None, 2)),
            (None,), (slice(None), None), (slice(None), None, slice(None)),
            (None, E), (E, None), (None, slice(1, 3), 2),
            (1, None, slice(1, 3)), (slice(1, 3), 2, None),
        ):
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    def test_forward_neg_step(self):
        a, mt = _make(self.S)
        for expr in (
            (slice(None, None, -1),),
            (slice(None, None, -2),),
            (slice(4, 0, -2), slice(None, None, -1)),
            (slice(3, None, -1),),
            (slice(5, 1, -2),),
            (E, slice(None, None, -1)),
            (E, slice(3, None, -1)),
            (slice(None, None, -1), slice(None, None, -1)),
            (E, slice(6, None, -3)),
        ):
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    def test_forward_mixed(self):
        a, mt = _make(self.S)
        for expr in (
            (1, 2, 3), (0, slice(None), slice(None)),
            (slice(1, 4), 2, slice(None, None, 2)),
            (1, slice(None, None, 2), slice(2, 5)),
            (None, 1, slice(1, 3), None),
            (slice(1, 3), None, 2),
        ):
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    def test_forward_clamped_bounds(self):
        # out-of-range / clamped bounds behave like python slicing
        a, mt = _make(self.S)
        for expr in (
            (slice(-100, 2),), (slice(2, 100),), (slice(100, 200),),
            (slice(0, 0),), (slice(1, 1),), (slice(-10, 0),),
            (slice(None, None, -100),), (slice(100, 200, -1),),
        ):
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    def test_autograd_positive_steps(self):
        # torch-comparable positive-step indexing: values + gradients.
        for expr in (
            (1,), (2,), (-1,), (slice(1, 4),), (slice(None, None, 2),),
            (slice(1, None, 2),), (E, slice(None, None, 2)),
            (E, slice(1, None, 2)), (slice(1, 3), 2, slice(None, None, 2)),
            (1, slice(None, None, 2), 2),
        ):
            self.subTest(expr=expr)
            _check_vs_torch(expr, self.S)

    def test_autograd_ellipsis_newaxis(self):
        for expr in (
            (E,), (slice(1, 3), E), (E, slice(1, 3)),
            (1, E), (E, 2), (1, 2, 3),
            (None,), (slice(None), None), (None, E), (E, None),
            (None, slice(1, 3), 2), (slice(1, 3), 2, None),
            (None, slice(1, 3), None, 2), (1, None, slice(1, 3)),
        ):
            self.subTest(expr=expr)
            _check_vs_torch(expr, self.S)

    def test_autograd_neg_step(self):
        # negative steps rejected by torch; compare vs NumPy mask gradients.
        for expr in (
            (slice(None, None, -1),), (slice(None, None, -2),),
            (slice(4, 0, -2), slice(None, None, -1)),
            (slice(3, None, -1), slice(None, None, 2)),
            (E, slice(None, None, -1)), (E, slice(3, None, -1)),
            (slice(5, 1, -2), 2, slice(None, None, -2)),
            (slice(None, None, -1), slice(None, None, -1)),
        ):
            self.subTest(expr=expr)
            _check_fwd_and_grad(expr, self.S)

    def test_autograd_mixed(self):
        for expr in (
            (1, 2, 3), (1, 2), (slice(None, None, 2), 2),
            (None, 1, slice(1, 3)), (slice(1, 4), 2, None),
        ):
            self.subTest(expr=expr)
            _check_vs_torch(expr, self.S)

    def test_error_cases(self):
        _, mt = _make(self.S, requires_grad=False)
        with self.assertRaises(IndexError):
            mt[5]
        with self.assertRaises(IndexError):
            mt[-5]
        with self.assertRaises(IndexError):
            mt[1, 2, 3, 4]
        with self.assertRaises(IndexError):
            mt[E, E]
        with self.assertRaises(IndexError):
            mt[1.5]
        with self.assertRaises(IndexError):
            mt[True]
        with self.assertRaises(ValueError):
            mt[slice(None, None, 0)]

    def test_empty_slices_shape(self):
        _, mt = _make(self.S, requires_grad=False)
        for expr, want in (
            ((slice(0, 0),), (0, 5, 6)),
            ((slice(100, 200),), (0, 5, 6)),
            ((slice(None, None, -100),), (1, 5, 6)),
            ((slice(0, 0), 1, 2), (0,)),
            ((slice(1, 1),), (0, 5, 6)),
        ):
            got = mt[expr].shape
            self.assertEqual(got, want, msg=f"{expr}: {got} != {want}")

    @unittest.skipUnless(_gpu_available(), "OpenCL GPU not available")
    def test_gpu_forward(self):
        a, mt = _make(self.S, requires_grad=False, device="gpu")
        for expr in self.SOLID + (
            (slice(None, None, -1),), (slice(4, 0, -2),),
            (E, slice(None, None, 2)), (None, slice(1, 3), 2),
            (slice(1, 3), 2, None), (1, None, slice(1, 3)),
        ):
            np.testing.assert_allclose(
                mt[expr].realize().numpy(), a[expr], err_msg=str(expr)
            )

    @unittest.skipUnless(_gpu_available(), "OpenCL GPU not available")
    def test_gpu_autograd_positive(self):
        for expr in (
            (1, 2, 3), (slice(1, 4),), (slice(None, None, 2),),
            (E, slice(None, None, 2)), (slice(1, 3), 2, slice(None, None, 2)),
            (None, slice(1, 3), 2), (slice(1, 3), 2, None),
        ):
            self.subTest(expr=expr)
            _check_fwd_and_grad(expr, self.S, device="gpu")


if __name__ == "__main__":
    unittest.main()
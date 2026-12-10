import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.lr_scheduler import CosineAnnealingWarmLR
from minigrad import nn, optim
from minigrad.tensor import Tensor


class RecordingOptimizer(optim.Optimizer):
    """Minimal optimizer that only records step() calls and the active rate."""

    def __init__(self, rate=0.0):
        self.rate = rate
        self.step_calls = 0
        self.rates_seen = []

    def step(self):
        self.step_calls += 1
        self.rates_seen.append(self.rate)


class TestCosineAnnealingWarmLR(unittest.TestCase):

    def setUp(self):
        self.optimizer = RecordingOptimizer()
        self.T_max = 100
        self.warmups = 10
        self.lr_max = 1.0
        self.scheduler = CosineAnnealingWarmLR(
            self.optimizer,
            T_max=self.T_max,
            lr_max=self.lr_max,
            warmups=self.warmups,
        )

    # -- construction -----------------------------------------------------

    def test_init_stores_configuration(self):
        self.assertIs(self.scheduler.optimizer, self.optimizer)
        self.assertEqual(self.scheduler.T_max, self.T_max)
        self.assertEqual(self.scheduler.lr_max, self.lr_max)
        self.assertEqual(self.scheduler.warmups, self.warmups)

    def test_init_uses_documented_defaults(self):
        scheduler = CosineAnnealingWarmLR(self.optimizer, T_max=1000)
        self.assertEqual(scheduler.lr_max, 2.5e-4)
        self.assertEqual(scheduler.warmups, 2000)

    def test_init_does_not_change_optimizer_rate(self):
        self.assertEqual(self.optimizer.rate, 0.0)

    # -- optimizer interaction -------------------------------------------

    def test_step_delegates_to_optimizer(self):
        for step in (1, 2, 3, self.warmups, self.T_max):
            self.scheduler.step(step)
        self.assertEqual(self.optimizer.step_calls, 5)

    def test_optimizer_sees_new_rate_after_step(self):
        # rate is updated after optimizer.step(), so the new rate is visible
        # to the next training iteration.
        self.scheduler.step(1)
        self.scheduler.step(2)
        self.assertEqual(self.optimizer.rates_seen[0], 0.0)
        self.assertAlmostEqual(self.optimizer.rates_seen[1], self.lr_max * 1 / self.warmups)

    def test_get_last_lr_returns_optimizer_rate(self):
        self.scheduler.step(55)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), self.optimizer.rate)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), 0.5 * self.lr_max)

    # -- warmup phase -----------------------------------------------------

    def test_warmup_phase_ramps_up_linearly(self):
        # rate = lr_max * step / warmups, increasing towards lr_max.
        rates = []
        for step in range(1, self.warmups):
            with self.subTest(step=step):
                self.scheduler.step(step)
                expected = self.lr_max * step / self.warmups
                self.assertAlmostEqual(self.scheduler.get_last_lr(), expected)
                rates.append(self.scheduler.get_last_lr())
        for previous, current in zip(rates, rates[1:]):
            self.assertLess(previous, current)

    def test_warmup_never_exceeds_lr_max(self):
        for step in range(1, self.warmups):
            self.scheduler.step(step)
            self.assertLessEqual(self.scheduler.get_last_lr(), self.lr_max)

    def test_warmup_boundary_equals_lr_max(self):
        self.scheduler.step(self.warmups)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), self.lr_max)

    # -- cosine phase -----------------------------------------------------

    def test_cosine_start(self):
        self.scheduler.step(self.warmups)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), self.lr_max)

    def test_cosine_midpoint_is_half_lr_max(self):
        step = self.warmups + (self.T_max - self.warmups) // 2
        self.scheduler.step(step)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), 0.5 * self.lr_max)

    def test_cosine_three_quarter_point(self):
        optimizer = RecordingOptimizer()
        scheduler = CosineAnnealingWarmLR(
            optimizer, T_max=90, lr_max=1.0, warmups=10
        )
        step = 10 + 3 * (90 - 10) // 4  # exactly 3/4 through the cosine span
        scheduler.step(step)
        expected = 0.5 * self.lr_max * (1 + math.cos(0.75 * math.pi))
        self.assertAlmostEqual(scheduler.get_last_lr(), expected)

    def test_cosine_end_is_zero(self):
        self.scheduler.step(self.T_max)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), 0.0)

    def test_cosine_phase_matches_formula(self):
        span = self.T_max - self.warmups
        for step in range(self.warmups, self.T_max + 1, 5):
            with self.subTest(step=step):
                p = (step - self.warmups) / span
                expected = 0.5 * self.lr_max * (1 + math.cos(math.pi * p))
                self.scheduler.step(step)
                self.assertAlmostEqual(self.scheduler.get_last_lr(), expected)

    def test_cosine_phase_is_monotonically_decreasing(self):
        rates = []
        for step in range(self.warmups, self.T_max + 1):
            self.scheduler.step(step)
            rates.append(self.scheduler.get_last_lr())
        for previous, current in zip(rates, rates[1:]):
            self.assertLessEqual(current, previous + 1e-12)

    def test_cosine_is_not_clamped_past_t_max(self):
        # Past T_max the cosine keeps going and the rate rises again.
        self.scheduler.step(self.T_max)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), 0.0)
        self.scheduler.step(self.T_max + (self.T_max - self.warmups) // 2)
        self.assertAlmostEqual(self.scheduler.get_last_lr(), 0.5 * self.lr_max)

    # -- custom configuration --------------------------------------------

    def test_zero_warmup_uses_cosine_from_first_step(self):
        optimizer = RecordingOptimizer()
        scheduler = CosineAnnealingWarmLR(
            optimizer, T_max=10, lr_max=1.0, warmups=0
        )
        scheduler.step(0)
        self.assertAlmostEqual(scheduler.get_last_lr(), 1.0)
        scheduler.step(5)
        self.assertAlmostEqual(scheduler.get_last_lr(), 0.5)
        scheduler.step(10)
        self.assertAlmostEqual(scheduler.get_last_lr(), 0.0)

    def test_real_optimizer_receives_scheduled_rate(self):
        param = nn.Parameter(Tensor(np.array([1.0, 2.0], dtype=np.float32)))
        optimizer = optim.SGD([param], rate=0.0)
        scheduler = CosineAnnealingWarmLR(
            optimizer, T_max=100, lr_max=0.1, warmups=10
        )

        # step() applies the current rate, then updates it for the next call.
        param.grad = Tensor(np.array([1.0, -1.0], dtype=np.float32))
        scheduler.step(10)  # applies the old rate (0.0), then sets rate == lr_max
        self.assertAlmostEqual(optimizer.rate, 0.1)
        np.testing.assert_allclose(
            param.value.numpy(), np.array([1.0, 2.0], dtype=np.float32), atol=1e-6
        )

        param.grad = Tensor(np.array([1.0, -1.0], dtype=np.float32))
        scheduler.step(11)  # applies rate == 0.1
        np.testing.assert_allclose(
            param.value.numpy(), np.array([0.9, 2.1], dtype=np.float32), atol=1e-6
        )

        scheduler.step(self.T_max)  # sets rate == 0 for the next call
        self.assertAlmostEqual(optimizer.rate, 0.0)
        before = param.value.numpy().copy()
        param.grad = Tensor(np.array([1.0, -1.0], dtype=np.float32))
        scheduler.step(self.T_max)  # applies rate == 0 -> parameters unchanged
        np.testing.assert_allclose(param.value.numpy(), before, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

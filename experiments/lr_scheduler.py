import math

from minigrad import optim


class CosineAnnealingWarmLR:

    def __init__(self, optimizer: optim.Optimizer, T_max, lr_max=2.5e-4, warmups=2000):
        """
        Args:
            optimizer: Optimizer
            T_max: total steps for training
            warmups: steps for initial warmup; before cosine decaying
        """
        self.optimizer = optimizer
        self.T_max = T_max
        self.lr_max = lr_max
        self.warmups = warmups

    def step(self, step):

        self.optimizer.step()

        if step < self.warmups:
            self.optimizer.rate = self.lr_max * (step / self.warmups)
            return

        p = (step - self.warmups) / (self.T_max - self.warmups)
        self.optimizer.rate = 0.5 * self.lr_max * (1 + math.cos(math.pi * p))
        return

    def get_last_lr(self):
        return self.optimizer.rate

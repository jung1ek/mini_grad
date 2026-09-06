import numpy as np
import torch
import torch.nn as torchnn
from minigrad import nn
from minigrad import optim
import unittest
from minigrad.tensor import Tensor


def compare(x, y, atol=1e-4, rtol=1e-3):
    assert x.shape == y.shape
    try:
        np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)
    except Exception as e:
        raise Exception(f"Failed {e}")


# ---------------------------------------------------------------------------
# helper: seed + model builders + weight sync between minigrad and torch
# ---------------------------------------------------------------------------


def seed_all(seed=101):
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, in_dim=16, hidden=32, out_dim=8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).relu()).relu())


class TorchMLP(torchnn.Module):
    def __init__(self, in_dim=16, hidden=32, out_dim=8):
        super().__init__()
        self.fc1 = torchnn.Linear(in_dim, hidden)
        self.fc2 = torchnn.Linear(hidden, hidden)
        self.fc3 = torchnn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).relu()).relu())


def sync_linear(ml, tl):
    with torch.no_grad():
        tl.weight.copy_(torch.tensor(ml.weight.value.numpy().T))
        tl.bias.copy_(torch.tensor(ml.bias.value.numpy()))


def sync_mlp(m, t):
    for ml, tl in zip((m.fc1, m.fc2, m.fc3), (t.fc1, t.fc2, t.fc3)):
        sync_linear(ml, tl)


def mlp_state(m):
    out = [lin.weight.value.numpy().T for lin in (m.fc1, m.fc2, m.fc3)]
    out += [lin.bias.value.numpy() for lin in (m.fc1, m.fc2, m.fc3)]
    return np.concatenate([a.ravel() for a in out])


def torchmlp_state(t):
    out = [lin.weight.detach().numpy() for lin in (t.fc1, t.fc2, t.fc3)]
    out += [lin.bias.detach().numpy() for lin in (t.fc1, t.fc2, t.fc3)]
    return np.concatenate([a.ravel() for a in out])


def rand_data(batch=8, in_dim=16, out_dim=8, seed=101):
    seed_all(seed)
    x = np.random.randn(batch, in_dim).astype(np.float32)
    y = np.eye(out_dim)[np.random.randint(0, out_dim, batch)].astype(np.float32)
    return x, y


def zero_grad(model):
    for p in model.parameters():
        p.value.grad = None


def train_compare(m, t, x, y, mopt, topt, n_steps=3):
    """Run identical training loops; return (mlosses, tlosses)."""
    ce = nn.CrossEntropyLoss()
    y_idx = torch.tensor(y.argmax(1))
    tx = torch.tensor(x)
    mlosses, tlosses = [], []
    for _ in range(n_steps):
        topt.zero_grad()
        tloss = torch.nn.functional.cross_entropy(t(tx), y_idx)
        tloss.backward()
        topt.step()
        tlosses.append(tloss.item())

        zero_grad(m)
        mloss = ce.forward(m(Tensor(x)), Tensor(y))
        mloss.backward()
        mopt.step()
        mlosses.append(mloss.numpy()[0])
    return mlosses, tlosses


# ---------------------------------------------------------------------------
# standalone (module-level) tests
# ---------------------------------------------------------------------------


def embedding_test(input_idxs, vocab=100, d_model=512, atol=1e-4, rtol=1e-5):
    torch.manual_seed(1010)
    np.random.seed(1010)
    ne = np.random.randn(vocab, d_model)

    te = torch.tensor(ne, requires_grad=True)
    me = Tensor(ne, requires_grad=True)

    ee = nn.Embedding(vocab, d_model)
    ee.embedding = nn.Parameter(me)
    ret = ee(Tensor(input_idxs))
    out = te[torch.tensor(input_idxs)]
    compare(ret.numpy(), out.detach().numpy())

    ret.square().mean().backward()
    out.square().mean().backward()

    compare(te.grad.numpy(), me.grad.numpy())


def linear_test(input_features=5, output_features=3, batch=4, seed=102):
    seed_all(seed)
    ml = nn.Linear(input_features, output_features)
    tl = torchnn.Linear(input_features, output_features)
    sync_linear(ml, tl)

    x = np.random.randn(batch, input_features).astype(np.float32)
    tx = torch.tensor(x, requires_grad=True)
    mx = Tensor(x, requires_grad=True)

    tout = tl(tx)
    mout = ml(mx)
    compare(mout.numpy(), tout.detach().numpy())

    tout.square().mean().backward()
    mout.square().mean().backward()

    compare(mx.grad.numpy(), tx.grad.numpy())
    compare(ml.weight.value.grad.numpy(), tl.weight.grad.numpy().T)
    compare(ml.bias.value.grad.numpy(), tl.bias.grad.numpy())


def cross_entropy_test(shape=(8, 5), seed=103):
    """CrossEntropyLoss (one-hot targets) vs torch F.cross_entropy."""
    seed_all(seed)
    logits = np.random.randn(*shape).astype(np.float32)
    onehot = np.eye(shape[1])[np.random.randint(0, shape[1], shape[0])].astype(
        np.float32
    )

    ce = nn.CrossEntropyLoss()
    logit_t = torch.tensor(logits, requires_grad=True)
    logit_m = Tensor(logits, requires_grad=True)

    tloss = torch.nn.functional.cross_entropy(logit_t, torch.tensor(onehot.argmax(1)))
    mloss = ce.forward(logit_m, Tensor(onehot))
    np.testing.assert_allclose(mloss.numpy(), tloss.item(), atol=1e-5, rtol=1e-3)

    tloss.backward()
    mloss.backward()
    compare(logit_m.grad.numpy(), logit_t.grad.numpy())


def binary_cross_entropy_test(shape=(4, 3), seed=104):
    seed_all(seed)
    prob = np.random.uniform(0.1, 0.9, size=shape).astype(np.float32)
    target = np.random.randint(0, 2, size=shape).astype(np.float32)

    bce = nn.BinaryCrossEntropyLoss()
    prob_t = torch.tensor(prob, requires_grad=True)
    prob_m = Tensor(prob, requires_grad=True)

    tloss = torch.nn.functional.binary_cross_entropy(prob_t, torch.tensor(target))
    mloss = bce.forward(prob_m, Tensor(target))
    np.testing.assert_allclose(mloss.numpy(), tloss.item(), atol=1e-5, rtol=1e-3)

    tloss.backward()
    mloss.backward()
    compare(prob_m.grad.numpy(), prob_t.grad.numpy(), atol=1e-4)


class TestNN(unittest.TestCase):

    def test_embedd(self):
        embedding_test([[1, 2, 3, 10], [5, 6, 7, 99]])

    def test_linear(self):
        linear_test()

    def test_cross_entropy(self):
        cross_entropy_test()
        cross_entropy_test((16, 3))

    def test_binary_cross_entropy(self):
        binary_cross_entropy_test()

    def test_module_tree(self):
        """parameters() must recurse and train()/eval() must propagate."""
        net = MLP()
        names = [p.name for p in net.parameters()]
        self.assertEqual(len(names), 6)  # 3 Linears x (weight + bias)

        # train() then eval() flips every module recursively
        net.train()
        self.assertTrue(all(m.training for m in (net, net.fc1, net.fc2, net.fc3)))
        net.eval()
        self.assertFalse(any(m.training for m in (net, net.fc1, net.fc2, net.fc3)))

    def test_multilayer_nn(self):
        """Deep MLP forward + grads vs torch."""
        seed_all()
        m, t = MLP(), TorchMLP()
        sync_mlp(m, t)
        x, _ = rand_data(seed=101)
        tx = torch.tensor(x, requires_grad=True)
        mx = Tensor(x, requires_grad=True)

        mout = m(mx)
        tout = t(tx)
        compare(mout.numpy(), tout.detach().numpy())

        mout.square().mean().backward()
        tout.square().mean().backward()
        for name, mp, tp in zip(
            ("fc1", "fc2", "fc3"), (m.fc1, m.fc2, m.fc3), (t.fc1, t.fc2, t.fc3)
        ):
            compare(mp.weight.value.grad.numpy(), tp.weight.grad.numpy().T, atol=1e-5)
            compare(mp.bias.value.grad.numpy(), tp.bias.grad.numpy(), atol=1e-5)

    def test_optimizers(self):
        """SGD / SGDMomentum / RMSprop / Adam training steps vs torch."""
        cases = [
            (optim.SGD, torch.optim.SGD, dict(rate=0.1), dict(lr=0.1)),
            (
                optim.SGDMomentum,
                torch.optim.SGD,
                dict(rate=0.1),
                dict(lr=0.1, momentum=0.9),
            ),
            (
                optim.RMSprop,
                torch.optim.RMSprop,
                dict(rate=0.01, beta=0.9),
                dict(lr=0.01, alpha=0.9, eps=1e-5),
            ),
            (
                optim.Adam,
                torch.optim.Adam,
                dict(rate=0.01),
                dict(lr=0.01, betas=(0.9, 0.99), eps=1e-5),
            ),
        ]
        for m_cls, t_cls, m_kw, t_kw in cases:
            with self.subTest(optimizer=m_cls.__name__):
                m, t = MLP(), TorchMLP()
                sync_mlp(m, t)
                x, y = rand_data()
                mlosses, tlosses = train_compare(
                    m,
                    t,
                    x,
                    y,
                    m_cls(m.parameters(), **m_kw),
                    t_cls(t.parameters(), **t_kw),
                )
                np.testing.assert_allclose(mlosses, tlosses, atol=1e-4, rtol=1e-3)
                np.testing.assert_allclose(
                    mlp_state(m), torchmlp_state(t), atol=1e-4, rtol=1e-3
                )

    def test_multilayer_training(self):
        """End-to-end: CE loss + SGD on a 3-layer MLP converges loss vs torch."""
        m, t = MLP(), TorchMLP()
        sync_mlp(m, t)
        x, y = rand_data()
        mlosses, tlosses = train_compare(
            m,
            t,
            x,
            y,
            optim.SGD(m.parameters(), rate=0.1),
            torch.optim.SGD(t.parameters(), lr=0.1),
            n_steps=5,
        )
        np.testing.assert_allclose(mlosses, tlosses, atol=1e-4)
        np.testing.assert_allclose(mlp_state(m), torchmlp_state(t), atol=1e-4)

    def test_cnn_nn_combo(self):
        """Conv(cov2d+pool) feature extractor + nn.Linear head in one Module vs torch."""

        class MiniCNN(nn.Module):
            def __init__(self, cin=3, cout=10):
                super().__init__()
                self.cw1 = nn.Parameter(Tensor.xavier_uniform(8, cin, 3, 3))
                self.cb1 = nn.Parameter(Tensor.zeros(8))
                self.cw2 = nn.Parameter(Tensor.xavier_uniform(16, 8, 3, 3))
                self.cb2 = nn.Parameter(Tensor.zeros(16))
                self.head = nn.Linear(16 * 4 * 4, cout)

            def forward(self, x):
                x = x.conv2d(self.cw1.value, self.cb1.value, padding=1).relu()
                x = x.max_pool2d((2, 2))
                x = x.conv2d(self.cw2.value, self.cb2.value, padding=1).relu()
                x = x.max_pool2d((2, 2)).flatten(1)
                return self.head(x)

        class TorchCNN(torchnn.Module):
            def __init__(self):
                super().__init__()
                self.c1 = torchnn.Conv2d(3, 8, 3, padding=1)
                self.c2 = torchnn.Conv2d(8, 16, 3, padding=1)
                self.head = torchnn.Linear(16 * 4 * 4, 10)

            def forward(self, x):
                x = torch.relu(self.c1(x))
                x = torch.nn.functional.max_pool2d(x, 2)
                x = torch.relu(self.c2(x))
                x = torch.nn.functional.max_pool2d(x, 2).flatten(1)
                return self.head(x)

        def sync_cnn(m, t):
            with torch.no_grad():
                t.c1.weight.copy_(torch.tensor(m.cw1.value.numpy()))
                t.c1.bias.copy_(torch.tensor(m.cb1.value.numpy()))
                t.c2.weight.copy_(torch.tensor(m.cw2.value.numpy()))
                t.c2.bias.copy_(torch.tensor(m.cb2.value.numpy()))
                t.head.weight.copy_(torch.tensor(m.head.weight.value.numpy().T))
                t.head.bias.copy_(torch.tensor(m.head.bias.value.numpy()))

        def cnn_state(m):
            parts = [
                m.cw1.value.numpy(),
                m.cb1.value.numpy(),
                m.cw2.value.numpy(),
                m.cb2.value.numpy(),
                m.head.weight.value.numpy().T,
                m.head.bias.value.numpy(),
            ]
            return np.concatenate([a.ravel() for a in parts])

        def torch_cnn_state(t):
            parts = [
                t.c1.weight.detach().numpy(),
                t.c1.bias.detach().numpy(),
                t.c2.weight.detach().numpy(),
                t.c2.bias.detach().numpy(),
                t.head.weight.detach().numpy(),
                t.head.bias.detach().numpy(),
            ]
            return np.concatenate([a.ravel() for a in parts])

        seed_all(3)
        m, t = MiniCNN(), TorchCNN()
        sync_cnn(m, t)

        x = np.random.randn(2, 3, 16, 16).astype(np.float32)
        mx = Tensor(x, requires_grad=True)
        tx = torch.tensor(x, requires_grad=True)

        mout = m(mx)
        tout = t(tx)
        compare(mout.numpy(), tout.detach().numpy(), atol=1e-3)
        compare(mout.softmax(-1).numpy(), tout.softmax(-1).detach().numpy(), atol=1e-3)

        mout.square().mean().backward()
        tout.square().mean().backward()
        compare(mx.grad.numpy(), tx.grad.numpy(), atol=2e-3)
        compare(m.cw1.value.grad.numpy(), t.c1.weight.grad.numpy(), atol=2e-3)
        compare(m.cb1.value.grad.numpy(), t.c1.bias.grad.numpy(), atol=2e-3)
        compare(m.cw2.value.grad.numpy(), t.c2.weight.grad.numpy(), atol=2e-3)
        compare(m.cb2.value.grad.numpy(), t.c2.bias.grad.numpy(), atol=2e-3)
        compare(
            m.head.weight.value.grad.numpy(), t.head.weight.grad.numpy().T, atol=2e-3
        )
        compare(m.head.bias.value.grad.numpy(), t.head.bias.grad.numpy(), atol=2e-3)

        # train the whole CNN end-to-end with nn.CrossEntropyLoss + optimizer
        seed_all(3)
        y = np.eye(10)[np.random.randint(0, 10, 2)].astype(np.float32)
        y_idx = torch.tensor(y.argmax(1))
        mopt = optim.SGD(m.parameters(), rate=0.05)
        topt = torch.optim.SGD(t.parameters(), lr=0.05)
        ce = nn.CrossEntropyLoss()
        mlosses, tlosses = [], []
        for _ in range(3):
            topt.zero_grad()
            tl = torch.nn.functional.cross_entropy(t(tx), y_idx)
            tl.backward()
            topt.step()
            tlosses.append(tl.item())

            zero_grad(m)
            ml = ce.forward(m(mx), Tensor(y))
            ml.backward()
            mopt.step()
            mlosses.append(ml.numpy()[0])
        np.testing.assert_allclose(mlosses, tlosses, atol=1e-4)
        np.testing.assert_allclose(cnn_state(m), torch_cnn_state(t), atol=1e-4)


if __name__ == "__main__":
    np.random.seed(101)
    unittest.main(verbosity=2)

import unittest

import pytest


class TestMoudule(unittest.TestCase):

    def test_module(self):
        import minigrad
        from minigrad import nn

        assert minigrad.__name__ == "minigrad"

        # parameters
        param1 = minigrad.Tensor([1, 2, 3])
        param2 = minigrad.Tensor([1, 1, 0])
        param3 = nn.Parameter(minigrad.Tensor([0]))

        class TestMoudle1(nn.Module):

            def __init__(self):
                super().__init__()

                self.param = param1

        class TestMoudle2(nn.Module):

            def __init__(self):

                super().__init__()
                self.module = TestMoudle1()
                self.param = param2

        class TestMoudle3(nn.Module):

            def __init__(self):
                super().__init__()
                self.moudle = TestMoudle2()
                self.param = param3

        first_module = TestMoudle1()
        final_module = TestMoudle3()

        assert isinstance(final_module, nn.Module)
        assert len(final_module.parameters()) == 3
        assert isinstance(final_module.param, nn.Parameter)
        assert isinstance(first_module.param, minigrad.Tensor)
        assert first_module.param + 1
        assert final_module.param + 1

        assert final_module.param.data == param3.data
        for param in final_module.parameters():
            param + 1

        assert final_module.moudle.module.param.data.all() == param1.data.all()
        assert final_module.moudle.param.data.all() == param2.data.all()
        assert final_module.moudle.param.data.all() == param2.data.all()

        for name, param in final_module.named_parameters():
            assert isinstance(name, str)
            assert isinstance(param, nn.Parameter)

        for param in final_module.parameters():
            assert isinstance(param, nn.Parameter)
            new_param = param + 1
            param += 1
            assert new_param.data.all() == param.data.all()

            new_param = param + 2
            param.update(new_param)
            param.data.all() == new_param.data.all()

    def test_module_list(self):
        from minigrad import nn

        module_list = nn.ModuleList((nn.Linear(2, 2), nn.Linear(3, 3)))

        assert len(module_list.modules) == 2
        assert isinstance(module_list[0], nn.Linear)
        assert isinstance(module_list[1], nn.Linear)
        assert module_list[0].weight.data.shape == (2, 2)
        assert module_list[1].weight.data.shape == (3, 3)
        for module in module_list:
            assert isinstance(module, nn.Module)

    def test_state_dict(self):
        from minigrad import nn

        class TestModule(nn.Module):

            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(2, 2)
                self.linear2 = nn.Linear(2, 2)

        module = TestModule()
        state_dict = module.state_dict()

        assert isinstance(state_dict, dict)
        # whole state includes params/buffers/modules/attrs
        assert "params" in state_dict and "modules" in state_dict
        assert set(state_dict["modules"].keys()) == {"linear1", "linear2"}
        assert set(state_dict["modules"]["linear1"]["params"].keys()) == {"weight", "bias"}

        # load from flat param dict (backward compat)
        new_state_dict = {
            "linear1.weight": nn.Tensor([[1.0, 2.0], [3.0, 4.0]]),
            "linear1.bias": nn.Tensor([1.0, 2.0]),
            "linear2.weight": nn.Tensor([[5.0, 6.0], [7.0, 8.0]]),
            "linear2.bias": nn.Tensor([3.0, 4.0]),
        }
        module.load_state_dict(new_state_dict)
        updated_state_dict = module.state_dict()
        for name, param in module.named_parameters():
            assert (param.data == new_state_dict[name].data).all()

        # nested modules
        class TestModule2(nn.Module):

            def __init__(self):
                super().__init__()
                self.module1 = TestModule()
                self.module2 = TestModule()
                self.linear1 = nn.Linear(2, 2)

        module2 = TestModule2()
        state_dict2 = module2.state_dict()
        assert isinstance(state_dict2, dict)
        assert len(list(module2.named_parameters())) == 10

        class TestModule3(nn.Module):
            def __init__(self):
                super().__init__()
                self.module1 = TestModule()
                self.module2 = TestModule()
                self.linear1 = nn.Linear(2, 2)

        module3 = TestModule3()
        module3.load_state_dict(state_dict2)
        for (n1, p1), (n2, p2) in zip(module2.named_parameters(), module3.named_parameters()):
            assert n1 == n2
            assert (p1.numpy() == p2.numpy()).all()

        # torch-like save/load whole state (including non-parameter attrs) into existing object
        import os, tempfile
        import minigrad
        module2.some_attr = 42
        module2.linear1.extra = {"hello": "world"}
        path = os.path.join(tempfile.gettempdir(), "minigrad_state.pkl")
        minigrad.save(module2, path)
        fresh = TestModule2()
        minigrad.load(path, fresh)
        for (n1, p1), (n2, p2) in zip(module2.named_parameters(), fresh.named_parameters()):
            assert n1 == n2
            assert (p1.numpy() == p2.numpy()).all()
        assert fresh.some_attr == 42
        assert fresh.linear1.extra == {"hello": "world"}

    def test_module_list_state_dict_roundtrip_grads(self):
        import os, tempfile
        import minigrad
        from minigrad import nn, optim

        class Net(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        net = Net()
        state = net.state_dict()
        # ModuleList stores live modules in ``_items``; they must not be
        # serialized as attrs or they shadow the freshly loaded modules.
        assert "_items" not in state["attrs"]

        path = os.path.join(tempfile.gettempdir(), "minigrad_modulelist.pkl")
        minigrad.save(net.state_dict(), path)
        fresh = Net()
        minigrad.load(path, fresh)

        optimizer = optim.SGD(fresh.parameters(), rate=0.1)
        optimizer.zero_grad()
        loss = (fresh(nn.Tensor.randn(2, 3)) ** 2).mean()
        loss.backward()

        assert all(p.grad is not None for _, p in fresh.named_parameters())
        optimizer.step()

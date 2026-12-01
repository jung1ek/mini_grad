import unittest

import pytest


class TestMoudule(unittest.TestCase):

    def test_module(self):
        import minigrad
        from minigrad import nn
        assert minigrad.__name__ == "minigrad"

        # parameters
        param1 = minigrad.Tensor([1,2,3])
        param2 = minigrad.Tensor([1,1,0])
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

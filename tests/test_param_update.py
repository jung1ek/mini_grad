import numpy as np

from minigrad import nn
from minigrad.tensor import Tensor


def test_parameter_update_reflects_on_module_attribute():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
            self.b = nn.Parameter(Tensor(np.array([1.0, 2.0], dtype=np.float32)))

    m = M()

    # update via named_parameters (the Parameter objects)
    params = dict(m.named_parameters())
    params["w"].update(Tensor(np.zeros((2, 2), dtype=np.float32)))
    params["b"].update(Tensor(np.ones((2,), dtype=np.float32) * 7))

    assert np.allclose(m.w.numpy(), np.zeros((2, 2), dtype=np.float32))
    assert np.allclose(m.b.numpy(), np.ones((2,), dtype=np.float32) * 7)

    # module attribute and registered parameter should stay in sync
    assert m._parameters["w"] is not m.w  # raw tensor attr, shared state
    assert m._parameters["b"] is m.b
    assert np.allclose(m._parameters["w"].numpy(), m.w.numpy())
    assert np.allclose(m._parameters["b"].numpy(), m.b.numpy())


def test_reassign_tensor_attribute_updates_registered_parameter():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = Tensor(np.ones((2, 2), dtype=np.float32))

    m = M()
    old = m._parameters["w"]
    old_id = id(old)

    m.w = Tensor(np.full((2, 2), 3.0, dtype=np.float32))

    # reassignment keeps the existing Parameter object (so optimizer refs stay valid)
    assert id(m._parameters["w"]) == old_id
    assert np.allclose(m.w.numpy(), np.full((2, 2), 3.0, dtype=np.float32))
    assert np.allclose(m._parameters["w"].numpy(), m.w.numpy())
    assert np.allclose(old.numpy(), m.w.numpy())

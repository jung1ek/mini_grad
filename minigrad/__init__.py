from .tensor import Tensor
from .nn import Module
from .checkpoint import checkpoint

__all__ = ["save", "load", "checkpoint", "gpu_available"]


def save(obj: Module, path: str) -> None:
    """Save a Tensor, Parameter, or Module to a file using pickle.
    If the object has a `state_dict` method,
    it will be called to get the state to save."""
    import pickle

    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path: str, obj=None):
    """Load a Tensor, Parameter, or Module from a file using pickle.
    If `obj` is provided and has a `load_state_dict` method,
    it will be called with the loaded state to update the object."""
    import pickle

    with open(path, "rb") as f:
        state = pickle.load(f)
    if obj is not None and hasattr(obj, "load_state_dict"):
        obj.load_state_dict(state)
        return obj
    return state


def gpu_available():
    try:
        import pyopencl as cl

        return (
            len(
                sum([p.get_devices(cl.device_type.GPU) for p in cl.get_platforms()], [])
            )
            > 0
        )
    except Exception:
        return False

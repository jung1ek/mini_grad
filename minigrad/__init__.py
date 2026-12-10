from .tensor import Tensor

__all__ = ["save", "load"]


def save(obj, path: str) -> None:
    import pickle

    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path: str, obj=None):
    import pickle

    with open(path, "rb") as f:
        state = pickle.load(f)
    if obj is not None and hasattr(obj, "load_state_dict"):
        obj.load_state_dict(state)
        return obj
    return state

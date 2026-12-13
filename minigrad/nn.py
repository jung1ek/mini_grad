from __future__ import annotations  # let us use, runtime annotations like Module
import math

from typing import Sequence, Tuple, Dict, Any, Optional, Union
import numpy as np
from minigrad.tensor import Tensor


class Parameter(Tensor):
    """A Tensor that is a parameter of a Module. It shares the same data as the underlying Tensor,
    but has a name and is registered in the Module's parameters list."""

    def __init__(self, x: Tensor, name: Optional[str] = None):
        object.__setattr__(self, "__dict__", x.__dict__)  # shared Tensor State
        self.name = name
        self.requires_grad_(True)

    def update(self, x: Tensor) -> None:
        self.assign(x)
        self.requires_grad_(True)

    @property
    def value(self):
        return self

    def __iadd__(self, other):
        Tensor.__iadd__(self, other)
        return self

    def __isub__(self, other):
        Tensor.__isub__(self, other)
        return self

    def __imul__(self, other):
        Tensor.__imul__(self, other)
        return self

    def __itruediv__(self, other):
        Tensor.__itruediv__(self, other)
        return self

    def __imatmul__(self, other):
        Tensor.__imatmul__(self, other)
        return self

    def __ipow__(self, other):
        Tensor.__ipow__(self, other)
        return self


class Module:

    _modules: Dict[str, Module]
    _parameters: Dict[str, Parameter]
    _buffers: Dict[str, Any]
    training: bool

    def __init__(self):
        self._modules = {}
        self._parameters = {}
        self._buffers = {}
        self.training = True

    def register_buffer(self, name, attr):
        """Register a buffer (non-parameter tensor) in the module."""

        self.__dict__.setdefault("_buffers", {})
        self._buffers[name] = attr
        object.__setattr__(self, name, attr)

    def modules(self) -> Sequence[Module]:
        """Return a list of all child modules, including self."""

        m: Dict[str, Module] = self.__dict__.get("_modules", {})
        return list(m.values())

    @property
    def device(self) -> Optional[str]:
        """Device of this module, inferred from its first parameter/buffer."""

        for _, param in self.named_parameters():
            return param.device
        for _, buf in self.named_buffers():
            if isinstance(buf, Tensor):
                return buf.device
        return None

    def to(self, device: str) -> Module:
        """Move this module and all its children to `device` (in place).

        Every parameter and buffer (including those nested in child modules and
        ModuleLists) is transferred, so the next forward pass runs on `device`.
        """

        for _, param in self.named_parameters():
            param.to_(device)
        for _, buf in self.named_buffers():
            if isinstance(buf, Tensor):
                buf.to_(device)
        return self

    def cpu(self) -> Module:
        """Move the module to the CPU."""

        return self.to("cpu")

    def gpu(self) -> Module:
        """Move the module to the GPU."""

        return self.to("gpu")

    def eval(self) -> None:
        """Set the module and all its children to evaluation mode."""

        self.training = False
        # recursive tree traverse
        for module in self.modules():  # traverse through child modules
            module.eval()

    def train(self) -> None:
        """Set the module and all its children to training mode."""

        self.training = True
        for child_module in self.modules():
            child_module.train()

    def named_parameters(self) -> Sequence[Tuple[str, Parameter]]:
        """Return a list of (name, parameter) tuples for all parameters in the module and its children."""

        result = []
        seen = set()

        def add(name, param):
            # shared (tied) parameters are the same object; keep only the first name
            if id(param) not in seen:
                seen.add(id(param))
                result.append((name, param))

        # add parameters from this module
        for name, param in self.__dict__.get("_parameters", {}).items():
            add(name, param)
        # add parameters from child modules recursively; extend the list from the result of child module
        for name, module in self.__dict__.get("_modules", {}).items():
            for child_name, param in module.named_parameters():
                add(f"{name}.{child_name}", param)
        return result

    def parameters(self) -> Sequence[Parameter]:
        """Return a list of all parameters in the module and its children."""

        # derive from named_parameters so tied parameters appear only once
        return [param for _, param in self.named_parameters()]

    def named_buffers(self) -> Sequence[Tuple[str, Any]]:
        """Return a list of (name, buffer) tuples for all buffers in the module and its children."""

        result = []
        result.extend(self.__dict__.get("_buffers", {}).items())
        for name, module in self.__dict__.get("_modules", {}).items():
            for child_name, buf in module.named_buffers():
                result.append((f"{name}.{child_name}", buf))
        return result

    def buffers(self) -> Sequence[Any]:
        """Return a list of all buffers in the module and its children."""

        return [b for _, b in self.named_buffers()]

    def add_parameter(self, k: str, v: Any) -> Parameter:
        """Add a parameter to the module. If v is a Tensor, it will be wrapped in a Parameter."""

        val = Parameter(v, k) if isinstance(v, Tensor) else v
        self.__dict__["_parameters"][k] = val
        return val

    def add_module(self, k: str, m: Any) -> None:
        """Add a child module to the module. If m is not a Module, it will be wrapped in a Module."""

        self.__dict__["_modules"][k] = m

    def __setattr__(self, name, value):
        """Intercept attribute assignment to register Parameters and Modules."""

        if isinstance(value, Module):
            self._modules[name] = value
            object.__setattr__(self, name, value)
        elif isinstance(value, Parameter):
            self._parameters[name] = value
            object.__setattr__(self, name, value)
        elif isinstance(value, Tensor):
            # a bare Tensor assigned as an attribute is registered automatically
            existing = self.__dict__.get("_parameters", {}).get(name)

            # if the attribute already exists as a Parameter, update its data instead of replacing it
            if isinstance(existing, Parameter):
                existing.__dict__ = value.__dict__
                existing.name = name
                existing.requires_grad_(True)
                param = existing
            else:
                param = Parameter(value, name)
            self._parameters[name] = param

            # direct attribute access returns the underlying tensor
            object.__setattr__(self, name, value)
        else:
            object.__setattr__(self, name, value)

    def forward(self, *args, **kwds):
        """Define the forward pass of the module. Must be implemented by subclasses."""
        raise NotImplementedError

    def __call__(self, *args, **kwds):
        """Call the module with the given arguments, invoking the forward pass."""

        # Keeps the forward pass on the module's device even when the caller
        # hands in freshly created (CPU) tensors, e.g. a batch from a loader.
        device = self.device
        if device is not None:
            args = tuple(
                a.to(device) if isinstance(a, Tensor) and a.device != device else a
                for a in args
            )
            kwds = {
                k: (v.to(device) if isinstance(v, Tensor) and v.device != device else v)
                for k, v in kwds.items()
            }
        return self.forward(*args, **kwds)

    @staticmethod
    def _holds_modules(value: Any) -> bool:
        """Module references (or containers of them) must never be serialized as
        plain attrs: child modules are already captured under ``modules`` and
        restoring raw module objects would make forward/optimizer disagree."""

        if isinstance(value, Module):
            return True
        if isinstance(value, (list, tuple)):
            return any(isinstance(v, Module) for v in value)
        if isinstance(value, dict):
            return any(isinstance(v, Module) for v in value.values())
        return False

    def state_dict(self) -> Dict[str, Any]:
        """Return a dictionary containing the state of the module, including parameters, buffers, and child modules."""

        state = {
            "__class__": self.__class__.__name__,
            "attrs": {},
            "params": {},
            "buffers": {},
            "modules": {},
        }
        for name, param in self.__dict__.get("_parameters", {}).items():
            state["params"][name] = param.detach()
        for name, buf in self.__dict__.get("_buffers", {}).items():
            state["buffers"][name] = buf.detach() if isinstance(buf, Tensor) else buf
        for name, module in self.__dict__.get("_modules", {}).items():
            state["modules"][name] = module.state_dict()
        for name, value in self.__dict__.items():
            if name in ("_modules", "_parameters", "_buffers", "training"):
                continue
            if (
                name in state["params"]
                or name in state["buffers"]
                or name in state["modules"]
            ):
                continue
            if self._holds_modules(value):
                continue
            state["attrs"][name] = value
        return state

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        """Load the state of the module from a state dictionary, updating parameters, buffers, and child modules."""

        # backward compat: flat {name: Tensor} dict of parameters
        if "params" not in state_dict:
            for name, param in self.named_parameters():
                if name in state_dict:
                    param.update(state_dict[name])
                elif strict:
                    raise ValueError(f"Parameter {name} not found in state_dict")
            return self

        for name, val in state_dict.get("params", {}).items():
            if name in self.__dict__.get("_parameters", {}):
                self._parameters[name].update(val)
            elif strict:
                raise ValueError(f"Parameter {name} not found in state_dict")

        for name, val in state_dict.get("buffers", {}).items():
            if name in self.__dict__.get("_buffers", {}):
                self._buffers[name] = val
                object.__setattr__(self, name, val)
            elif strict:
                raise ValueError(f"Buffer {name} not found in state_dict")

        for name, mod_state in state_dict.get("modules", {}).items():
            if name in self.__dict__.get("_modules", {}):
                self._modules[name].load_state_dict(mod_state, strict=strict)
            elif strict:
                raise ValueError(f"Module {name} not found in state_dict")

        for name, value in state_dict.get("attrs", {}).items():
            if (
                name in self.__dict__.get("_parameters", {})
                or name in self.__dict__.get("_buffers", {})
                or name in self.__dict__.get("_modules", {})
            ):
                continue
            if self._holds_modules(value):
                continue
            object.__setattr__(self, name, value)
        return self


class _ModuleItems(list):
    def __call__(self, *a, **k):
        return list(self)


class ModuleList(Module):

    def __init__(self, modules: Sequence[Module] = ()):
        super().__init__()
        self._items = _ModuleItems()
        self.extend(modules)

    @property
    def modules(self):
        """Return the list of child modules in the ModuleList."""
        return self._items

    @modules.setter
    def modules(self, value):
        """Set the list of child modules in the ModuleList."""
        self._items = _ModuleItems(value)

    def _sync_modules(self):
        """Synchronize the _modules dictionary with the _items list."""

        self._modules = {
            str(i): m for i, m in enumerate(self._items) if isinstance(m, Module)
        }

    def __getitem__(self, index):
        """Get a child module by index or slice from the ModuleList."""

        if isinstance(index, slice):
            return ModuleList(self._items[index])
        return self._items[index]

    def __setitem__(self, index: int, module: Module):
        """Set a child module at the given index in the ModuleList."""

        if not isinstance(module, Module):
            raise TypeError(
                f"ModuleList items must be Module, got {type(module).__name__}"
            )
        if isinstance(index, int) and index < 0:
            index += len(self._items)
        self._items[index] = module
        self._sync_modules()

    def __iter__(self):
        """Return an iterator over the child modules in the ModuleList."""
        return iter(self._items)

    def __len__(self):
        """Return the number of child modules in the ModuleList."""
        return len(self._items)

    def append(self, module: Module) -> ModuleList:
        """Append a child module to the end of the ModuleList."""

        if not isinstance(module, Module):
            raise TypeError(
                f"ModuleList items must be Module, got {type(module).__name__}"
            )
        i = len(self._items)
        self._items.append(module)
        self._modules[str(i)] = module
        return self

    def extend(self, modules: Sequence[Module]) -> ModuleList:
        """Extend the ModuleList by appending child modules from the given sequence."""

        for m in modules:
            self.append(m)
        return self


class Embedding(Module):
    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.embedding = Parameter(Tensor.randn(vocab, d_model))

    def forward(self, x: Tensor) -> Tensor:
        # gather: input_x[tokens] expands (batch, seq_len) -> (batch, seq_len, d_model) lazily
        return self.embedding[x]


class Linear(Module):
    def __init__(self, in_features: int, out_featues: int):
        super().__init__()
        self.weight = Parameter(Tensor.xavier_uniform(in_features, out_featues))
        self.bias = Parameter(Tensor.zeros(out_featues))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class CrossEntropyLoss:

    def __init__(self, ignore_index=-100):
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # logits might be raw.
        log_probs = logits.log_softmax(-1)

        # one hot targets
        if targets.ndim == logits.ndim:
            assert targets.shape == logits.shape  # targets must be one hot encoding
            loss = -(targets * log_probs).sum(-1)

            # replace the ignore index with 0 other 1,
            if (
                self.ignore_index is not None
                and 0 <= self.ignore_index < targets.shape[-1]
            ):
                if targets.ndim == 2:
                    keep = 1 - targets[:, self.ignore_index]
                else:
                    keep = (1 - targets[..., self.ignore_index]).reshape(loss.shape)

            # no ignore index then make all 1.
            else:
                keep = Tensor.ones(*loss.shape)
            loss = loss * keep
            denom = keep.sum()
            out = loss.sum() / denom
            return out.reshape(1) if out.ndim == 0 else out

        # class index targets
        if not isinstance(targets, Tensor):
            targets = Tensor(targets)
        t = targets.numpy().astype(np.int64)
        safe_t = t.copy()
        if self.ignore_index is not None:
            safe_t = np.where(safe_t == self.ignore_index, 0, safe_t)
        # build the one-hot directly: np.eye(V) would allocate O(V^2) memory
        # (for GPT-2's vocab that is ~6.5 GB) just to gather rows.
        onehot = np.zeros((*t.shape, logits.shape[-1]), dtype=np.float32)
        np.put_along_axis(onehot, safe_t[..., None], 1.0, axis=-1)
        nll = -(log_probs * Tensor(onehot)).sum(-1)
        if self.ignore_index is not None:
            keep = Tensor((t != self.ignore_index).astype(np.float32))
        else:
            keep = Tensor.ones(*nll.shape)
        nll = nll * keep
        out = nll.sum() / keep.sum()
        return out.reshape(1) if out.ndim == 0 else out


class BinaryCrossEntropyLoss:

    def __init__(self):
        pass

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        eps = 1e-9
        loss = -(
            targets * (logits + eps).log() + (1 - targets) * (1 - logits + eps).log()
        )
        return loss.mean()


class Conv2d(Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int]] = 2,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )
        self.weight = Tensor.xavier_uniform(out_channels, in_channels, *kernel_size)
        self.bias = Tensor.randn(out_channels) if bias else None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: Tensor) -> Tensor:
        return (
            x.conv2d(
                self.weight,
                self.bias,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
            )
            if self.bias
            else x.conv2d(
                self.weight,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
            )
        )


class MaxPool2d(Module):

    def __init__(self, kernel_size: Union[int, Tuple[int]]):
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )

    def forward(self, x: Tensor, *args, **kwds) -> Tensor:
        return x.max_pool2d(kernel_size=self.kernel_size)


class AvgPool2d(Module):

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )

    def forward(self, x: Tensor) -> Tensor:
        return x.avg_pool2d(self.kernel_size)


class MultiHeadAttention(Module):

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.linears = ModuleList(
            [
                Linear(d_model, d_model),
                Linear(d_model, d_model),
                Linear(d_model, d_model),
                Linear(d_model, d_model),
            ]
        )
        self.heads = num_heads
        self.h_dim = d_model // num_heads
        self.dropout = dropout

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Union[Tensor, np.ndarray] = None,
    ) -> Tensor:
        # x: [B,S,d_model]

        # linear proj for each heads
        query, key, value = [
            lin(x).view(x.shape[0], x.shape[1], self.heads, self.h_dim)
            for lin, x in zip((self.linears), (query, key, value))
        ]

        # now we want the each head with (seq, h_model)
        query, key, value = [x.transpose(1, 2) for x in [query, key, value]]

        # scores
        score = query.matmul(key.transpose(-1, -2)) / math.sqrt(self.h_dim)
        if mask is not None:
            score = score.masked_fill_(mask, -1e9)

        # attn_score
        attn = score.softmax()
        if self.dropout:
            attn = attn.dropout(self.dropout)

        # apply attn score to value
        output = attn.matmul(value)

        output = output.transpose(1, 2).view(
            output.shape[0], output.shape[2], self.heads * self.h_dim
        )
        return self.linears[-1](output)

from __future__ import annotations  # let us use, runtime annotations like Module
import math

from typing import Sequence, Tuple, Dict, Any, Optional
from minigrad.tensor import Tensor


class Parameter(Tensor):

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
    training: bool

    def __init__(self):
        self._modules = {}
        self._parameters = {}
        self.training = True

    def register_buffer(self, name, attr):
        object.__setattr__(self, name, attr)

    def modules(self) -> Sequence[Module]:
        m: Dict[str, Module] = self.__dict__["_modules"]
        return list(m.values())

    def eval(self) -> None:
        self.training = False
        # recursive tree traverse
        for module in self.modules():  # traverse through child modules
            module.eval()

    def train(self) -> None:
        self.training = True
        for child_module in self.modules():
            child_module.train()

    def named_parameters(self) -> Sequence[Tuple[str, Parameter]]:
        result = []
        # add parameters from this module
        result.extend(self.__dict__["_parameters"].items())
        # add parameters from child modules recursively; extend the list from the result of child module
        for name, module in self.__dict__["_modules"].items():
            for child_name, param in module.named_parameters():
                result.append((f"{name}.{child_name}", param))
        return result

    def parameters(self) -> Sequence[Parameter]:
        result = []
        # add parameters from this module
        result.extend(self.__dict__["_parameters"].values())
        # add parameters from child modules recursively; extend the list from the result of child module
        for moudule in self.modules():
            result.extend(moudule.parameters())  # like concat two lists
        return result

    def add_parameter(self, k: str, v: Any) -> Parameter:
        val = Parameter(v, k) if isinstance(v, Tensor) else v
        self.__dict__["_parameters"][k] = val
        return val

    def add_module(self, k: str, m: Any) -> Module:
        self.__dict__["_modules"][k] = m

    def __setattr__(self, name, value):
        if isinstance(value, Tensor):
            # a bare Tensor assigned as an attribute is registered automatically
            param = Parameter(value, name)
            self._parameters[name] = param
            # direct attribute access returns the underlying tensor
            object.__setattr__(self, name, value)
        elif isinstance(value, Parameter):
            self._parameters[name] = value
            object.__setattr__(self, name, value)
        elif isinstance(value, Module):
            self._modules[name] = value
            object.__setattr__(self, name, value)
        else:
            object.__setattr__(self, name, value)

    def forward(self, *args, **kwds):
        raise NotImplementedError

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


class ModuleList:

    def __init__(self, modules: Sequence[Module]):
        self.modules = modules

    def __getitem__(self, index):
        return self.modules[index]


class Embedding(Module):
    def __init__(self, vocab, d_model):
        super().__init__()
        self.embedding = Parameter(Tensor.randn(vocab, d_model))

    def forward(self, x: Tensor):
        # gather: input_x[tokens] expands (batch, seq_len) -> (batch, seq_len, d_model) lazily
        return self.embedding[x]


class Linear(Module):
    def __init__(self, in_features, out_featues):
        super().__init__()
        self.weight = Parameter(Tensor.xavier_uniform(in_features, out_featues))
        self.bias = Parameter(Tensor.randn(out_featues))

    def forward(self, x):
        return x @ self.weight + self.bias


class CrossEntropyLoss:

    def __init__(self):
        pass

    def forward(self, logits: Tensor, targets: Tensor):
        # logits might be raw.
        assert targets.shape == logits.shape  # targets must be one hot encoding
        log_probs = logits.log_softmax(-1)
        loss = -(targets * log_probs).sum(-1)
        return loss.mean()


class BinaryCrossEntropyLoss:

    def __init__(self):
        pass

    def forward(self, logits: Tensor, targets: Tensor):
        eps = 1e-9
        loss = -(
            targets * (logits + eps).log() + (1 - targets) * (1 - logits + eps).log()
        )
        return loss.mean()


class Conv2d(Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=2,
        stride=1,
        padding=0,
        dilation=1,
        bias=False,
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

    def forward(self, x: Tensor):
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

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )

    def forward(self, x: Tensor, *args, **kwds):
        return x.max_pool2d(kernel_size=self.kernel_size)


class AvgPool2d(Module):

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        )

    def forward(self, x: Tensor, *args, **kwds):
        return x.avg_pool2d(self.kernel_size)


class MultiHeadAttention(Module):

    def __init__(
        self,
        d_model,
        num_heads,
    ):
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

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, mask=None, dropout=None
    ):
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
        if dropout:
            attn = attn.dropout(dropout)

        # apply attn score to value
        output = attn.matmul(value)

        output = output.transpose(1, 2).view(
            output.shape[0], output.shape[2], self.heads * self.h_dim
        )
        return self.linears[-1](output)

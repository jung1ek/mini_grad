from __future__ import annotations # let us use, runtime annotations like Module

from typing import Sequence,Tuple, Dict,Any,Optional
from minigrad.tensor import Tensor

class Parameter:
    
    def __init__(self,x: Tensor, name: Optional[str]=None):
        self.value = x
        self.name = name
        if hasattr(x,"requires_grad_"):
            self.value.requires_grad_(True)
    
    def update(self,x: Tensor) -> None:
        # mutate in place so module attributes that reference this tensor stay valid
        self.value.assign(x)
        if hasattr(x,"requires_grad_"):
            self.value.requires_grad_(True)

    def __repr__(self)-> str:
        return repr(self.value)

    def __str__(self):
        return str(self.value)

    # behave like the wrapped Tensor: delegate attributes and operators so the
    # parameter can be used directly (e.g. ``param + 1``) without ``.value``
    def __getattr__(self, name):
        if name == "value":
            raise AttributeError(name)
        return getattr(self.value, name)

    def __add__(self, other): return self.value + _unwrap(other)
    def __radd__(self, other): return _unwrap(other) + self.value
    def __sub__(self, other): return self.value - _unwrap(other)
    def __rsub__(self, other): return _unwrap(other) - self.value
    def __mul__(self, other): return self.value * _unwrap(other)
    def __rmul__(self, other): return _unwrap(other) * self.value
    def __truediv__(self, other): return self.value / _unwrap(other)
    def __rtruediv__(self, other): return _unwrap(other) / self.value
    def __matmul__(self, other): return self.value @ _unwrap(other)
    def __rmatmul__(self, other): return _unwrap(other) @ self.value
    def __pow__(self, other): return self.value ** _unwrap(other)
    def __rpow__(self, other): return _unwrap(other) ** self.value
    def __neg__(self): return -self.value
    def __getitem__(self, key): return self.value[key]
    def __setitem__(self, key, val): self.value[key] = _unwrap(val)

    def __iadd__(self, other): self.value.assign(self.value + _unwrap(other)); return self
    def __isub__(self, other): self.value.assign(self.value - _unwrap(other)); return self
    def __imul__(self, other): self.value.assign(self.value * _unwrap(other)); return self
    def __itruediv__(self, other): self.value.assign(self.value / _unwrap(other)); return self
    def __imatmul__(self, other): self.value.assign(self.value @ _unwrap(other)); return self
    def __ipow__(self, other): self.value.assign(self.value ** _unwrap(other)); return self


def _unwrap(x):
    return x.value if isinstance(x, Parameter) else x
    

class Module:

    _modules: Dict[str, Module]
    _parameters: Dict[str, Parameter]
    training : bool

    def __init__(self):
        self._modules = {}
        self._parameters = {}
        self.training = True
        
    def register_buffer(self, name, attr):
        object.__setattr__(self, name, attr)

    def modules(self) -> Sequence[Module]:
        m: Dict[str,Module] = self.__dict__["_modules"]
        return list(m.values())

    def eval(self) -> None:
        self.training = False
        # recursive tree traverse
        for module in self.modules(): # traverse through child modules
            module.eval()

    def train(self) -> None:
        self.training = True
        for child_module in self.modules():
            child_module.train()

    def named_parameters(self) -> Sequence[Tuple[str,Parameter]]:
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
            result.extend(moudule.parameters()) # like concat two lists
        return result

    def add_parameter(self,k:str,v:Any) -> Parameter:
        val = Parameter(v,k) if isinstance(v,Tensor) else v
        self.__dict__["_parameters"][k]=val
        return val
    
    def add_module(self,k:str,m:Any) -> Module:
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
    
    def __call__(self,*args,**kwds):
        return self.forward(*args,**kwds)

class ModuleList:
    
    def __init__(self,modules: Sequence[Module]):
        self.modules = modules
    
    def __getitem__(self,index):
        return self.modules[index]


class Embedding(Module):
    def __init__(self,vocab,d_model):
        super().__init__()
        self.embedding = Parameter(Tensor.randn(vocab,d_model))

    def forward(self,x: Tensor):
        # gather: input_x[tokens] expands (batch, seq_len) -> (batch, seq_len, d_model) lazily
        return self.embedding[x]

class Linear(Module):
    def __init__(self,in_features,out_featues):
        super().__init__()
        self.weight = Parameter(Tensor.xavier_uniform(in_features,out_featues))
        self.bias = Parameter(Tensor.randn(out_featues))

    def forward(self,x):
        return x @ self.weight + self.bias
    

class CrossEntropyLoss:

    def __init__(self):
        pass

    def forward(self,logits,targets):
        # logits might be raw.
        assert targets.shape == logits.shape # targets must be one hot encoding
        log_probs = logits.log_softmax(-1)
        loss = - (targets * log_probs).sum(-1)
        return loss.mean()

class BinaryCrossEntropyLoss:

    def __init__(self):
        pass

    def forward(self,logits,targets):
        eps = 1e-9
        loss =  - (targets * (logits+eps).log()+ (1-targets) * (1-logits+eps).log())
        return loss.mean()
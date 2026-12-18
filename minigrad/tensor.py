from __future__ import annotations

import math
from typing import Optional, Callable, List
import functools, inspect, importlib, itertools

import numpy as np

from minigrad.lazy import LazyBuffer
from minigrad.helpers import gen_stride, broadcast_shapes


# The old expand-multiply-sum matmul materializes a (..., M, N, K) tensor. Above
# this many elements (~64 MB for float32) use the fused DOT op instead.
MATMUL_FUSED_THRESHOLD = 2**24


# other is np.array while doing the broad cast [other] so, this add extra 1 dim
class Tensor:
    training: bool
    grad_enabled: bool = True
    def __init__(self,data,device=None,requires_grad=None,dtype=None):
        if isinstance(data,list):
            data = np.array(data,dtype=np.float32)
        elif isinstance(data, LazyBuffer) and data.device != device:
            # lazy buffer realized on cpu, 
            data = data.realize().toCPU()

        if isinstance(data, np.ndarray):
            # if data.shape == tuple(): # for scalar value, reshape to dim 1
            #     data = data.reshape((1,))
            # creates lazybuffer on specific device, with fromCPU operation LazyOp.
            self.lazydata = LazyBuffer.fromCPU(data.astype(np.float32) if not dtype else data.astype(dtype),device)
        elif isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            raise Exception(f"Can't create Tensor from {data}")
        # tensor have grad but lazybuffer dont.
        self.grad: Optional[Tensor] = None
        self._ctx : Optional[Function] = None
        self.requires_grad : Optional[bool] = requires_grad

    
    def __repr__(self):
        return f"<Tensor {self.lazydata if self.lazydata.realized is None else self.lazydata.realized!r} with grad {(self.grad.lazydata if self.grad else None)!r}>"

    @property
    def data(self):
        return self.numpy()
    
    @property
    def value(self):
        # compatibility alias: module parameters now store the raw Tensor as
        # their attribute, so ``tensor.value`` refers to the tensor itself
        return self
    
    def to(self,device:str)-> Tensor:
        if self.device == device:
            return self
        ret = Tensor(self.lazydata,device)
        # preserve autograd attributes across device transfer
        ret.requires_grad = self.requires_grad
        ret._ctx = self._ctx
        if self.grad is not None:
            ret.grad = self.grad.to(device)
        return ret
    
    def to_(self,device:str)-> Tensor:
        """Move this tensor to ``device`` in place (even if already realized)."""
        if self.device == device:
            return self
        # ``to`` handles realized buffers by round-tripping through the host.
        moved = self.to(device)
        self.lazydata = moved.lazydata
        if moved.grad is not None:
            self.grad = moved.grad
        return self
    
    def size(self,x=None)-> int:
        if x is None:
            return math.prod(self.shape)
        return self.shape[x]
    
    @property
    def device(self):
        return self.lazydata.device
    
    def detach(self): return Tensor(self.lazydata,device=self.device,requires_grad=False)
    def numpy(self): return np.array(self.lazydata.toCPU())
    def requires_grad_(self,value: bool): self.requires_grad=value; return self

    @classmethod
    def no_grad(cls): return _NoGrad()

    @classmethod
    def rand(cls,shape: tuple)-> Tensor:
        assert type(shape)==tuple,""
        return cls(np.random.rand(*shape))
    
    # use numpy for now
    @classmethod
    def randint(cls,low,high,size): return cls(np.random.randint(low=low,high=high,size=size))
    
    @classmethod
    def zeros_like(cls,tensor,**kwargs): return cls.zeros(*tensor.shape,**kwargs)

    @classmethod
    def zeros(cls,*shape,**kwargs): return cls(np.zeros(shape,dtype=np.float32),**kwargs)

    @classmethod
    def ones(cls,*shape,**kwargs): return cls(np.ones(shape,dtype=np.float32),**kwargs)

    @classmethod
    def randn(cls,*shape,**kwargs): return cls(np.random.default_rng().standard_normal(size=shape,dtype=np.float32),**kwargs)

    @classmethod
    def empty(cls, *shape, **kwargs): return cls(np.empty(shape, dtype=np.float32), **kwargs)

    @classmethod
    def arange(cls,stop,start=0,**kwargs): return cls(np.arange(stop=stop,start=start,dtype=np.float32),**kwargs)

    @classmethod
    def xavier_uniform(cls,*shape,gain=1.0,**kwargs): bound = gain*(6/(shape[0]+math.prod(shape[1:])))**0.5 ;return cls(np.random.uniform(-bound,bound,size=shape))
    
    @property
    def shape(self): return self.lazydata.shape

    @property
    def T(self): return self.transpose()
    
    def realize(self):
        self.lazydata.realize()
        return self
    
    def assign(self,x):
        if not isinstance(x,Tensor):
            x = Tensor(x)
        assert self.shape == x.shape
        if x.device != self.device:
            x = x.to(self.device)
        self.lazydata = x.lazydata
        return x
    
    def reshape(self,*shape) :
        if -1 in shape:
            known_dims = [s for s in shape if s!=-1]
            inferred_dim = self.size()//math.prod(known_dims)
            shape = tuple(inferred_dim if dim == -1 else dim for dim in shape)
        assert self.size() == math.prod(shape),f"Cannot reshape {self.shape} -> {shape}"
        return self._reshape.apply(self,shape=shape)
    
    def expand(self,*shape):
        assert len(shape)==self.ndim,f"Cannot broradcast{self.shape} -> {shape}"
        assert (s==e for e,s in zip(self.shape,shape) if s!=1 ),f"Cannot broradcast{self.shape} -> {shape}"
        return self._expand.apply(self,shape=shape)

    @property
    def ndim(self) -> int: return len(self.shape)
    
    def flatten(self,start_dim=0,end_dim=-1):
        # resolve dim, index out of range
        start_dim, end_dim = self._resolve_dim(start_dim), self._resolve_dim(end_dim)
        flatten_shape = tuple(self.shape[:start_dim]+(math.prod(self.shape[start_dim:end_dim+1]),)+self.shape[end_dim+1:])
        return self.reshape(*flatten_shape)

    # uses reshape
    def squeeze(self,dim=None):
        if dim is None:
            return self.reshape(*tuple(dim for dim in self.shape if dim!=1))
        dim = self._resolve_dim(dim)
        return self if not self.ndim or self.shape[dim] != 1 else self.reshape(*tuple(self.shape[:dim] + self.shape[dim+1:]))
    
    # uses reshape
    def unsqueeze(self,dim):
        dim = self._resolve_dim(dim)
        unsq_shape = tuple(self.shape[:dim]+(1,)+self.shape[dim:])
        return self.reshape(*unsq_shape)
    
    # TODO contiguous, 
    # view is alias for reshape
    def view(self,*shape):
        #TODO to take axis, and change to shape
        return self.reshape(*shape)

    def pad(self,pad): return self._pad.apply(self,pad=pad)

    #function to resovle dim, make positive axes
    def _resolve_dim(self,dim:int):
        ndim = len(self.shape)
        # index out of range
        if not -max(1,ndim)<=dim<=max(1,ndim)-1:
            raise IndexError(f"{dim=} out of range {[-max(1, ndim), max(1, ndim) - 1]}")
        return dim+ndim if dim < 0 else dim
    
    def permute(self,order):
        order_arg = tuple(self._resolve_dim(x) for x in order)
        assert sorted(order_arg)==list(range(len(self.shape))),"Invalide Permutation"
        return self._permute.apply(self,order=order_arg)

    def transpose(self, dim0=1,dim1=0):
        order = list(range(len(self.shape)))
        order[dim0],order[dim1] = order[dim1],order[dim0]
        return self.permute(order)

    # toposort and backpropagation
    def deepwalk(self):
        def _deepwalk(node,visited,nodes):
            visited.add(node)
            if node._ctx: # leaf doesnot have ctx, when we hit the final leaf, the recurse ends
                [_deepwalk(child,visited,nodes) for child in node._ctx.parents if child not in visited]
                nodes.append(node)
            return nodes
        return _deepwalk(self,set(),[])

    def backward(self):
        # Implicit gradient creation (assumes scalar output).
        assert self.shape == (1,) or self.shape == (), "Backward can only be called on scalar tensors."
        seed = Tensor([1] if self.shape == (1,) else np.array(1.0),requires_grad=False,device=self.device)  # Initial gradient (dy/dy = 1)
        _run_backward([self], [seed])

    def __getitem__(self,value):
        # tensor / integer-array index: embedding[token_ids] -> gather along dim 0
        if isinstance(value, (Tensor, np.ndarray)):
            if isinstance(value, np.ndarray):
                value = Tensor(value, device=self.device)
            return self.gather(0, value)
        idxs = list(value if isinstance(value, (list, tuple)) else [value])
        ndim = len(self.shape)

        # number of dimensions actually indexed by int/slice (None/ellipsis don't consume dims)
        n_real = sum(
            1 for v in idxs if (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, slice)
        )
        if n_real > ndim:
            raise IndexError(f"too many indices for tensor of dimension {ndim}")

        # expand a single ellipsis into as many full slices as needed
        if idxs.count(Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if Ellipsis in idxs:
            epos = idxs.index(Ellipsis)
            idxs = idxs[:epos] + [slice(None)] * (ndim - n_real) + idxs[epos + 1:]

        block_arg, pip_shape, block_shape, steps, flip_axes, final_shape = [], [], [], [], [], []
        di = 0
        for v in idxs:
            if v is None:
                # newaxis: insert a size-1 dim here
                final_shape.append(1)
                continue
            if isinstance(v, int) and not isinstance(v, bool):
                # python semantics: -dim <= v < dim
                if not (-self.shape[di] <= v < self.shape[di]):
                    raise IndexError(
                        f"index {v} is out of bounds for axis {di} with size {self.shape[di]}"
                    )
                idx = v + self.shape[di] if v < 0 else v
                block_arg.append((idx, idx + 1))
                pip_shape.append(1)
                block_shape.append(1)
                steps.append(1)
                di += 1
                continue
            if isinstance(v, slice):
                # raises ValueError on step == 0; clamps out-of-range bounds
                start, stop, step = v.indices(self.shape[di])
                if step > 0:
                    n = len(range(start, stop, step))
                    blk = (start, stop) if n else (start, start)
                    flip = False
                else:
                    n = len(range(start, stop, step))
                    if n:
                        last = start + (n - 1) * step  # smallest selected index
                        blk = (last, start + 1)
                        flip = True
                    else:
                        blk = (start, start)
                        flip = False
                block_arg.append(blk)
                pip_shape.append(n)
                block_shape.append(blk[1] - blk[0])
                if flip:
                    steps.append(abs(step))
                    flip_axes.append(len(pip_shape) - 1)
                else:
                    steps.append(abs(step))
                final_shape.append(n)
                di += 1
                continue
            raise IndexError(
                f"only integers, slices (':'), ellipsis ('...'), numpy.newaxis (None) "
                f"and integer or boolean arrays are valid indices, got {type(v)}"
            )
        # untouched trailing dimensions behave as full slices
        while di < ndim:
            block_arg.append((0, self.shape[di]))
            pip_shape.append(self.shape[di])
            block_shape.append(self.shape[di])
            steps.append(1)
            final_shape.append(self.shape[di])
            di += 1

        # slice the block; pad+shrink handles out-of-range requests (none expected here)
        ret = self.slice.apply(self, arg=tuple(block_arg))

        # strided selection (x[::2]); keeps data lazy as a view
        if any(s != 1 for s in steps):
            g = gen_stride(tuple(block_shape))
            arg_strided = tuple(
                (s, g[i] * stp) for i, (s, stp) in enumerate(zip(pip_shape, steps))
            )
            ret = self.strided.apply(ret, arg=arg_strided)

        # negative steps reverse with an existing flip op
        if flip_axes:
            ret = self.flip.apply(ret, axis=tuple(flip_axes))

        # drop integer-indexed dims and insert newaxis dims
        if tuple(final_shape) != tuple(pip_shape):
            ret = ret.reshape(*tuple(final_shape))

        return ret

    # gather along `dim` using integer indices; lazy via one-hot + matmul (no python loops).
    def gather(self, dim:int, indices)->Tensor:
        dim = self._resolve_dim(dim)
        ndim, size = len(self.shape), self.shape[dim]
        if not isinstance(indices, Tensor):
            indices = Tensor(np.asarray(indices, dtype=np.float32), device=self.device)
        idx = np.asarray(indices.numpy())
        if np.issubdtype(idx.dtype, np.bool_):
            raise ValueError("gather indices must be integers (got bool array)")
        is_int = np.issubdtype(idx.dtype, np.integer)
        is_float = np.issubdtype(idx.dtype, np.floating) and np.allclose(idx, np.round(idx))
        if not (is_int or is_float):
            raise ValueError(f"gather indices must be integers, got dtype {idx.dtype}")
        idx = idx.astype(np.int64)
        if idx.size:
            lo, hi = int(idx.min()), int(idx.max())
            if lo < -size or hi >= size:
                raise IndexError(f"gather index out of bounds for axis {dim} with size {size}: range [{lo}, {hi}]")
        pos = np.atleast_1d(idx % size)  # normalize negatives; numpy stores tensors as float32
        # one-hot matrix: O[*pos.shape, size]
        ar = Tensor(np.arange(size, dtype=np.float32), device=self.device, requires_grad=False)
        pt = Tensor(np.asarray(pos, dtype=np.float32), device=self.device, requires_grad=False)
        O = Tensor.broadcasted(Tensor._eq, pt.reshape(*pos.shape, 1), ar.reshape(*(1,) * len(pos.shape), size))
        rest = [i for i in range(ndim) if i != dim]
        tab = self.permute((dim, *rest))
        if rest:
            tab = tab.reshape(size, math.prod(self.shape[i] for i in rest))
        out = O.matmul(tab)
        return out.reshape(*idx.shape, *tuple(self.shape[i] for i in rest))

    # one-hot scatter matrix: rows are axis positions, cols are the (ordered) selection.
    def _sel_matrix(self, axis:int, sel):
        size = self.shape[axis]
        a = Tensor(np.arange(size, dtype=np.float32), device=self.device, requires_grad=False).reshape(size, 1)
        s = Tensor(np.asarray(sel, dtype=np.float32), device=self.device, requires_grad=False).reshape(1, len(sel))
        return Tensor.broadcasted(Tensor._eq, a, s)   # (size, len(sel))

    def _expand_mask(self, axis:int, sel, out_shape):
        m = self._sel_matrix(axis, sel).sum(axis=1)   # (size,)
        return m.reshape(*((1,) * axis), self.shape[axis], *((1,) * (self.ndim - axis - 1))).expand(*out_shape)

    @staticmethod
    def _broadcast_to(t, shape):
        if len(t.shape) > len(shape):
            raise ValueError(f"cannot broadcast tensor of shape {t.shape} to {shape}")
        left = len(shape) - t.ndim
        for j, (s, e) in enumerate(zip(t.shape, shape[left:])):
            if s != e and s != 1:
                raise ValueError(f"cannot broadcast tensor of shape {t.shape} to {shape}")
        return t.reshape(*(1,) * left, *t.shape).expand(*shape)

    # lazy indexed assignment: mask-based scatter, no eager mutation.
    def __setitem__(self, key, value):
        idxs = list(key if isinstance(key, (list, tuple)) else [key])
        ndim = len(self.shape)
        n_real = sum(1 for v in idxs if (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, slice))
        if n_real > ndim:
            raise IndexError(f"too many indices for tensor of dimension {ndim}")
        if idxs.count(Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if Ellipsis in idxs:
            epos = idxs.index(Ellipsis)
            idxs = idxs[:epos] + [slice(None)] * (ndim - n_real) + idxs[epos + 1:]
        explicit = []  # (axis, ordered positions, n) for non-trivial selections
        region = []    # kept dims in source-axis order (ints are dropped)
        ax_pos = {}    # source axis -> region position for kept dims
        big = None     # the single axis with >1 selected positions, if any
        di = 0
        for v in idxs:
            if v is None:
                raise NotImplementedError("newaxis (None) is not supported in indexed assignment")
            if isinstance(v, int) and not isinstance(v, bool):
                if not (-self.shape[di] <= v < self.shape[di]):
                    raise IndexError(f"index {v} is out of bounds for axis {di} with size {self.shape[di]}")
                i = v + self.shape[di] if v < 0 else v
                explicit.append((di, [i], 1))
                di += 1
                continue
            if isinstance(v, slice):
                start, stop, step = v.indices(self.shape[di])
                n = len(range(start, stop, step)) if step else 0
                full = abs(step) == 1 and start == 0 and stop == self.shape[di]
                if not full:
                    positions = list(range(start, stop, step))
                    explicit.append((di, positions, n))
                    region.append(n)
                    ax_pos[di] = len(region) - 1
                    if n > 1:
                        if big is not None:
                            raise NotImplementedError(
                                "multi-axis indexed assignment with >1 selected positions per axis is not supported")
                        big = di
                else:
                    region.append(self.shape[di])
                di += 1
                continue
            raise IndexError(
                f"only integers, slices (':'), ellipsis ('...') are valid assignment indices, got {type(v)}")
        while di < ndim:
            region.append(self.shape[di])
            di += 1

        v = value if isinstance(value, Tensor) else Tensor(np.asarray(value, dtype=np.float32), device=self.device)
        if not explicit:
            self.assign(self._broadcast_to(v, tuple(self.shape)))
            return
        # empty selection: no-op
        if any(n == 0 for _, _, n in explicit):
            return
        region_shape = tuple(region)
        vb = self._broadcast_to(v, region_shape)
        explicit_set = {ax for ax, _, _ in explicit}

        if big is not None and vb.shape[ax_pos[big]] == region_shape[ax_pos[big]]:
            # ordered scatter along the single selection axis (correct for stepped / reversed selections)
            sel = next(sel for ax, sel, _ in explicit if ax == big)
            self._ax_pos = ax_pos
            sc = self._scatter_ordered(big, sel, vb)
        else:
            # generic broadcast scatter: replicate value into a 1-per-explicit-axis target, then mask
            vtar = tuple(1 if i in explicit_set else self.shape[i] for i in range(ndim))
            sc = self._broadcast_to(v, vtar).expand(*self.shape)

        # selection mask: product of per-axis masks, expanded to full shape
        m = None
        for axis, sel, _ in explicit:
            axis_mask = self._expand_mask(axis, sel, tuple(self.shape))
            m = axis_mask if m is None else m * axis_mask
        negm = m.mul(-1).add(1)
        self.assign(m.mul(sc).add(negm.mul(self)))

    # scatter along a single axis with >1 selected positions,
    # using a one-hot selection matrix and matmul.
    def _scatter_ordered(self, axis:int, sel, vb):
        ndim = len(self.shape)
        n = vb.shape[self._ax_pos[axis]]
        vtar = tuple(n if i == axis else self.shape[i] for i in range(ndim))
        vfull = vb.expand(*vtar)  # replicate over int / full axes (masked later)
        perm_src = [axis] + [i for i in range(ndim) if i != axis]
        vfirst = vfull.permute(perm_src)          # (n, *others_full)
        others_shape = tuple(self.shape[i] for i in range(ndim) if i != axis)
        P = math.prod(others_shape)
        vmat = vfirst.reshape(n, P)
        O = self._sel_matrix(axis, sel)           # (size, n)
        sc = O.matmul(vmat)                       # (size, P)
        sc = sc.reshape(self.shape[axis], *others_shape)
        perm_back = [0 if j == axis else 1 + sum(1 for i in range(ndim) if i != axis and i < j) for j in range(ndim)]
        return sc.permute(perm_back)

    def cat(self, *args, dim=0):
        # make positive dim
        dim = (dim + len(self.shape)) if dim < 0 else dim
        # check the shape for concat,
        for y in args:
            assert len(y.shape) == len(self.shape) and all(y.shape[i] == s for i,s in enumerate(self.shape) if i != dim)
        # make a list of Tensors to concat; self itself too.
        args = [self] + list(args)
        shape_cumsum = [0, *itertools.accumulate(y.shape[dim] for y in args)]
        slc = [[(0, s) for s in self.shape] for _ in args]
        for s,k in zip(slc, shape_cumsum):
            s[dim] = (-k, shape_cumsum[-1]-k)
        return functools.reduce(Tensor.__iadd__, [arg.slice.apply(arg,arg=s) for arg,s in zip(args, slc)])
    
    # broad-casted binary ops
    @staticmethod
    def broadcasted(fxn : Function, x: Tensor, y: Tensor) -> Tensor:
        # prototype tensor
        tt = [arg for arg in [x,y] if isinstance(arg,Tensor)][0]
        # operate on the GPU if either operand lives there: host constants
        # (masks, one-hot targets, ...) are uploaded instead of leaving a CPU
        # leaf inside a GPU graph.
        device = "gpu" if any(isinstance(a, Tensor) and a.device == "gpu" for a in (x, y)) else tt.device
        # convert number to Tensor
        x,y = [Tensor([t],device=device,requires_grad=False) if not isinstance(t, Tensor) else t.to(device) for t in [x,y]]
        # reshape for boradcasting, x=(2,3), then y=(1,1)
        x,y = [t.reshape(*([1]*(max(len(x.shape), len(y.shape))-len(t.shape)) + list(t.shape))) for t in [x,y]]
        # calculate output shape, eg: (2,3) vs (1,1) Result: (2,3)
        ret_shape = tuple(max(sx,sy) for sx, sy in zip(x.shape,y.shape))
        # expand (1,1) to match (2,3) with repeating elements.
        return fxn.apply(x.expand(*ret_shape),y.expand(*ret_shape))

    def mul(self,x): return Tensor.broadcasted(Tensor._mul,self,x)
    def add(self,x): return Tensor.broadcasted(Tensor._add,self,x)
    def sub(self,x): return Tensor.broadcasted(Tensor._sub,self,x)
    def eq(self,x): return Tensor.broadcasted(Tensor._eq,self,x)
    def pow(self,x): return Tensor.broadcasted(Tensor._pow,self,x)
    # for  number y, it get 1/number. then broadcast the value;
    def div(self,y): return self * (y.reciprocal() if isinstance(y,Tensor) else (1/y))

    # can be sub function.
    def __neg__(self): return 0.0-self
    
    # TODO reduce op function, handle int, negative indexing (-1), and calculate shape
    def _reduce(self,fxn, axis=None, keepdim=False):
        return fxn.apply(self,axis=axis,keepdim=keepdim)

    def sum(self,axis=None,keepdim=False): return self._reduce(Tensor._sum,axis=axis,keepdim=keepdim)
    def max(self,axis=None,keepdim=False): return self._reduce(Tensor._max,axis=axis,keepdim=keepdim)
    def min(self,axis=None,keepdim=False): return -((-self).max(axis,keepdim))

    def mean(self,axis=None,keepdim=False):
        out = self.sum(axis=axis,keepdim=keepdim)
        return out * (math.prod(out.shape)/math.prod(self.shape))
    
    def var(self,axis=None,keepdim=False):
        mean = self.mean(axis=axis,keepdim=keepdim)
        diff = self-mean
        return (diff*diff).mean(axis=axis,keepdim=keepdim)
    
    def std(self,axis=None,keepdim=False):
        var = self.var(axis=axis,keepdim=keepdim)
        return var.sqrt()
    
    @staticmethod
    def triu(*shape): return Tensor(np.triu(np.ones(shape),k=0),device=None,requires_grad=False)
    def masked_fill_(self,mask,value):
        """Fills elements of self tensor with value where mask is True. (pytorch.org)"""
        if isinstance(mask,Tensor):
            mask = mask.numpy()
        mask = np.broadcast_to(mask, self.shape)
        mask = Tensor(mask,dtype=np.bool_)
        assert mask.shape==self.shape
        return self.masked_fill.apply(self,mask=mask,value=value)
    
    # Fills self tensor with the specified value.
    def fill_(self,value): return None
    def __eq__(self,other): 
        assert type(other)==int 
        return Tensor(self.data == other,device=None,requires_grad=False)
    def __hash__(self): return id(self)

    @staticmethod
    def _matmul_intermediate_size(a: Tensor, b: Tensor) -> int:
        # elements of the (..., M, N, K) tensor the expand path would create.
        M = a.shape[-2] if a.ndim >= 2 else 1
        K = a.shape[-1]
        N = b.shape[-1] if b.ndim >= 2 else 1
        a_batch = a.shape[:-2] if a.ndim >= 2 else ()
        b_batch = b.shape[:-2] if b.ndim >= 2 else ()
        return math.prod(broadcast_shapes(a_batch, b_batch)) * M * N * K

    def _matmul_expand(self: Tensor, other: Tensor) -> Tensor:
        # broad cast, multiply and sum over axis (kept for small matmuls).
        x, y, dx, dy = self, other, len(self.shape), len(other.shape)
        assert (dx > 0 and dy > 0), "Must be 1d"
        assert x.shape[-1] == y.shape[axis_y := -min(len(y.shape), 2)], "Cannot matmul shapes."
        """equivalen to if w.ndim == 1:axis_w = -1 else:axis_w = -2"""
        x = x.reshape(*x.shape[0:-1], *[1] * min(dx - 1, dy - 1, 1), x.shape[-1])
        y = y.reshape(*y.shape[0:-2], *[1] * min(dx - 1, dy - 1, 1), *y.shape[axis_y:]).transpose(-1, axis_y)
        return (x * y).sum(axis=-1)

    def _matmul_fused(self: Tensor, other: Tensor) -> Tensor:
        # fused contraction over the last dims; avoids the O(..., M, N, K)
        # intermediate of an expand-multiply-sum (the source of the big OOM).
        a, b = self, other
        a_was_1d, b_was_1d = a.ndim == 1, b.ndim == 1
        if a_was_1d:
            a = a.reshape(1, a.shape[0])
        if b_was_1d:
            b = b.reshape(b.shape[0], 1)
        if a.shape[-1] != b.shape[-2]:
            raise ValueError(f"Cannot matmul shapes {self.shape} and {other.shape}")
        out = Tensor._dot.apply(a, b)
        if a_was_1d and b_was_1d:
            out = out.reshape(())
        elif a_was_1d:
            out = out.reshape(*out.shape[:-2], out.shape[-1])
        elif b_was_1d:
            out = out.reshape(*out.shape[:-1])
        return out

    def matmul(self: Tensor, other: Tensor) -> Tensor:
        # small -> old expand-multiply-sum (stays lazy/fused); heavy -> DOT.
        if self._matmul_intermediate_size(self, other) > MATMUL_FUSED_THRESHOLD:
            return self._matmul_fused(other)
        return self._matmul_expand(other)

    dot = matmul

    # if training only else self; use mask*self * 1/(1-p)
    def dropout(self,p=0.5): 
        if not Tensor.training:
            return self
        mask = np.random.binomial(1,p=1.0-p,size=self.shape)
        return self*Tensor(mask,device=self.device,requires_grad=False) * (1/(1.0-p))
    
    def _pool2d(self,py,px):
        assert self.ndim==4
        # trim if needed
        xt = self[:,:,:self.shape[2]-self.shape[2]%py,:self.shape[3]-self.shape[3]%px] if (self.shape[2]%py!=0) or (self.shape[3]%px!=0) else self
        # grouping based on kernal, (1,1,4,4) -> (1,1,2,2,2,2)
        return xt.reshape(xt.shape[0],xt.shape[1],xt.shape[2]//py,py,xt.shape[3]//px,px)
    
    def avg_pool2d(self,kernel_size=(2,2)): return self._pool2d(*kernel_size).mean(axis=(3,5))
    def max_pool2d(self,kernel_size=(2,2)): return self._pool2d(*kernel_size).max(axis=(3,5))

    def conv2d(self,w,bias=None,**kwargs):
        # im2col, sliding window.
        return self._conv2d.apply(self,w,**kwargs) if bias is None else \
              self._conv2d.apply(self,w,**kwargs).add(bias.reshape(*[1,-1,1,1]))
    
    def log_softmax(self,dim=-1):
        m = self - self.max(axis=dim,keepdim=True)
        _exp = m.exp()
        return m - (_exp.sum(axis=dim,keepdim=True)).log()
    
    def softmax(self,axis=-1):
        # normalize, self- max of self, to solve overflow
        m = self - self.max(axis=axis,keepdim=True)
        _exp = m.exp()
        sm = _exp.div(_exp.sum(axis=axis,keepdim=True))
        return sm

    def linear(self,weight,bias=None):
        x = self.mul(weight) if len(weight.shape)==1 else self.matmul(weight)
        return x.add(bias) if bias is not None else x
    
    def layer_norm(self,axis=-1,eps=1e-5):
        y = self - self.mean(axis=axis,keepdim=True)
        norm = y.div((y*y).mean(axis=axis,keepdim=True).add(eps).sqrt())
        return norm
    
    def sequential(self,ll:List[Callable[[Tensor],Tensor]]): return functools.reduce(lambda x,f: f(x),ll,self)

    
    # math unary functions
    def reciprocal(self): return self._reciprocal.apply(self)
    def sqrt(self): return self.pow(0.5)
    def sign(self): return self / (self.abs() + 1e-10)  
    def abs(self): return self.relu() + (-self).relu()
    def square(self): return self*self
    def exp(self): return self._exp.apply(self)
    def log(self): return self._log.apply(self)

    # activation unary functions
    def relu(self): return self._relu.apply(self)
    def sigmoid(self): return (1.0+(-self).exp()).reciprocal()
    def tanh(self): return 2.0 * ((2.0*self).sigmoid())-1.0
    def gelu(self): return 0.5 * self * (1 + (self * 0.7978845608 * (1+0.044715 * self * self)).tanh())

def _run_backward(outputs: List[Tensor], output_grads: List[Tensor]):
    # topo-sort the union of all output graphs (dedup by id)
    visited, nodes = set(), []
    def _walk(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        if node._ctx:
            for child in node._ctx.parents:
                _walk(child)
        nodes.append(node)
    for out in outputs:
        _walk(out)

    # seed output gradients
    for out, g in zip(outputs, output_grads):
        if g is None:
            continue
        if not isinstance(g, Tensor):
            g = Tensor(g, device=out.device, requires_grad=False)
        out.grad = g if out.grad is None else (out.grad + g)

    for node in reversed(nodes):  # Process nodes in reverse topological order.
        if node._ctx is None:
            continue
        if not any(x.requires_grad for x in node._ctx.parents):
            node.grad = None
            del node._ctx
            continue  # Skip if no parents require gradients.

        assert node.grad is not None, f"Gradient not found for node {node}"

        # Compute gradients via the backward pass of the operation.
        grads = node._ctx.backward(node.grad.lazydata)  # Returns gradients for parents.

        # Convert gradients to Tensors (handles single/multiple parents).
        grads = [Tensor(g, device=node.device, requires_grad=False) if g is not None else None
                for g in ([grads] if len(node._ctx.parents) == 1 else grads)]

        # Accumulate gradients for each parent. Keep them lazy here so ops can
        # still fuse, then drop this node's grad: every consumer has already run.
        for t, g in zip(node._ctx.parents, grads):
            if g is not None and t.requires_grad:
                assert g.shape==t.shape, f"grad shape must match tensor shape in {node._ctx!r}, {g.shape!r} != {t.shape!r}"
                t.grad = g if t.grad is None else (t.grad + g)  # Gradient accumulation.
        node.grad = None
        # for graph visual; comment it
        del node._ctx

    # Materialize the leaf gradients (only leaves still have a grad now). If they
    # stayed lazy, each would keep the whole network's expression graph alive and
    # the optimizer would recompute/retain it -- the original memory spike.
    for node in nodes:
        if node.grad is not None:
            node.grad.realize()


# act as the context
class _NoGrad:
    # forward-only context: skip autograd bookkeeping so intermediates (and
    # their saved tensors) can be freed as soon as they are consumed.
    def __enter__(self):
        self._prev = Tensor.grad_enabled
        Tensor.grad_enabled = False
        return self

    def __exit__(self, *exc):
        Tensor.grad_enabled = self._prev
        return False


class Function:
    def __init__(self,device:str,*tensors:Tensor):
        self.device = device
        self.parents: tuple[Tensor] = tensors
        self.saved_tensors : list[LazyBuffer] = []

        self.need_input_grad = [t.requires_grad for t in self.parents]
        self.requires_grad = True if any(self.need_input_grad) else False
        if not Tensor.grad_enabled:
            self.requires_grad = False
    
    def save_for_backward(self,*x):
        self.saved_tensors.extend(x)

    def forward(self,*x): raise NotImplementedError
    def backward(self,*x): raise NotImplementedError

    @classmethod
    def apply(cls, *x:Tensor, **kwargs) -> Tensor:
        # 1. Create a context (ctx) for the operation
        ctx = cls(x[0].device, *x)
        # 2. Execute the forward pass (compute  lazydata)
        ret_data = ctx.forward(*[t.lazydata for t in x], **kwargs)
        # 3. Wrap the result in a new Tensor
        ret = Tensor(data=ret_data, device=ctx.device, requires_grad=ctx.requires_grad)
        # 4. Store the context for backpropagation (if needed)
        if ctx.requires_grad:
            ret._ctx = ctx
        return ret

# register all math "ops" from mlops
def register(name:str,fxn_class:Function):
    setattr(Tensor,"_"+name if hasattr(Tensor, name) else name,fxn_class)
for name,cls in inspect.getmembers(importlib.import_module("minigrad.mlops"),inspect.isclass):
    if name!="Function" and name!="LazyBuffer" and name[0]!="_" and not name.endswith("Ops"): 
        register(name.lower(),cls)

# register the operators
def register_op(name, fxn):
    setattr(Tensor, f"__{name}__", fxn)
    # in place op; +=
    setattr(Tensor, f"__i{name}__", lambda self,x: self.assign(fxn(self,x)))
    # right hand op, 1 + Tensor
    setattr(Tensor, f"__r{name}__", lambda self,x: fxn(x,self))
for name in ['add', 'sub', 'mul', 'pow', 'matmul', 'truediv']:
  register_op(name, getattr(Tensor, name if name != 'truediv' else 'div'))
from __future__ import annotations
import os, math
import pyopencl as cl
import numpy as np
from typing import Optional

from minigrad.ops import (ExplicitExecAST, LazyOp,BinaryOps, UnaryOps,
                          ReduceOps,MovementOps, LoadOps, OpType)
from minigrad.helpers import (gen_index_with_padding, gen_stride,
                              is_contiguous, stride_broadcast)
from minigrad.helpers import find_reduce, replace_node
CL_DEVICE = int(os.getenv("CL_DEVICE", "0"))

class CL:
    ctx: Optional[cl.Context] = None
    queue: Optional[cl.CommandQueue] = None
    _kernel_cache: dict = {}

    def __init__(self):
        if CL.ctx is not None:
            return
        devices = sum([p.get_devices(cl.device_type.GPU)\
                       for p in cl.get_platforms()],[])
        CL.ctx = cl.Context([devices[CL_DEVICE]])
        CL.queue = cl.CommandQueue(CL.ctx)

    @staticmethod
    def copy_to_host(dst: np.ndarray, src: cl.Buffer):
        cl.enqueue_copy(CL().queue, dst, src)

    @staticmethod
    def get_kernel(src: str):
        """Compile (once) and return the cached 'fused' kernel for `src`."""
        kernel = CL._kernel_cache.get(src)
        if kernel is None:
            prg = cl.Program(CL().ctx, src).build()
            kernel = cl.Kernel(prg, "fused")
            CL._kernel_cache[src] = kernel
        return kernel


class GPUBuffer(ExplicitExecAST):
    load_id = 0

    # op -> C expression fragment. For unary ops the value is a *prefix* that is
    # closed with the corresponding suffix in OPFN_SUFFIX.
    OPFN = {
        BinaryOps.ADD: "+", BinaryOps.MUL: "*",
        BinaryOps.SUB: "-", BinaryOps.DIV: "/",
        BinaryOps.CMPEQ: "==", BinaryOps.POW: "pow",
        UnaryOps.RECIPROCAL: "1.0f/", UnaryOps.RELU: "max(0.0f,",
        UnaryOps.EXP: "exp(", UnaryOps.LOG: "log(",
        UnaryOps.NEG: "(-", UnaryOps.SIGN: "sign(",
    }
    # closing suffix for the unary prefixes above (None means no closing token)
    OPFN_SUFFIX = {
        UnaryOps.RECIPROCAL: "", UnaryOps.RELU: ")",
        UnaryOps.EXP: ")", UnaryOps.LOG: ")",
        UnaryOps.NEG: ")", UnaryOps.SIGN: ")",
    }

    def __init__(self, shape, stride, name=None, buf=None):
        super().__init__()
        self.shape = shape
        self.stride = stride
        self.name = name
        self.buf = buf

    def __repr__(self):
        return f"<GPUBuffer shape={self.shape}>"

    @staticmethod
    def fromCPU(x: np.ndarray):
        x = x.astype(np.float32)
        buf = cl.Buffer(CL().ctx, cl.mem_flags.READ_ONLY |\
                        cl.mem_flags.COPY_HOST_PTR,hostbuf=x.ravel())
        name = f"a{GPUBuffer.load_id}"
        GPUBuffer.load_id += 1
        return GPUBuffer(x.shape, gen_stride(x.shape), name, buf)

    @staticmethod
    def fromCLBuffer(x: np.ndarray, buf):
        name = f"a{GPUBuffer.load_id}"
        GPUBuffer.load_id += 1
        return GPUBuffer(x.shape, gen_stride(x.shape), name, buf)

    def toCPU(self):
        out = np.empty(self.shape, np.float32)
        CL.copy_to_host(out, self.buf)
        return out

    @classmethod
    def exec_ast(cls, ast: LazyOp, out_shape):
        # Build the fused kernel state (instance-local; no shared class state).
        kb = KernelBuilder()
        cls.tmp_id = 0
        cls.realized_id = 0
        buffers = {}
        cl_buffers = []

        # snapshot mutable src-buffer metadata so we can restore after the kernel,
        # because movement ops mutate the shared load buffers in place.
        orig_meta = {}
        def snapshot(buf):
            if buf not in orig_meta:
                orig_meta[buf] = dict(
                    shape=buf.shape, stride=buf.stride,
                    offset=getattr(buf, "offset", None),
                    base_offset=getattr(buf, "base_offset", None),
                    padding=getattr(buf, "padding", None),
                )

        def walk(x: LazyOp):
            if hasattr(x, "realize"):
                # detect leaf
                if x.op_type == LoadOps:
                    buf = x.realize()
                    if buf.name not in buffers:
                        kb.params.append(buf.name)
                        buffers[buf.name] = buf
                        cl_buffers.append(buf.buf)
                    return f"{buf.name}[{buf.name}_idx]", buf
                if x.realized is not None:
                    src = x.realized
                    buf = GPUBuffer(src.shape, src.stride,
                                    f"r{cls.realized_id}", src.buf)
                    cls.realized_id += 1
                    kb.params.append(buf.name)
                    buffers[buf.name] = buf
                    cl_buffers.append(buf.buf)
                    return f"{buf.name}[{buf.name}_idx]", buf
                # continue recursion into the realized subtree
                return walk(x.op)
            assert type(x) == LazyOp
            src = [walk(s) for s in x.src]

            # ---------------- Binary ----------------
            if x.op in BinaryOps:
                if kb.reduce_size >= 1:
                    raise RuntimeError("Elementwise op after reduce detected."
                                       "Split kernel before reduce.")
                a, b = src[0][0], src[1][0]
                t = f"t{cls.tmp_id}"
                cls.tmp_id += 1
                if x.op == BinaryOps.POW:
                    kb.expr.append(f"float {t} = pow({a} , {b});")
                else:
                    kb.expr.append(f"float {t} = {a} {cls.OPFN[x.op]} {b};")
                assert src[0][1].shape == src[1][1].shape or src[1][1].shape == ()
                return t, GPUBuffer(src[0][1].shape, src[0][1].stride, t)

            # ---------------- Unary ----------------
            if x.op in UnaryOps:
                if kb.reduce_size >= 1:
                    raise RuntimeError("Elementwise op after reduce detected."
                                       "Split kernel before reduce.")
                a = src[0][0]
                t = f"t{cls.tmp_id}"
                cls.tmp_id += 1
                prefix = cls.OPFN[x.op]
                suffix = cls.OPFN_SUFFIX.get(x.op, "")
                kb.expr.append(f"float {t} = {prefix}{a}{suffix};")
                return t, src[0][1]

            # ---------------- Reduce ----------------
            if x.op in ReduceOps:
                if kb.reduce_size != 0:
                    raise RuntimeError("Internal error: multiple reduces in one kernel")
                axis = x.arg[0]
                kb.reduce_axes = list(axis)
                kb.reduce_size = 1
                kb.reduce_size *= math.prod([src[0][1].shape[a] for a in axis])
                kb.reduce_op = x.op
                if x.op == ReduceOps.MAX:
                    kb.expr.append(f"acc = max(acc,{src[0][0]});")
                elif x.op == ReduceOps.SUM:
                    kb.expr.append("acc += " + src[0][0] + ";")
                return "acc", src[0][1]

            # ---------------- Broadcast ----------------
            if x.op == MovementOps.EXPAND:
                buf = src[0][1]
                if buf.name.startswith("t") or hasattr(buf, "padding"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                buf.stride = stride_broadcast(buf.shape, x.arg, buf.stride)
                buf.shape = x.arg
                return src[0][0], buf

            # ---------------- Reshape ----------------
            if x.op == MovementOps.RESHAPE:
                buf = src[0][1]
                if hasattr(buf, "padding"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                if not is_contiguous(buf.shape, buf.stride):
                    if len(x.arg) != len(buf.stride):
                        raise NeedRealize(x.src[0])
                else:
                    buf.stride = gen_stride(x.arg)
                buf.shape = x.arg
                return src[0][0], buf

            if x.op == MovementOps.PERMUTE:
                buf = src[0][1]
                if hasattr(buf, "padding"):
                    raise NeedRealize(x.src[0])
                # A permute fused directly on an in-kernel expression reorders
                # the output relative to the leaf inputs; the elementwise index
                # generator reads leaves by their own shape/strides, so the
                # rearrangement is silently dropped. Materialize the source so
                # the permute is applied to a real buffer instead.
                if buf.name.startswith("t"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                order = x.arg
                buf.stride = tuple(buf.stride[o] for o in order)
                buf.shape = tuple(buf.shape[o] for o in order)
                return src[0][0], buf

            if x.op == MovementOps.SHRINK:
                buf = src[0][1]
                snapshot(buf)
                buf.shape = tuple(e - s for s, e in x.arg)
                if not hasattr(buf, "offset"):
                    buf.offset = [0] * len(buf.shape)
                for i, (s, _) in enumerate(x.arg):
                    buf.offset[i] += s
                buf.base_offset = sum(buf.offset[i] * buf.stride[i] for i
                                      in range(len(buf.offset)))
                return src[0][0], buf

            if x.op == MovementOps.PAD:
                buf = src[0][1]
                if buf.name.startswith("t"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                # The pad shift is applied in gen_index_with_padding via
                # `i{i}_padded = i{i} - pad_before`; the OOB region reads 0.0f.
                # Do NOT also decrement buf.offset/base_offset here, otherwise the
                # pad_before shift would be applied twice (off-by-one per dim).
                buf.padding = x.arg
                buf.shape = tuple(
                    buf.shape[j] + b + a for j, (b, a) in enumerate(x.arg)
                )
                return f"{buf.name}_val", buf

            if x.op == MovementOps.FLIP:
                buf = src[0][1]
                if hasattr(buf, "padding") or buf.name.startswith("t"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                axes = x.arg
                if not hasattr(buf, "offset"):
                    buf.offset = [0] * len(buf.shape)
                    buf.base_offset = 0
                # accumulate positive element offsets for the flipped dims
                for ax in axes:
                    buf.offset[ax] = buf.offset[ax] + buf.shape[ax] - 1
                # constant offset must use the ORIGINAL (pre-flip) strides so it
                # composes correctly with the negative strides that follow.
                buf.base_offset = sum(buf.offset[i] * buf.stride[i] for i
                                      in range(len(buf.offset)))
                stride = list(buf.stride)
                for ax in axes:
                    stride[ax] *= -1
                buf.stride = tuple(stride)
                return src[0][0], buf

            if x.op == MovementOps.STRIDED:
                buf = src[0][1]
                if hasattr(buf, "padding"):
                    raise NeedRealize(x.src[0])
                # STRIDED (used for conv im2col) bakes the target-space strides
                # from the logical shape, assuming a contiguous source. A
                # non-contiguous source (e.g. a permuted/reshaped view feeding
                # the weight-gradient conv) must be materialized first.
                if not is_contiguous(buf.shape, buf.stride):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                # STRIDED strides are already expressed in element units; do not
                # multiply by itemsize (buffers are __global float*).
                buf.stride = tuple(y[1] for y in x.arg)
                buf.shape = tuple(y[0] for y in x.arg)
                return src[0][0], buf

            if x.op == LoadOps.FROMCPU:
                buf = cls.fromCPU(x.arg)
                if buf.name not in buffers:
                    kb.params.append(buf.name)
                    buffers[buf.name] = buf
                    cl_buffers.append(buf.buf)
                return f"{buf.name}[{buf.name}_idx]", buf

            raise NotImplementedError(x.op)

        def restore():
            # restore the original src-buffer metadata mutated by movement ops.
            for buf, meta in orig_meta.items():
                buf.shape = meta["shape"]
                buf.stride = meta["stride"]
                for k in ("offset", "base_offset", "padding"):
                    if meta[k] is None:
                        if hasattr(buf, k):
                            delattr(buf, k)
                    else:
                        setattr(buf, k, meta[k])

        try:
            out_var, _ = walk(ast)
            if kb.reduce_size == 0:
                kb.expr.append(f"out[gid] = {out_var};")

            out_buf = cl.Buffer(CL().ctx, cl.mem_flags.WRITE_ONLY,
                                4 * math.prod(out_shape))

            src = kb.build_kernal(out_shape, buffers)
            kernel = CL.get_kernel(src)
            # set kernel arguments: input buffers then out buffer.
            for i, b in enumerate(cl_buffers):
                kernel.set_arg(i, b)
            kernel.set_arg(len(cl_buffers), out_buf)
            size = math.prod(out_shape)
            local = min(256, size)
            global_size = ((size + local - 1) // local) * local
            cl.enqueue_nd_range_kernel(CL().queue, kernel, (global_size,), (local,))
        except NeedRealize:
            # a later node requested re-materialization; restore the src-buffer
            # metadata we already mutated so the caller re-walks from a clean slate.
            restore()
            raise
        restore()
        return GPUBuffer(out_shape, gen_stride(out_shape), "out", out_buf)

    @classmethod
    def schedule(cls, ast, out_shape):
        while True:
            try:
                reduce_node, reduced_shape = find_reduce(ast, out_shape)
                if reduce_node is None:
                    if ast.op == LoadOps.FROMCPU:
                        return cls.fromCPU(ast.arg)
                    return cls.exec_ast(ast, out_shape)
                tmp = cls.exec_ast(reduce_node, reduced_shape)
                ast = replace_node(ast, reduce_node,
                    LazyOp(LoadOps.FROMCPU, tuple(), arg=tmp.toCPU()))
            except NeedRealize as e:
                sub = e.node
                if sub.realized is not None:
                    raise RuntimeError("Node requested realization twice (infinite loop guard)")
                tmp = cls.exec_ast(sub.op, sub.shape)
                ast = replace_node(ast, sub.op,
                    LazyOp(LoadOps.FROMCPU, tuple(), arg=tmp.toCPU()))


class NeedRealize(Exception):
    def __init__(self, node):
        self.node = node


# Kernel Builder: instance-local state for a single fused kernel.
class KernelBuilder:
    def __init__(self):
        self.params = []
        self.expr = []
        self.reduce_axes = []
        self.reduce_size = 0
        self.reduce_op = None

    def build_kernal(self, out_shape, buffers):
        code = []
        code.append("__kernel void fused(")
        code.append(", ".join(f"__global float* {b}" for b in self.params))
        code.append(", __global float* out) {")

        code.append("int gid = get_global_id(0);")
        code.append(f"if (gid >= {math.prod(out_shape)}) return;")

        if self.reduce_size > 0:
            if self.reduce_op == ReduceOps.SUM:
                code.append("float acc = 0.0f;")
            elif self.reduce_op == ReduceOps.MAX:
                code.append("float acc = -INFINITY;")
            code.append(f"for (int r = 0; r < {self.reduce_size}; r++) {{")

        for i, buf in enumerate(buffers.values()):
            code += gen_index_with_padding(
                buf, buf.shape, buf.stride, buf.name,
                self.reduce_axes if self.reduce_size > 0 else None,
                prefix=f"a{i}_", out_shape=out_shape)

        code += self.expr

        if self.reduce_size > 0:
            code.append("}")
            code.append("out[gid] = acc;")
            code.append("}")
        else:
            code.append("}")

        return "\n".join(code)

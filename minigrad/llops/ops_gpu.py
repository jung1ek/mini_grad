from __future__ import annotations
import os, math, weakref
import pyopencl as cl
import numpy as np
from typing import Optional

from minigrad.ops import (
    ExplicitExecAST,
    LazyOp,
    BinaryOps,
    UnaryOps,
    ReduceOps,
    MovementOps,
    LoadOps,
    OpType,
    ProcessingOps,
)
from minigrad.helpers import (
    gen_index_with_padding,
    gen_stride,
    is_contiguous,
    stride_broadcast,
    broadcast_shapes,
)
from minigrad.helpers import find_reduce, replace_node

CL_DEVICE = int(os.getenv("CL_DEVICE", "0"))
# Reduces whose flattened range is larger than this are run as a two-stage
# parallel reduce (partial accumulation across work-items + a small combine),
# instead of a serial single-work-item loop.
CHUNK_THRESH = 8192


class CL:
    ctx: Optional[cl.Context] = None
    queue: Optional[cl.CommandQueue] = None
    _kernel_cache: dict = {}

    def __init__(self):
        if CL.ctx is not None:
            return
        devices = sum(
            [p.get_devices(cl.device_type.GPU) for p in cl.get_platforms()], []
        )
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
        BinaryOps.ADD: "+",
        BinaryOps.MUL: "*",
        BinaryOps.SUB: "-",
        BinaryOps.DIV: "/",
        BinaryOps.CMPEQ: "==",
        BinaryOps.POW: "pow",
        UnaryOps.RECIPROCAL: "1.0f/",
        UnaryOps.RELU: "max(0.0f,",
        UnaryOps.EXP: "exp(",
        UnaryOps.LOG: "log(",
        UnaryOps.NEG: "(-",
        UnaryOps.SIGN: "sign(",
    }
    # closing suffix for the unary prefixes above (None means no closing token)
    OPFN_SUFFIX = {
        UnaryOps.RECIPROCAL: "",
        UnaryOps.RELU: ")",
        UnaryOps.EXP: ")",
        UnaryOps.LOG: ")",
        UnaryOps.NEG: ")",
        UnaryOps.SIGN: ")",
    }

    def __init__(self, shape, stride, name=None, buf=None):
        super().__init__()
        self.shape = shape
        self.stride = stride
        self.name = name
        self.buf = buf

    def __repr__(self):
        return f"<GPUBuffer shape={self.shape}>"

    # Cache uploaded numpy leaves by ndarray identity so a training loop that
    # re-uploads the SAME input/weight array stops paying the H2D copy. The
    # weakref key means the device buffer is released when the numpy array is
    # garbage collected; callers that mutate an array in place after upload
    # will read the stale cached copy (set MINIGRAD_NOCACHE=1 to disable).
    _leaf_cache = weakref.WeakKeyDictionary()

    @staticmethod
    def fromCPU(x: np.ndarray):
        no_cache = os.getenv("MINIGRAD_NOCACHE", "0") == "1"
        if not no_cache:
            try:
                cached = GPUBuffer._leaf_cache.get(x, None)
            except TypeError:  # non-weakrefable array
                cached = None
            if cached is not None:
                return GPUBuffer(x.shape, gen_stride(x.shape), "a", cached)
        x = x.astype(np.float32)
        buf = cl.Buffer(
            CL().ctx,
            cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
            hostbuf=x.ravel(),
        )
        if not no_cache:
            try:
                GPUBuffer._leaf_cache[x] = buf
            except TypeError:
                pass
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
        # DOT is a batched matmul; lower it to the (already fused) expand ->
        # multiply -> reduce graph so the GPU never materialises (..., M, N, K).
        if isinstance(ast, LazyOp) and ast.op in ProcessingOps:
            if ast.op is ProcessingOps.DOT:
                return cls._lower_dot(*ast.src).realize()
            raise NotImplementedError(f"{ast.op}")

        # Build the fused kernel state (instance-local; no shared class state).
        kb = KernelBuilder()
        cls.tmp_id = 0
        buffers = {}
        cl_buffers = []
        # Per-kernel slot names (a0, a1, ...) are assigned by position of each
        # distinct device buffer instead of using the global monotonic load ids.
        # The kernel source then depends only on the op structure + shapes, so
        # CL.get_kernel's dict cache (keyed by source text) hits on repeated
        # ops instead of re-JITting a cl.Program every realize (~35ms/call).
        slot_map = {}
        slot_by_obj = {}

        def register(buf):
            key = id(buf.buf)
            s = slot_map.get(key)
            if s is None:
                s = f"a{len(cl_buffers)}"
                slot_map[key] = s
                kb.params.append(s)
                buffers[s] = buf
                cl_buffers.append(buf.buf)
            slot_by_obj[id(buf)] = s
            return s

        # snapshot mutable src-buffer metadata so we can restore after the kernel,
        # because movement ops mutate the shared load buffers in place.
        orig_meta = {}

        def snapshot(buf):
            if buf not in orig_meta:
                orig_meta[buf] = dict(
                    shape=buf.shape,
                    stride=buf.stride,
                    offset=getattr(buf, "offset", None),
                    base_offset=getattr(buf, "base_offset", None),
                    padding=getattr(buf, "padding", None),
                )

        def walk(x: LazyOp):
            if hasattr(x, "realize"):
                # detect leaf
                if x.op_type == LoadOps:
                    buf = x.realize()
                    s = register(buf)
                    return f"{s}[{s}_idx]", buf
                if x.realized is not None:
                    src = x.realized
                    buf = GPUBuffer(src.shape, src.stride, "r", src.buf)
                    s = register(buf)
                    return f"{s}[{s}_idx]", buf
                # a processing op (e.g. DOT) cannot be inlined into the fused
                # elementwise kernel; realise it as a separate pass first.
                if isinstance(x.op, LazyOp) and x.op.op in ProcessingOps:
                    raise NeedRealize(x)
                # continue recursion into the realized subtree
                return walk(x.op)
            assert type(x) == LazyOp
            src = [walk(s) for s in x.src]

            # ---------------- Binary ----------------
            if x.op in BinaryOps:
                if kb.reduce_size >= 1:
                    raise RuntimeError(
                        "Elementwise op after reduce detected."
                        "Split kernel before reduce."
                    )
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
                    raise RuntimeError(
                        "Elementwise op after reduce detected."
                        "Split kernel before reduce."
                    )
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
                # A reshape that actually relabels a strided/offset view could
                # silently misread the strides/offsets, so materialize first.
                # A pure-broadcast view (all strides 0) addresses a single
                # constant element and may be freely reshaped (e.g. the mean /
                # keepdim backward paths reshape reduced-to-(1,) scalars).
                if not is_contiguous(buf.shape, buf.stride):
                    # Collapse broadcast dims: if the non-broadcast dims form a
                    # contiguous block, a reshape onto that block's element count
                    # just relabels it. This matters when a shared leaf has been
                    # broadcast (stride 0) on one path before being reshaped.
                    nc_shape = tuple(
                        d for d, st in zip(buf.shape, buf.stride) if st != 0
                    )
                    nc_stride = tuple(st for st in buf.stride if st != 0)
                    if (
                        not hasattr(buf, "offset")
                        and nc_stride == gen_stride(nc_shape)
                        and math.prod(x.arg) == math.prod(nc_shape)
                    ):
                        buf.stride = gen_stride(x.arg)
                        buf.shape = x.arg
                        return src[0][0], buf
                    if any(s != 0 for s in buf.stride):
                        raise NeedRealize(x.src[0])
                    buf.stride = (0,) * len(x.arg)
                    buf.shape = x.arg
                    return src[0][0], buf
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
                buf.base_offset = sum(
                    buf.offset[i] * buf.stride[i] for i in range(len(buf.offset))
                )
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
                # The returned value references the buffer by its per-kernel SLOT
                # name (matches the `{name}_val` decl emitted by
                # gen_index_with_padding, where name == slot).
                slot = slot_by_obj.get(id(buf))
                assert slot is not None
                return f"{slot}_val", buf

            if x.op == MovementOps.MASKED_FILL:
                buf = src[0][1]
                mask, value = x.arg
                # The mask is indexed by the same flat gid as the output and is
                # broadcast to the logical output shape, so it lines up with the
                # source expression regardless of the source's strides/offsets.
                mask_np = mask.numpy() if hasattr(mask, "numpy") else np.asarray(mask)
                mask_np = np.broadcast_to(mask_np, buf.shape).astype(np.float32)
                mbuf = cls.fromCPU(np.ascontiguousarray(mask_np))
                slot = register(mbuf)
                val = float(value)
                if math.isnan(val):
                    val_s = "NAN"
                elif math.isinf(val):
                    val_s = "INFINITY" if val > 0 else "(-INFINITY)"
                else:
                    val_s = f"{val!r}f"
                return (
                    f"({slot}[{slot}_idx] > 0.5f ? {val_s} : {src[0][0]})",
                    buf,
                )

            if x.op == MovementOps.FLIP:
                buf = src[0][1]
                # Same rule as STRIDED: fusing a flip onto an offset-carrying
                # view mutates the shared leaf buffer in place; when the same
                # leaf feeds both a view chain and the grad accumulation, the
                # two branches clobber each other's metadata. Materialize the
                # source so the flip always applies to an offset-free buffer.
                if hasattr(buf, "padding") or buf.name.startswith("t") or hasattr(buf, "offset"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                axes = x.arg
                if not hasattr(buf, "offset"):
                    buf.offset = [0] * len(buf.shape)
                    buf.base_offset = 0
                # a flip maps index i -> (shape-1 - i); the flat base offset must
                # shift by (shape-1)*stride along each flipped axis, computed
                # against the CURRENT (pre-negation) strides so that consecutive
                # flips compose (a double flip cancels back to identity) instead
                # of accumulating the shift twice.
                for ax in axes:
                    buf.base_offset += (buf.shape[ax] - 1) * buf.stride[ax]
                    buf.offset[ax] += buf.shape[ax] - 1
                stride = list(buf.stride)
                for ax in axes:
                    stride[ax] *= -1
                buf.stride = tuple(stride)
                return src[0][0], buf

            if x.op == MovementOps.STRIDED:
                buf = src[0][1]
                if hasattr(buf, "padding"):
                    raise NeedRealize(x.src[0])
                # STRIDED (used for conv im2col / strided slicing) bakes the
                # target-space strides from the logical shape, assuming a
                # contiguous, offset-free source. A non-contiguous source (e.g.
                # a permuted/reshaped view feeding the weight-gradient conv) or
                # one carrying a shrink offset must be materialized first,
                # otherwise the relabeled strides silently misread the offset.
                if not is_contiguous(buf.shape, buf.stride) or hasattr(buf, "offset"):
                    raise NeedRealize(x.src[0])
                snapshot(buf)
                # STRIDED strides are already expressed in element units; do not
                # multiply by itemsize (buffers are __global float*).
                buf.stride = tuple(y[1] for y in x.arg)
                buf.shape = tuple(y[0] for y in x.arg)
                return src[0][0], buf

            if x.op == LoadOps.FROMCPU:
                arg = x.arg
                if isinstance(arg, GPUBuffer):
                    # on-device embed: a schedule split output (an already
                    # realized device buffer) is reused directly, skipping the
                    # toCPU()/FROMCPU() host round-trip.
                    s = register(arg)
                    return f"{s}[{s}_idx]", arg
                buf = cls.fromCPU(arg)
                s = register(buf)
                return f"{s}[{s}_idx]", buf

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
            out_size = math.prod(out_shape)
            # ---- two-stage parallel reduce for large reduce ranges ----
            nchunks = 0
            if kb.reduce_size > CHUNK_THRESH:
                nchunks = cls._pick_chunks(out_size, kb.reduce_size)

            # READ_WRITE: intermediate outputs may be embedded (on-device) as
            # inputs of a following schedule pass and read back.
            out_buf = cl.Buffer(CL().ctx, cl.mem_flags.READ_WRITE, 4 * out_size)

            if nchunks > 0:
                chunk_size = (kb.reduce_size + nchunks - 1) // nchunks
                partial = cl.Buffer(
                    CL().ctx, cl.mem_flags.READ_WRITE, 4 * out_size * nchunks
                )
                src = kb.build_chunked_reduce(out_shape, nchunks, chunk_size, buffers)
                kernel = CL.get_kernel(src)
                for i, b in enumerate(cl_buffers):
                    kernel.set_arg(i, b)
                kernel.set_arg(len(cl_buffers), partial)
                size = out_size * nchunks
                cls._launch(kernel, size)

                # pass 2: combine the <= nchunks partials per output element.
                csrc = cls._combine_src(out_size, nchunks, kb.reduce_op)
                ckernel = CL.get_kernel(csrc)
                ckernel.set_arg(0, partial)
                ckernel.set_arg(1, out_buf)
                cls._launch(ckernel, out_size)
            else:
                if kb.reduce_size == 0:
                    kb.expr.append(f"out[gid] = {out_var};")
                src = kb.build_kernal(out_shape, buffers)
                kernel = CL.get_kernel(src)
                for i, b in enumerate(cl_buffers):
                    kernel.set_arg(i, b)
                kernel.set_arg(len(cl_buffers), out_buf)
                cls._launch(kernel, out_size)
        except NeedRealize:
            # a later node requested re-materialization; restore the src-buffer
            # metadata we already mutated so the caller re-walks from a clean slate.
            restore()
            raise
        restore()
        return GPUBuffer(out_shape, gen_stride(out_shape), "out", out_buf)

    @staticmethod
    def _launch(kernel, size):
        local = min(256, size)
        global_size = ((size + local - 1) // local) * local
        cl.enqueue_nd_range_kernel(CL().queue, kernel, (global_size,), (local,))

    @staticmethod
    def _pick_chunks(out_size, reduce_size):
        # choose the number of parallel slices so each work-item accumulates
        # ~CHUNK_TARGET elements, capped to keep the partial buffer + grid sane.
        CHUNK_TARGET = 4096
        nchunks = max(2, (reduce_size + CHUNK_TARGET - 1) // CHUNK_TARGET)
        nchunks = min(nchunks, 128)
        if out_size * nchunks > (1 << 22):
            nchunks = max(2, (1 << 22) // out_size)
        if nchunks <= 1 or out_size * nchunks > (1 << 22):
            return 0
        return nchunks

    @staticmethod
    def _combine_src(out_size, nchunks, reduce_op):
        if reduce_op == ReduceOps.MAX:
            acc = "float acc = -INFINITY;"
            upd = f"acc = max(acc, p[gid * {nchunks} + c]);"
        else:
            acc = "float acc = 0.0f;"
            upd = f"acc += p[gid * {nchunks} + c];"
        return "\n".join(
            [
                "__kernel void fused(__global const float* p, __global float* out) {",
                f"int gid = get_global_id(0); if (gid >= {out_size}) return;",
                acc,
                f"for (int c = 0; c < {nchunks}; c++) {{" + upd + "}",
                "out[gid] = acc;",
                "}",
            ]
        )

    @staticmethod
    def _lower_dot(a, b):
        # Rebuild the matmul as reshape -> broadcast -> mul -> sum(-1) on the
        # LazyBuffer graph. The GPU scheduler fuses that into one reduce kernel
        # (output-per-workitem), so only the (..., M, N) result is allocated.
        k = a.shape[-1]
        x = a.movement_op(
            MovementOps.RESHAPE, tuple(a.shape[:-1]) + (1, k)
        )
        y = b.movement_op(
            MovementOps.RESHAPE,
            tuple(b.shape[:-2]) + (1,) + tuple(b.shape[-2:]),
        )
        y = y.movement_op(
            MovementOps.PERMUTE,
            tuple(range(len(y.shape) - 2)) + (len(y.shape) - 1, len(y.shape) - 2),
        )
        ndim = max(len(x.shape), len(y.shape))
        if len(x.shape) < ndim:
            x = x.movement_op(
                MovementOps.RESHAPE,
                (1,) * (ndim - len(x.shape)) + tuple(x.shape),
            )
        if len(y.shape) < ndim:
            y = y.movement_op(
                MovementOps.RESHAPE,
                (1,) * (ndim - len(y.shape)) + tuple(y.shape),
            )
        shape = broadcast_shapes(x.shape, y.shape)
        x = x.movement_op(MovementOps.EXPAND, shape)
        y = y.movement_op(MovementOps.EXPAND, shape)
        return x.binary_op(BinaryOps.MUL, y).reduce_op(
            ReduceOps.SUM, (len(shape) - 1,), False
        )

    @classmethod
    def schedule(cls, ast, out_shape):
        while True:
            try:
                reduce_node, reduced_shape = find_reduce(ast, out_shape)
                if reduce_node is None:
                    if ast.op == LoadOps.FROMCPU:
                        if isinstance(ast.arg, GPUBuffer):
                            return ast.arg
                        return cls.fromCPU(ast.arg)
                    return cls.exec_ast(ast, out_shape)
                tmp = cls.exec_ast(reduce_node, reduced_shape)
                # embed the split output on the device: no toCPU()/FROMCPU()
                # host round-trip, so intermediates stay resident between the
                # schedule passes.
                ast = replace_node(
                    ast, reduce_node, LazyOp(LoadOps.FROMCPU, tuple(), arg=tmp)
                )
            except NeedRealize as e:
                sub = e.node
                if sub.realized is not None:
                    raise RuntimeError(
                        "Node requested realization twice (infinite loop guard)"
                    )
                tmp = cls.exec_ast(sub.op, sub.shape)
                ast = replace_node(
                    ast, sub.op, LazyOp(LoadOps.FROMCPU, tuple(), arg=tmp)
                )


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

        for i, (buf_name, buf) in enumerate(buffers.items()):
            code += gen_index_with_padding(
                buf,
                buf.shape,
                buf.stride,
                buf_name,
                self.reduce_axes if self.reduce_size > 0 else None,
                prefix=f"a{i}_",
                out_shape=out_shape,
            )

        code += self.expr

        if self.reduce_size > 0:
            code.append("}")
            code.append("out[gid] = acc;")
            code.append("}")
        else:
            code.append("}")

        return "\n".join(code)

    def build_chunked_reduce(self, out_shape, nchunks, chunk_size, buffers):
        """Two-stage parallel-reduce pass 1: emit a kernel that grids over
        out_size*nchunks work-items, each accumulating a contiguous slice of
        the (flattened) reduced index space into `partial[gid]`."""
        out_size = math.prod(out_shape)
        code = []
        code.append("__kernel void fused(")
        code.append(", ".join(f"__global float* {b}" for b in self.params))
        code.append(", __global float* partial) {")

        code.append("int gid = get_global_id(0);")
        code.append(f"if (gid >= {out_size} * {nchunks}) return;")
        # out_idx = flat position of the output element; chunk = which slice
        # of the reduce range this work-item accumulates.
        code.append(f"int out_idx = gid / {nchunks};")
        code.append(f"int chunk = gid % {nchunks};")
        code.append(f"int rbase = chunk * {chunk_size};")

        if self.reduce_op == ReduceOps.SUM:
            code.append("float acc = 0.0f;")
        elif self.reduce_op == ReduceOps.MAX:
            code.append("float acc = -INFINITY;")
        code.append(f"for (int rbar = 0; rbar < {chunk_size}; rbar++) {{")
        # combined reduced-space index; the flat range [0, reduce_size) is
        # decomposed by the same reduce_divs the index generator uses.
        code.append("int r = rbase + rbar;")
        code.append(f"if (r >= {self.reduce_size}) break;")

        for i, (buf_name, buf) in enumerate(buffers.items()):
            code += gen_index_with_padding(
                buf,
                buf.shape,
                buf.stride,
                buf_name,
                self.reduce_axes,
                prefix=f"a{i}_",
                out_shape=out_shape,
                gid_var="out_idx",
            )

        code += self.expr
        code.append("}")
        code.append("partial[gid] = acc;")
        code.append("}")

        return "\n".join(code)

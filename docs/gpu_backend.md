# GPU Backend (`minigrad/llops/ops_gpu.py`)

MiniGrad ships an **OpenCL GPU backend** that executes a fused computation graph on a single OpenCL
kernel per schedule step. It implements the same `ExplicitExecAST` interface as the NumPy CPU path
(`CPUBuffer`) and the optional Rust path (`RCPUBuffer`), so switching devices is transparent at the
`Tensor` level (`tensor.to("gpu")`) and exercises the exact same autograd graph.

> Related docs: [minigrad_ops.md](./minigrad_ops.md) (the primitive ops these kernels implement),
> [computation_graph.md](./computation_graph.md) (lazy graph/lazy buffer), [rust_backend.md](./rust_backend.md).

---

## How a kernel gets built

The entry point mirrors the `lazy` scheduler:

```
tensor.op.realize()
  └─ GPUBuffer.schedule(ast, out_shape)
       ├─ find_reduce(ast, out_shape)      # is there a Reduce op anywhere in the tree?
       │    ├─ yes → realize the reduce subtree into its own buffer, replace with a FROMCPU node, repeat
       │    └─ no  → exec_ast(ast, out_shape)   # fuse the whole remaining tree into one kernel
       └─ NeedRealize → materialize a sub-buffer, replace, re-walk
```

`schedule` loops until the whole graph is materialized, one kernel at a time.

### `GPUBuffer.exec_ast(ast, out_shape)`

This is the heart. It walks the `LazyOp` tree bottom-up and emits OpenCL C source for a **single fused
kernel**, then launches it with a 1-D NDRange over `prod(out_shape)` work-items.

The walk returns, for each sub-expression, a pair `(expr_string, GPUBuffer)`:
- `expr_string` — an OpenCL expression producing the value at the current work-item (e.g. `t0`, `(t1 * t2)`).
- `GPUBuffer` — the logical shape/stride metadata of that node, used to compute flat buffer indices.

Because movement ops alter *logical* shape/stride without moving data, buffer metadata is mutated in
place during the walk and **restored after the kernel** (see [Metadata snapshotting](#metadata-snapshotting)).

### `KernelBuilder.build_kernal(out_shape, buffers)`

Assembles the final C source string:

```
__kernel void fused(__global float* a0, ..., __global float* out) {
  int gid = get_global_id(0);
  if (gid >= N) return;
  [float acc = ...; for (int r = 0; r < REDUCE_SIZE; r++) { ]   // only if reducing
  [index declarations for every input buffer]
  [emitted expressions]
  out[gid] = <result>;   // or acc after a reduce
}
```

The kernel is **cached**: identical source strings reuse a compiled `cl.Kernel`, so repeated calls with
the same fused graph skip recompilation.

---

## Data model

A tensor is carried as a **flat 1-D `float*` OpenCL buffer** plus a `shape`/`stride` pair. All indexing
is expressed in **element units** (not bytes); buffers are declared `__global float*`.

```python
class GPUBuffer:
    shape  # logical shape, e.g. (2, 3)
    stride # per-dim element stride, e.g. (3, 1)
    name   # kernel parameter name: "a0", "a1", ... (loads) / "r0", ... (realized) / "out"
    buf    # underlying pyopencl cl.Buffer with the flat data
```

### Metadata overrides

Some movement ops need more than `shape`/`stride` to describe the view. They attach optional attributes:

| Attribute | Set by | Meaning |
|---|---|---|
| `offset` | SHRINK, FLIP | per-dim start offset (in elements) |
| `base_offset` | SHRINK, FLIP | flat element offset = `Σ offset[i] * stride[i]`, computed with the **original** (pre-flip) strides |
| `padding` | PAD | per-dim `(before, after)` padding amounts; index shift applied in `gen_index_with_padding` (`i{i}_padded`), never in `offset` |

`gen_index_with_padding` (in `helpers.py`) reads these to emit per-buffer index/validity code.

---

## Leaf handling in `walk`

`exec_ast` only emits real loads for **leaves** — things with actual data on the device. Three cases:

1. **`LoadOps` (FROMCPU/from a CPU array)** — `x.realize()` gives a named `GPUBuffer` (`a0`, `a1`, ...)
   registered as a kernel parameter.
2. **A previously-realized intermediate** — `lazy.realize()` frees a node's `.op`, so the node can no
   longer be walked as a subtree. It is wrapped in a fresh, **uniquely-named view** (`r0`, `r1`, ...)
   pointing at the same underlying `cl.Buffer`. The fresh name matters because every realized buffer is
   otherwise named `"out"` — reusing `"out"` would collide with the kernel's output parameter and with
   other realized buffers. (This is what makes backward passes through previously-materialized
   intermediates correct.)
3. **Anything else** — recurse into `walk(x.op)`.

```python
if x.realized is not None:
    src = x.realized
    buf = GPUBuffer(src.shape, src.stride, f"r{cls.realized_id}", src.buf)
    ...
    buffers[buf.name] = buf            # registered as a load parameter
    return f"{buf.name}[{buf.name}_idx]", buf
```

---

## Metadata snapshotting

Movement ops mutate the *shared leaf buffers* in place:

```python
buf.shape  = new_shape
buf.stride = new_stride
```

A single leaf buffer can be the source for several movement ops in the same kernel, and the same
device buffer can be reused across *multiple* `schedule` calls (a realized intermediate). To keep these
inconsistent, every mutation is preceded by `snapshot(buf)` which records the buffer's `shape`, `stride`,
`offset`, `base_offset`, and `padding` **once** per buffer per kernel. After the kernel runs, all
snapshotted metadata is restored, so the next kernel sees clean baseline state.

Without this, movement ops would permanently corrupt the shared buffers and later kernels would read
stale strides — producing wrong indices (e.g. the `a.sum(0).square().sum()` backward zero-row bug).

---

## Per-op codegen

| Op | What it does | Note |
|---|---|---|
| `BinaryOps` | `float tN = <a> OP <b>;` | `POW` uses `pow(a, b)`; requires equal (or scalar) shapes |
| `UnaryOps` | `float tN = <prefix>a<suffix>;` | `OPFN`/`OPFN_SUFFIX` prefix/suffix pair (e.g. `RECIPROCAL` → `1.0f/`, `RELU` → `max(0.0f,)`) |
| `ReduceOps` | accumulate into `acc` inside `for (r...)` loop | one reduce per kernel only; `reduce_size` governs loop count |
| `EXPAND` | set stride 0 on broadcast axes | raises `NeedRealize` if the source is a *computed* intermediate (see below) |
| `RESHAPE` | recompute `stride = gen_stride(new_shape)` | raises `NeedRealize` for a padded source or a non-contiguous, dim-changing reshape |
| `PERMUTE` | reorder `stride`/`shape` by `order` | raises `NeedRealize` if the source is a *computed* intermediate (see below) |
| `SHRINK` | shrink `shape`, shift `offset`, recompute `base_offset` | |
| `PAD` | add `padding`, grow `shape` | shift/offset/base_offset are **not** touched: `gen_index_with_padding` subtracts `pad_before` when forming the index (`i{i}_padded`), so mutating offset would apply the shift twice. Produces `buf_name_val` (0 outside valid region) |
| `FLIP` | negate stride on flipped axes, adjust `offset` | raises `NeedRealize` for a padded or computed-intermediate source |
| `STRIDED` | set `stride`/`shape` from `(size, stride)` pairs | im2col strides assume contiguous source → realigns shape/strides only in **element** units, never × itemsize; raises `NeedRealize` if the source is non-contiguous (e.g. a permuted view feeding the weight-gradient conv) |
| `FROMCPU` | upload `np.ndarray` into a fresh `aN` buffer | leaf |

### EXPAND/PERMUTE/FLIP of a computed intermediate

`EXPAND` (and `PERMUTE`, `FLIP`) change how an *in-kernel expression* is indexed. That only works when the
source is a **loaded leaf** whose metadata the kernel index generation can read. If the source is a computed
intermediate (a temp buffer `tN` holding an expression, not a device buffer), the expression's leaves are
indexed by their own shape/strides and the rearrangement is silently dropped (e.g. a permute applied to a
`sigmoid(a*c)` output would read the leaves at unpermuted positions, producing garbage). The affected
branches raise `NeedRealize` to materialize the source into its own buffer first. Without this split:
- an expand fused on a shared expression compiled to an elementwise copy and broadcast gradients were wrong,
- a permute fused on a binary result (the `grad_output_dw` transpose feeding the weight-gradient conv)
  read the leaves at the wrong positions and `dw` was wrong for `batch > 1`.

---

## Reduce axis / index generation

`gen_index` / `gen_index_with_padding` (in `helpers.py`) turn logical multi-dim indices into flat buffer
indices. For a **reduction**, the work-item id `gid` indexes the *output* shape while the reduction loop
variable `r` indexes the reduced axes:

```
int aN_i0 = (gid / D0) % S0;      # non-reduced dim, from gid
int aN_i1 = (r / DR) % S1;        # reduced dim, from r
int aN_idx = aN_i0*st0 + aN_i1*st1 + ...;   # flat element index
```

Two subtle correctness points:

- **Contiguous fast path** — if the buffer needs no padding/broadcast/offset and its strides equal
  `gen_stride(shape)`, indexing collapses to `aN_idx = gid;` (a pure copy).
- **keepdim divisor alignment** — when a reduced output keeps its reduced dims as size-1 (e.g.
  `(4, 1, 3)` from reducing `(4, 2, 3)` along dim 1), the `divs` array is aligned with the source dim
  indices and must be indexed by the *source* dim index, not a compressed running counter. The original
  compressed counter mis-decomposed `gid` across the middle size-1 dim (generating `(gid/3)%3` instead of
  `(gid/1)%3`), which produced matmul backward gradients arranged along the wrong axis. The code now
  picks the correct divisor based on whether `len(out_shape) == len(shape)`.

---

## Kernel launch

```
global_size = ceil(N / 256) * 256      # rounded up to the workgroup size
local  = min(256, N)
cl.enqueue_nd_range_kernel(queue, kernel, (global_size,), (local,))
```

The kernel writes results into a fresh `WRITE_ONLY` output buffer of `4 * prod(out_shape)` bytes, which
becomes the returned `GPUBuffer(..., "out", out_buf)`.

---

## The `schedule` loop and `NeedRealize`

`schedule` drives multi-kernel materialization:

```python
while True:
    try:
        reduce_node, reduced_shape = find_reduce(ast, out_shape)
        if reduce_node is None:
            return exec_ast(ast, out_shape)          # done
        tmp = exec_ast(reduce_node, reduced_shape)   # realize the reduce alone
        ast = replace_node(ast, reduce_node, FROMCPU(tmp.toCPU()))
    except NeedRealize as e:
        # a reshape/expand that requires a materialized source
        tmp = exec_ast(e.node.op, e.node.shape)
        ast = replace_node(ast, e.node.op, FROMCPU(tmp.toCPU()))
```

**`reduce` first:** because only one reduce is allowed per kernel, a reduce anywhere in the tree is split
off and materialized (via `toCPU` → `FROMCPU`) before the surrounding elementwise kernel runs. This is
why elementwise-after-reduce is impossible inside a single kernel.

**`NeedRealize`:** raised when a `RESHAPE`/`EXPAND`/`PERMUTE`/`FLIP`/`STRIDED` needs a source
materialized first. The guard `if sub.realized is not None: raise` prevents infinite loops (the same
node being re-realized forever).

**`replace_node` and realized leaves:** `realize()` frees an intermediate's op subtree (`lazy.py` deletes
`.op`/`.children` after materializing). A `FROMCPU` replacement can therefore sit on a node that *was*
realized during forward (e.g. the saved output of `exp` used in backward). `replace_node` now treats any
source with a `realized` object as a leaf and keeps it untouched, instead of recursing into a freed `.op`
graph (which raised `AttributeError: 'LazyBuffer' object has no attribute 'op'`).

---

## File layout

```
minigrad/
├── helpers.py
│   └── gen_index, gen_index_with_padding, gen_stride, stride_broadcast, is_contiguous
│       find_reduce, replace_node, normalize_axis, keepdim_shape_from_reduced, ...
└── llops/
    ├── ops_gpu.py        # CL (context/queue/cache), GPUBuffer, KernelBuilder, NeedRealize
    ├── ops_cpu.py        # NumPy backend (same interface)
    └── ops_rust.py       # optional Rust backend
```

---

## Deployment / verification notes

- **Device selection** via `CL_DEVICE` env var (default `0`).
- `GPUBuffer.toCPU()` copies the device buffer back to a numpy array; `schedule` uses it to round-trip
  reduce results through the CPU as `FROMCPU` leaves.
- Because the reduce materialization and `NeedRealize` paths route small buffers through the host,
  correctness is validated against **NumPy references** (the full suite of movement/reduce/matmul
  forward ops passes, and backward gradients match analytic references for sum/axis/keepdim, square
  aliasing through reduce, broadcast add/mul, power, exp/log, relu, mean, matmul, and `Linear` layers).
- The official `tests/test_ops_gpu.py` compares against `torch`; run it once a CUDA-capable `torch` is
  installed:
  ```
  FORWARD_ONLY=1 .venv/bin/python -m pytest tests/test_ops_gpu.py -v   # forward sanity
  FORWARD_ONLY=0 .venv/bin/python -m pytest tests/test_ops_gpu.py -v   # + backward
  ```

### Known limitations (deliberate)

- **One reduce per kernel** — a single fused kernel only ever contains one `ReduceOps`; anything more is
  split across `schedule` iterations.
- **Serial reduction** — each output element independently loops over the reduced axis (`r`); there is no
  parallel workgroup reduction with `__local` memory/barriers.
- **1-D flat dispatch** — kernels are launched as a flat 1-D NDRange; there is no multi-dimensional
  NDRange mapping.
- **Small reduce round-trip** — reduce results are copied to the host and re-uploaded as `FROMCPU` nodes.

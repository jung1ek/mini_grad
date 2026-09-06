# Rust Backend (`rust_backend`)

Minigrad ships an optional **Rust execution backend** that compiles a subset of tensor operations into a native
`cdylib` exposed to Python via **PyO3** + the **`numpy`** crate. It plugs in behind the same `RCPUBuffer` interface
as the NumPy CPU path (`CPUBuffer`), swapping in through `minigrad/llops/ops_rust.py`.

```python
# minigrad/llops/ops_rust.py
import rust_backend          # the compiled native module
class RCPUBuffer:
    fn_to_rfn = {
        BinaryOps.MUL: rust_backend.mul, BinaryOps.ADD: rust_backend.add,
        UnaryOps.RELU: rust_backend.relu, UnaryOps.EXP: rust_backend.exp,
        ReduceOps.SUM: rust_backend.sum, ReduceOps.MAX: rust_backend.max,
        ...
    }
```

---

## Design

| Concern | Approach |
|---|---|
| **Python ↔ Rust boundary** | PyO3 `#[pyfunction]`, matplotlib-style tooling via `maturin` |
| **Array interchange** | the `numpy` crate — zero-copy buffer protocol |
| **Dependencies** | `pyo3`, `numpy`, `rayon` (parallelism) |
| **Kernel layout** | hand-written scalar + SIMD loops (no BLAS), matching NumPy semantics |

### Layout

```
rust_backend/
├── Cargo.toml
├── pyproject.toml            # maturin build config
└── src/
    ├── lib.rs                # module registration + `noop` (contiguous copy)
    ├── binary_op.rs          # add, mul, div, sub, pow, cmpeq
    ├── unary_op.rs           # relu, log, exp, neg, reciprocal, sign
    ├── reduce_op.rs          # sum, max
    └── movement_op.rs        # shrink, pad, flip, masked_fill
```

### Data model

A tensor is carried around as a **flat 1-D `f32` array** plus a `ShapeTracker(shape, stride)` pair. Every kernel
receives the flat data + stride + output shape, and computes flat input indices from multi-dimensional logical
indices. `RCPUBuffer` mirrors this exactly:

```python
def binary_op(x, y, out_shape, op):
    ret_data = fn_to_rfn[op](x.f_data, y.f_data, x.st.stride, y.st.stride, out_shape)
    return RCPUBuffer(ShapeTracker(out_shape, gen_stride(out_shape)), ret_data)
```

---

## Two Key Optimizations

These are what make the Rust backend competitive with (and often faster than) NumPy.

### 1. Zero-copy FFI (`numpy` crate, not `Vec<f32>`)

Naively, a PyO3 function declared as `fn add(x: Vec<f32>, ...)` forces PyO3 to **copy the whole array** into a new
Rust `Vec` on every call, and copy the result back out:

```
Python ──copy──> Rust  ...compute...  Rust ──copy──> Python
        (O(N))                          (O(N))
```

For a chain of 3 ops that is **6 full copies** — this single choice made the backend 100–1000× slower than NumPy.

The fix replaces `Vec<f32>` inputs with `numpy::PyReadonlyArray1<f32>` (a *view* into the existing NumPy buffer, no
copy) and returns results by moving a Rust `Vec` into NumPy via `IntoPyArray::into_pyarray` (wraps the Rust buffer,
no copy):

```rust
use numpy::{PyReadonlyArray1, PyArray1, IntoPyArray};

#[pyfunction]
pub fn add<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f32>, y: PyReadonlyArray1<'py, f32>, ...)
    -> PyResult<Bound<'py, PyArray1<f32>>> {
    let x = x.as_slice()?;                 // borrow, no copy
    let mut ret = vec![0.; flat_shape];
    /* ...compute into ret... */
    Ok(ret.into_pyarray(py))               // move, no copy
}
```

Because `RCPUBuffer.f_data` is already a flat NumPy array, callers pass it straight through.

### 2. Contiguous fast-path + SIMD

The generic indexer decodes a flat index `i` into multi-dim coordinates with integer division + modulo per dimension,
which is expensive and blocks vectorization. But the overwhelmingly common case is **contiguous** data (C-order), where
`x_idx == i`. Every kernel therefore checks contiguity once and then runs a **plain linear loop**, which LLVM
auto-vectorizes:

```rust
let cs = gen_stride(&out_shape);
if x_stride == cs && y_stride == cs {
    ret.par_iter_mut().enumerate().for_each(|(i, r)| *r = op(x[i], y[i]));
} else {
    /* fall back to strided div/mod indexing */
}
```

Reductions (`sum`, `max`) get two extra fast lanes:

- **Full reduction** (all axes): a lone output over the whole array, computed with a `rayon` parallel fold.
- **Trailing contiguous block** (e.g. `sum(axis=-1)`, `sum(axes=(1,2))`): each output consumes one contiguous slice
  `x[i*K .. (i+1)*K]`, summed with hand-unrolled 8-lane accumulators so LLVM emits SIMD:

```rust
fn sum_vec(s: &[f32]) -> f32 {
    let mut a = [0.0f32; 8];           // independent lanes -> vectorized
    let mut i = 0;
    while i + 8 <= s.len() {
        a[0] += s[i]; a[1] += s[i+1]; a[2] += s[i+2]; a[3] += s[i+3];
        a[4] += s[i+4]; a[5] += s[i+5]; a[6] += s[i+6]; a[7] += s[i+7];
        i += 8;
    }
    let mut acc = a.iter().sum();
    while i < s.len() { acc += s[i]; i += 1; }
    acc
}
```

### Parallelism (`rayon`)

Big kernels use `par_iter_mut()` across outputs/indices. A `PAR_THRESHOLD` (65,536 elements) guard keeps small tensors
sequential to avoid thread-spawn overhead that would exceed the actual work.

```toml
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
```

---

## Building & Installing

Requires the Rust toolchain (`rustup`, `cargo`) and `maturin`.

```bash
# in rust_backend/
maturin develop --release      # builds + installs into the active venv (editable)
# or a standalone cargo check
cargo build --release
```

`RCPUBuffer` is used by `minigrad.lazy.Device`; selecting the Rust backend is a matter of routing `LazyBuffer`
realization through `ops_rust` (as opposed to `ops_cpu` / `ops_gpu`). The `minigrad` package currently imports the
GPU buffer eagerly, so importing `minigrad` requires `pyopencl` in the environment.

---

## Performance vs NumPy

Measured on **4M `f32` elements** (shape `[2048, 2048]`), release build, through `RCPUBuffer`. Ratios >1.0 mean Rust
is faster.

| Operation | Rust | NumPy | Ratio |
|---|---|---|---|
| `exp` | 3.66 ms | 4.36 ms | **1.19×** |
| `log` | 3.29 ms | 5.66 ms | **1.72×** |
| `sum(axis=1)` | 0.36 ms | 1.09 ms | **3.04×** |
| `sum(all)` | 0.59 ms | 1.05 ms | **1.79×** |
| `max(axis=1)` | 0.57 ms | 0.85 ms | **1.50×** |
| `max(all)` | 0.42 ms | 0.77 ms | **1.83×** |
| softmax denom (`exp`+`sum`) | 4.42 ms | 5.84 ms | **1.32×** |
| `add` / `mul` / `relu` | ~3.2 ms | ~2.5 ms | ~0.78× |

### Reading the table

- **Compute-bound ops** (`exp`, `log`, reductions) beat NumPy by **1.2–3×** — the SIMD + rayon payoff.
- **Memory-bandwidth-bound ops** (`add`, `mul`, `relu`) sit at ~0.78×. These are near DRAM peak bandwidth for both
  implementations; NumPy's tight C loop has slightly less overhead. On CPU they cannot be made dramatically faster —
  this is expected parity, not a regression.

### Why the gaps existed (lessons)

| Bug / choice | Symptom | Fix |
|---|---|---|
| `Vec<f32>` FFI | 100–1000× slower, O(N) copy on every call | `PyReadonlyArray1` + `IntoPyArray` |
| Strided div/mod for contiguous data | large constant overhead | contiguity check → linear loop |
| Serial `.sum()` iterator | no SIMD, ~3× behind NumPy on reduces | hand-unrolled lane accumulators |
| Reduce inner loop recomputed indices | 43× slower than NumPy (`sum` axis) | precomputed base offsets / slice fast-path |
| `arg[0].ravel` (missing parens) | `masked_fill` silently passed a bound method | fixed call in `ops_rust.py:80` |
| `sign` used `f32::signum()` | `sign(0)=1` instead of `0`, corrupting `relu` backward gradients (`abs`/`sign`/`sum_relu` all-zero or wrong grads) | special-case zero → `0.0`, matching NumPy semantics |

---

## Correctness

All kernels are validated against NumPy over random `f32` inputs across operators and axis choices (including
non-trailing reductions like `sum(axis=0)` and `sum(axes=(0,2))`). Every elementwise op and every reduce variant
matched NumPy (`np.allclose`).

### `sign` at zero

Rust's `f32::signum()` returns `1.0` for `+0.0` (and `-1.0` for `-0.0`), whereas NumPy's `np.sign(0)` is `0`. This
matters because `Relu.backward` computes its mask as `sign(relu(x))` — a value of `1` at `relu(x)=0` wrongly lets
gradient through where the activation is clamped, producing a zeroed/incorrect gradient for anything built from
`relu` (`abs`, `sign`, `sum_relu`). The kernel now special-cases zero to match NumPy:

```rust
pub fn sign<'py>(... ) -> PyResult<Bound<'py, PyArray1<f32>>> {
    unary_op(py, x, stride, out_shape, |v| {
        if v == 0.0 { 0.0 } else { v.signum() }
    })
}
```

## Scope & Limits

- **Elementwise, reduce, and movement ops only.** There is no GEMM/BLAS kernel; matrix multiply is expressed as
  expand → multiply → reduce and therefore scales like the elementwise ops above, not BLAS.
- **`f32` only.**
- Contiguous tensors get the fast path; non-contiguous (e.g. transposed views) fall back to general strided indexing.

## Key Files Reference

| File | Contents |
|---|---|
| `rust_backend/src/lib.rs` | kernel registration, `noop` (contiguous copy) |
| `rust_backend/src/binary_op.rs` | `add mul div sub pow cmpeq` |
| `rust_backend/src/unary_op.rs` | `relu log exp neg reciprocal sign` |
| `rust_backend/src/reduce_op.rs` | `sum max` + `sum_vec`/`max_vec` SIMD helpers |
| `rust_backend/src/movement_op.rs` | `shrink pad flip masked_fill` |
| `minigrad/llops/ops_rust.py` | `RCPUBuffer` — Python shim / op dispatch |
| `rust_backend/Cargo.toml` | deps (`pyo3`, `numpy`, `rayon`) + release profile |
| `rust_backend/pyproject.toml` | maturin build backend |
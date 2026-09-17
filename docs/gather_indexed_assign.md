# Gather and Indexed Assignment (`__setitem__`)

## Source Files

| File | Role |
|---|---|
| `tensor.py:319-346` | `Tensor.gather` — embedding-style advanced-index gather |
| `tensor.py:370-447` | `Tensor.__setitem__` — lazy indexed assignment (masked scatter) |
| `tensor.py:449-462` | `_scatter_ordered` — ordered one-hot scatter for stepped selections |
| `tensor.py:349-367` | helpers (`_sel_matrix`, `_expand_mask`, `_broadcast_to`) |
| `mlops.py:83-89` | `Eq(Function)` — lazy elementwise equality on `BinaryOps.CMPEQ` |
| `nn.py:103-104` | `Embedding.forward` — now one `self.embedding.value[x]` gather |
| `tests/test_gather_setitem.py` | Online test suite (22 tests, CPU + GPU) |

---

## What these add

Two data-movement features built **only** from existing primitives (no new kernels;
the Rust backend is a precompiled crate, so composition is mandatory):

1. **Gather** — `table.gather(dim, indices)`, and the operator shortcut
   `table[indices_tensor]` → `gather(0, indices)`. This is the
   *embedding/advanced-index* gather: `out[*idx.shape, *rest] = table[...]`, exactly
   what `embedding[token_ids]` needs for `(batch, seq)` → `(batch, seq, d_model)`.
   `Embedding.forward` was refactored from a triple-nested Python loop over
   `int(x[b][s].data.item())` into a single lazy gather.
2. **Indexed assignment** — `x[...] = value`, including the RoPE pattern
   `pe[:, 0::2] = sin; pe[:, 1::2] = cos`. It is **lazy**: instead of mutating the
   buffer it rebinds `x.lazydata` to a computed scatter
   `mask * scattered + (1 - mask) * x`, so it still works under the autograd graph.

### Supported assignment forms

- `x[i] = v`, `x[i, j] = v` (integer indexing, negative ints)
- `x[:, 2:5] = v`, `x[2:100] = v` (partial slices)
- `x[:, 0::2] = v`, `x[:, 1::2] = v` (stepped / alternating, non-contiguous)
- `x[..., 0::2] = v`, `x[..., 1::2] = v` (ellipsis + stepped)
- `x[::-1] = v`, `x[4:0:-2] = v` (negative steps)
- `x[:] = v` (full assign), broadcast RHS (`x[:, 0::2] = row`)

### Explicit non-goals (at most one stepped axis)

Two axes with `>1` selected positions each (`x[:, ::2, ::2] = v`),
`None`/newaxis, boolean masks, and tensor-valued indices raise
`NotImplementedError` / `IndexError`.

---

## Gather (`tensor.py:319`)

### Semantics

`gather(dim, indices)` treats the index tensor as a fresh outer batch: the result
is `indices.shape + (source dims other than `dim`)`. For `dim=0`, `table[idx]`
matches Torch advanced indexing / `nn.functional.embedding` exactly.

### Why one-hot + matmul

Every new backend op is off-limits (Rust crate is compiled), but `CMPEQ`,
`arange`, reshape/expand/permute and `matmul` all exist on every backend. So:

```
indices (B,S)                        table (V,D)
   │  realize → numpy, validate         │ permute (dim, *rest) → (V,D)
   │  integers only, bounds [-V, V)     │ reshape → (V,D)  (or 1-D if rest empty)
   v                                    v
pos = idx % V   (negatives normalized)
O = eq(pos[...,None], arange(V))   ──►  (B,S,V)  one-hot rows
out = O @ tab                       ──►  (B,S,D)
out.reshape(*idx.shape, *rest)      ──►  (B,S,D)
```

Pipeline with autograd:

```
out = Eq(indices, arange) ──► matmul ──► reshape
           │                        │
           │          (no grad:      └── backward hits table via Mul/Sum,
           │           indices are        gradient accumulates over repeated
           │           looked up eager)    indices automatically (sum)
```

- **Repeated indices** — rows that point at the same table row simply add their
  gradient contributions in `Sum`, then `Mul` redistributes (verified equal to
  Torch for duplicates).
- **No Python loops** — the only Python-level work is realizing the (usually tiny)
  index tensor to `numpy` for dtype/bounds validation; the lookup itself is a lazy
  `Eq` + `matmul` graph.
- **Bounds / dtype** — rejects floats that are not integral (`ValueError`), bool
  arrays (`ValueError`), and indices outside `[-size, size)` (`IndexError`, with
  negative normalization via `% size`).

### `__getitem__` dispatch (`tensor.py:317`)

A tensor or `numpy` integer-array index is routed straight to `gather(0, ...)`
before the normal slice parser runs. This is what makes
`self.embedding.value[x]` in `nn.py:103` work.

---

## `__setitem__`: lazy masked scatter (`tensor.py:370`)

### Index parsing

Like `__getitem__`, normalizes `int` / `slice` / `ellipsis` against the source
shape, producing:

- `explicit` — each non-trivial selection as `(axis, ordered positions, n)`
- `region` — the shape that `value` must broadcast to (ints are dropped, like `x[i]`)
- `big` — the single axis with `n > 1` selected positions, if any

A slice that covers the whole axis (`x[:]`) counts as **full**, not explicit, so
`x[:] = v` becomes a plain assign.

### Two scatter paths

**Broadcast scatter** (no `big` axis, scalar/int/single-position or a value that
degenerates along the selection axis):

```
vtar = shape with every explicit axis set to 1
sc   = _broadcast_to(v, vtar).expand(x.shape)   # value replicated everywhere
mask = product over axes of expand(sel_mask, x.shape)   # 1 at selected positions
update = mask * sc + (1 - mask) * x
```

**Ordered scatter** (`_scatter_ordered`, `tensor.py:449`) — used whenever a
stepped/alternating selection carries per-position content. A plain broadcast is
wrong when `x[:, 0::2] = v` must place `v[:, k]` at column `2k` (reordering), so
the selection is done with a one-hot scatter matrix exactly like gather:

```
O = _sel_matrix(axis, sel)      # (size, n)  O[i,k] = 1 iff i == sel[k]
v(…, n, …) → permute axis 0 ──► (n, *others) ──► reshape (n, P)
sc = O @ vmat                   # (size, P)
sc reshape (size, *others) → permute axis back to its position
update = mask * sc + (1 - mask) * x            # mask kills non-selected positions
x.assign(update)                                # tensor.py:447
```

For a negative step, `sel` is descending (`[4,3,2,1,0]` for `[::-1]`) and the
identity matrix is effectively column-permuted, which is exactly the reorder NumPy
performs — verified for `x[::-1]`.

### Why broadcast + mask is safe for ordering

- Selected positions get exactly `sc` (mask = 1 there).
- Non-selected positions are removed by `(1 - mask) * x`, so any arbitrary value
  `sc` holds there is discarded.
- Value *gradients*: `(1 - mask)` drops gradient flow back to the pre-assign
  `x` at overwritten entries — documented in-place semantics.

### RHS broadcasting (`_broadcast_to`, `tensor.py:360`)

Enforces NumPy left-padding rules by hand (reshape to leading `1`s then `expand`),
so `x[:, 2:5] = rows(6,3)`, `x[:, 2:5] = row(3,)`, `x[0::2] = scalar`, and
mismatched shapes (`x[0] = (5,1)`) behave like NumPy (the last raises `ValueError`
instead of NumPy's `could not broadcast`).

### Diagnostics

- `False`-positive selection sizes (`x[:5]` on a smaller axis is clamped by
  `slice.indices`), empty selections are a no-op, out-of-range integers raise
  `IndexError`, `step == 0` raises `ValueError` via `slice.indices`.

---

## `Eq` (`mlops.py:83`)

A no-gradient `Function` wrapping the existing element-wise `BinaryOps.CMPEQ`
(already present on NumPy, Rust `rust_backend.cmpeq`, and OpenCL `"=="`). It is
auto-registered to `Tensor.eq` (`tensor.py:496`), which the one-hot construction
uses via `Tensor.broadcasted`. Its backward returns `None` for both parents
(indices are lookup positions, not differentiable inputs).

---

## Autograd summary

| Expression | Mechanism |
|---|---|
| `table.gather(0, idx)` | gradient to `table` via `Mul/Sum` in `matmul.backward`; repeated rows accumulate |
| `x[i] = v`, `x[s] = v` | update is `mask*sc + (1-mask)*x`; grad to `x` = `(1-mask)*g` (zeros at overwritten entries), grad to `v` = `mask*g` |
| `x[:, ::2] = v` | grad to `v` flows through `matmul` (`O^T @ (mask*g)`); grad to `x` masked out over the selection |
| `x[:] = v` | plain assign, grad to `x` = 0 (fully replaced) |

**Note (in-place semantics):** because assignment rebinds `lazydata` to the scatter
result, the resulting gradient is the derivative w.r.t. the *pre-assign* tensor
restricted to non-overwritten entries. This matches PyTorch's "value stored in a
leaf after in-place write" semantics for construct-then-use buffers such as RoPE
`pe`; it is not a general differentiable in-place update.

---

## Embedding refactor (`nn.py:103`)

```python
def forward(self, x: Tensor):
    return self.embedding.value[x]        # gather(0, x): (B,S) → (B,S,D)
```

Replaces the old `for b in range(batch): for s in range(seq_len): int(x[b][s]...)`
loop. The forward path is now a graph of lazy ops; indices are only realized for
validation. `cnn_test`/`nn_test` embedding tests (values + gradients vs Torch)
pass unchanged.

---

## Edge cases

- **Repeated indices** — gradient accumulates; forward picks the same row.
- **Negative indices** — normalized with `% size`; out-of-range below `-size` raises.
- **Float indices** — integral floats accepted on load (tensors are stored float32);
  non-integral floats raise `ValueError`.
- **Empty selections** — `x[5:3] = v` is a no-op; shapes/values unchanged.
- **`x[::-1] = v`** — ordered scatter with descending `sel` matches NumPy exactly.
- **Broadcast RHS** — scalar / row / `(n,)` values fill the full selection.

---

## Testing

`tests/test_gather_setitem.py` (`python -m unittest tests.test_gather_setitem`,
22 tests):

- gather forward vs NumPy/Torch, dim 0 and dim 1, negative indices
- repeated indices: forward + gradient accumulation (vs Torch and hand-derived)
- gather error cases (`ValueError` on floats/bool, `IndexError` OOB)
- `Tensor.__getitem__` dispatch and refactored `Embedding` (values + grads vs Torch)
- `__setitem__`: int scalar, `x[row]`, raw slices, `0::2`/`1::2`, `...::` variants,
  broadcast RHS, `[::-1]`, full assign, scalar fill — all vs NumPy
- RoPE construction (`pe[:, 0::2] = sin(...)`, `pe[:, 1::2] = cos(...)`) vs NumPy
  and Torch
- error cases (`ValueError`, `IndexError`, `NotImplementedError`)
- GPU forward (skipped when no OpenCL device)

Full suite (Rust + GPU): `python -m unittest tests.mlops_test tests.nn_test
tests.indexing_test tests.test_gather_setitem tests.test_ops_gpu` ⇨ 144 OK.
NumPy backend (`USE_RUST=0`): 109 OK.
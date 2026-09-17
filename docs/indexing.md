# Tensor Indexing: Forward and Backward

## Source Files

| File | Role |
|---|---|
| `tensor.py:214-311` | `Tensor.__getitem__` — index parsing + primitive-op composition |
| `mlops.py:106-153` | `Strided(Function)` — strided gather + scatter backward |
| `helpers.py:85-89` | `gen_stride()` — row-major element strides for a shape |
| `llops/ops_gpu.py` | GPU fusion guards for STRIDED / RESHAPE / FLIP |
| `tests/indexing_test.py` | Online test suite (forward + autograd, CPU + GPU) |

---

## What it does

`Tensor.__getitem__` implements NumPy/PyTorch-style indexing without adding any
new backend kernels. Every index expression decomposes into **existing** movement
ops (`SLICE`, `STRIDED`, `FLIP`, `RESHAPE`), stays lazy, and — because the ops are
composed as differentiable `Function`s — supports full autograd (including
integer-index and stepped-slice gradients).

Supported forms:

- **Integers** — `x[2]`, `x[-1]` (drops that axis; Python bounds semantics)
- **Slices** — `x[1:4]`, `x[:N]`, `x[2:100]`, clamped out-of-range bounds
- **Stepped slices** — `x[::2]`, `x[1::2]`, `x[2:8:3]`
- **Negative steps** — `x[::-1]`, `x[4:0:-2]`, `x[...,::-1]`
- **Ellipsis** — `x[..., ::2]` (single ellipsis expanded to full slices)
- **Newaxis** — `x[None, :, :]`, `cos[None, None, :]` (size-1 dim insertion)
- **Mixed** — `x[1, :, 2:5:2]`, `x[None, 0, ...]`

---

## The Forward Pass

### High-level pipeline

```
          integers/slices incl. steps/negative → flip → reshape
x ──→ SLICE ──→ STRIDED ──→ FLIP ──→ RESHAPE ──→ result
             (x[::2])     (x[:: -1])  (drop ints / insert None)
```

Each index is normalized per-dimension against the source shape, then executed as:

1. **`Slice`** — `SLICE = PAD + SHRINK` moves the window `(start, stop)` per axis.
2. **`Strided`** — `STRIDED` gathers every `step`-th element inside the window
   (strides in row-major *element* units via `gen_stride(block_shape) * step`).
3. **`Flip`** — negative-step slices first select the reversed window, then
   `FLIP` reverses it to the ascending logical result.
4. **`Reshape`** — drops integer-indexed axes and inserts `None` (newaxis) axes.

### Index parsing (`tensor.py:214`)

`value` → list of elements; each element is one of:

| Index | Effect |
|---|---|
| `int` (not `bool`) | bounds check, select 1-element window, mark for later drop |
| `slice` | `slice.indices(dim)` → `(start, stop, step)`; clamps `start`/`stop`; `step==0` raises `ValueError` |
| `Ellipsis` | exactly one; expanded to `(ndim - n_real)` full slices |
| `None` | newaxis: recorded in the final shape only |
| anything else | `IndexError` |

The loop emits four per-axis arrays:

- `block_arg` — `(start, stop)` windows fed to `Slice`
- `pip_shape` — pipeline shape (after slicing, before int-drop/None-insert)
- `block_shape` — window lengths (`stop - start`), used for stride baking
- `steps` / `flip_axes` — gather strides and which axes to reverse

Untouched trailing dims are appended as full slices.

### Int indexing

Python semantics: valid range is `-dim <= v < dim`, else `IndexError`
(`tensor.py:241`). A negative `v` becomes `v + dim`; the 1-element window is
sliced and the axis later removed by `Reshape` — no separate kernel.

### Negative steps

`slice.indices` gives `(start, stop, step)` with `step < 0`; the selected indices
are `start, start+step, ..., last`. The block is normalized to the *reversed*
window `(last, start+1)` (ascending, `step=+abs(step)`), sliced, then reversed
with `Flip` (`tensor.py:259-267`):

```
x = [0 1 2 3 4]     x[::-1]  →  indices 4,3,2,1,0
  Slice (0,5)  →  [0 1 2 3 4]
  Flip        →  [4 3 2 1 0]
```

### Ellipsis and newaxis

- `x[..., ::2]` → ellipsis replaced by full slices so `::2` lands on the last axis.
- `x[None, :, :]` → `None` contributes a size-`1` dim to `final_shape`; because
  `final_shape != pip_shape`, a trailing `Reshape` inserts it.

---

## Strided: forward and backward (`mlops.py:106`)

`Strided.forward` computes logical strides with `gen_stride(block_shape)` and
multiplies each by the step, then issues `MovementOps.STRIDED`.

`Strided.backward` scatters each output-gradient element back to position
`k * step` inside the block, with zeros between (a scatter view, not a copy):

```
out[n] = in[n*step]                    out.shape = (n,)

grad path (per stepped axis, step=3, block length=5):
  og: [g0 g1]                      (n = 2)
  RESHAPE → [g0 g1] → (2, 1)
  PAD     → (2, 3)   gap of step-1 zeros
  RESHAPE → (6,)     interleaved [g0 0 0 g1 0 0]
  shrink  → (5,)     fit back into the block (PAD if block is longer)
```

Multiple stepped axes are handled per axis, in sequence.

---

## Autograd summary

| Expression | `grad(x)` mechanism |
|---|---|
| `x[2]`, `x[-1]` | `Reshape/Slice.backward` puts `output_grad` back on the 1-element window |
| `x[1:4]` | `Slice.backward` (SHRINK → PAD) zero-pads outside the window |
| `x[::2]` | `Strided.backward` scatters to `k*step` positions |
| `x[::-1]` | `Flip.backward` re-applies `FLIP` (involution) |
| `x[..., ::2]`, `x[None, ...]` | composition of the above with `Expand/Reshape` |

All backward passes compose, so `x[..., ::2]` elementwise loss gradients work.

---

## GPU backend fusion guards (`llops/ops_gpu.py`)

The GPU executor fuses movement ops by relabeling strides/offsets **in place** on
shared leaf buffers. Indexing exposed three fusion bugs, fixed by materializing
the source (`NeedRealize`) instead of relabeling a view in-place:

| Handler | Fix |
|---|---|
| `STRIDED` | refuse to fuse onto a source carrying an `offset` (misread relabeled strides) |
| `RESHAPE` | materialize any non-contiguous view; keep the all-zero-stride (broadcast constant) fast path |
| `FLIP` | refuse to fuse onto an offset-carrying view; compute the base offset incrementally so consecutive flips compose (double flip = identity) |

`Tensor.reshape` also gained a guard: the `-1` inference size is only computed
when `-1 is in shape`, avoiding a `ZeroDivisionError` on 0-size targets such as
`x[:0]`.

---

## Edge cases

- **Empty slices** — `x[:0]`, `x[100:200]`, `x[::-100]` produce correct shapes on
  CPU/Rust (`(0, ...)`, or `(1, ...)` for `x[::-100]` per NumPy semantics).
- **Out-of-range** — clamped like Python; out-of-range integers raise `IndexError`.
- **`step == 0`** — raises `ValueError` (matches `slice.indices`).
- **Booleans** — rejected as indices (`IndexError`), avoiding `True == 1` traps.

---

## Documented backend limitations

1. **GPU negative-step gradients** — negative-step (`FLIP`-composed) indexing has
   correct forward values on GPU, but its gradients can be wrong: the GPU movement
   op fusion mutates the shared leaf buffer in place, and the grad graph references
   the same leaf from both the forward view chain and the accumulation branch,
   which clobber each other's metadata. CPU (Rust and NumPy) gradients are correct.
2. **GPU empty slices** — 0-size OpenCL buffers are impossible
   (`INVALID_BUFFER_SIZE`), so empty results fail at realize on GPU. Shapes are
   correct; CPU/Rust realize empties fine.
3. Torch rejects negative-step slices, so negative-step tests compare against
   NumPy references; positive-step tests compare against Torch.

---

## Testing

`tests/indexing_test.py` (`python -m unittest tests.indexing_test`, 13 tests):

- forward values for ints / slices / steps / negative steps / ellipsis / newaxis
- clamped and out-of-range bounds
- autograd vs Torch (positive steps) and vs NumPy mask gradients (negative steps)
- error cases (`IndexError`, `ValueError`)
- empty-slice shapes
- GPU forward + GPU positive-step autograd (skipped if no OpenCL device)
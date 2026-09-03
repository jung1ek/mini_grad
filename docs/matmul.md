# Matrix Multiplication (`matmul`): Expand → Multiply → Sum

## Source

`tensor.py:304-312` — the entire implementation is **9 lines**.

```python
def matmul(self: Tensor, other: Tensor):
    x, y, dx, dy = self, other, len(self.shape), len(other.shape)
    assert x.shape[-1] == y.shape[axis_y:=-min(len(y.shape),2)], "Cannot matmul shapes."
    x = x.reshape(*x.shape[0:-1], *[1]*min(dx-1, dy-1, 1), x.shape[-1])
    y = y.reshape(*y.shape[0:-2], *[1]*min(dx-1, dy-1, 1), *y.shape[axis_y:]).transpose(-1, axis_y)
    return (x * y).sum(axis=-1)
```

## The Core Insight

`C[i,j] = sum_k A[i,k] * B[k,j]`

Matmul is an **outer product followed by a sum over the shared dimension**. By expanding both tensors into a shared shape, we turn it into a single element-wise multiply plus a reduce-sum.

## How It Works: Step by Step

### Step 0 — Validate Shapes

```python
assert x.shape[-1] == y.shape[-min(len(y.shape),2)]
```

| Input shapes | `axis_y` | Check |
|---|---|---|
| `(2,3) @ (3,4)` | `-min(2,2) = -2` | `x.shape[-1]=3 == y.shape[-2]=3` |
| `(2,3,4) @ (4,5)` | `-min(2,2) = -2` | `x.shape[-1]=4 == y.shape[-2]=4` |
| `(2,3) @ (4,)` | `-min(1,2) = -1` | `x.shape[-1]=3 == y.shape[-1]=3` |

### Step 1 — Reshape for Broadcasting

```python
x = x.reshape(*x.shape[0:-1], *[1]*min(dx-1, dy-1, 1), x.shape[-1])
y = y.reshape(*y.shape[0:-2], *[1]*min(dx-1, dy-1, 1), *y.shape[axis_y:]).transpose(-1, axis_y)
```

The `min(dx-1, dy-1, 1)` term inserts a broadcast dimension **between the batch dims and the feature dims** when the input ranks differ. This allows `(M,K) @ (K,N)` and batch variants to share the same code path.

**Example 1: 2D @ 2D — `(2,3) @ (3,4)`**

```
x.shape = (2, 3)    y.shape = (3, 4)

dx=2, dy=2
min(dx-1, dy-1, 1) = min(1, 1, 1) = 1

x.reshape(*x.shape[0:-1], *[1]*1, x.shape[-1])     →  x.reshape(2, 1, 3)
y.reshape(*y.shape[0:-2], *[1]*1, *y.shape[axis_y:]) → y.reshape(1, 3, 4)

y.transpose(-1, -2)  →  y.permute(0, 2, 1)  →  y.shape = (1, 4, 3)
```

**Example 2: batched 3D @ 2D — `(2,3,4) @ (4,5)`**

```
x.shape = (2, 3, 4)    y.shape = (4, 5)

dx=3, dy=2
min(dx-1, dy-1, 1) = min(2, 1, 1) = 1

x.reshape(*x.shape[0:-1], *[1]*1, x.shape[-1])   → x.reshape(2, 3, 1, 4)
y.reshape(*y.shape[0:-2], *[1]*1, *y.shape[-2:]) → y.reshape( 1, 1, 4, 5)

y.transpose(-1, -2)  →  y.permute(0, 1, 3, 2)  →  y.shape = (1, 1, 5, 4)
```

### Step 2 — Element-wise Multiply (implicit Expand via Broadcast)

The `*` operator calls `Tensor.broadcasted(Tensor._mul, x, y)`, which:

1. **Pads ranks** — adds `1` dims to the left so both have the same ndim
2. **Computes output shape** — takes `max(sx, sy)` per dimension
3. **Expands each input** — calls `Expand.apply(t, ret_shape)`
4. **Applies `Mul`** — element-wise multiply

Continuing example 1:

```
Before broadcasted:
  x.shape = (2, 1, 3)
  y.shape = (1, 4, 3)

broadcasted pads nothing (both already 3-dim):
  x.shape → (2, 1, 3)    → expand to (2, 4, 3)
  y.shape → (1, 4, 3)    → expand to (2, 4, 3)

  x_expanded:                      y_expanded:
  ┌─────────────────────┐         ┌─────────────────────┐
  │ [a00 a01 a02]  ─┐   │         │ [b00 b10 b20]       │
  │ [a00 a01 a02]   │ 4x│         │ [b01 b11 b21]       │
  │ [a00 a01 a02]   ←┘   │         │ [b02 b12 b22]       │
  │ [a00 a01 a02]       │         │ [b03 b13 b23]       │
  ├─────────────────────┤         ├─────────────────────┤
  │ [a10 a11 a12]  ─┐   │         │ [b00 b10 b20]       │
  │ [a10 a11 a12]   │ 4x│         │ [b01 b11 b21]       │
  │ [a10 a11 a12]   ←┘   │         │ [b02 b12 b22]       │
  │ [a10 a11 a12]       │         │ [b03 b13 b23]       │
  └─────────────────────┘         └─────────────────────┘

  product = x * y  →  shape (2, 4, 3):

  ┌─────────────────────────────────────┐
  │ a00*b00  a01*b10  a02*b20   ← row0 │
  │ a00*b01  a01*b11  a02*b21   ← row1 │
  │ a00*b02  a01*b12  a02*b22   ← row2 │
  │ a00*b03  a01*b13  a02*b23   ← row3 │
  ├─────────────────────────────────────┤
  │ a10*b00  a11*b10  a12*b20   ← row0 │
  │ a10*b01  a11*b11  a12*b21   ← row1 │
  │ a10*b02  a11*b12  a12*b22   ← row2 │
  │ a10*b03  a11*b13  a12*b23   ← row3 │
  └─────────────────────────────────────┘
```

### Step 3 — Sum over Last Axis

```python
return (x * y).sum(axis=-1)
```

```
product shape (2, 4, 3)  →  sum(-1)  →  output shape (2, 4)

Output C:
┌──────────────────────────┐
│ Σa0k*b0k  Σa0k*b1k  ... │   C[0,:] = A[0,:] @ B
│  = 6.0      = 6.0        │
├──────────────────────────┤
│ Σa1k*b0k  Σa1k*b1k  ... │   C[1,:] = A[1,:] @ B
│  = 15.0     = 15.0       │
└──────────────────────────┘

                     ┌───┬───┬───┬───┐
  A (2,3) @ B (3,4) │ 6 │ 6 │ 6 │ 6 │
                     ├───┼───┼───┼───┤
                     │15 │15 │15 │15 │
                     └───┴───┴───┴───┘
```

## Full Flow Diagram (2D Example)

```
A: (2,3)              B: (3,4)
┌───┬───┬───┐         ┌───┬───┬───┬───┐
│ a0│ a1│ a2│         │b00│b01│b02│b03│
├───┼───┼───┤         ├───┼───┼───┼───┤
│ a3│ a4│ a5│         │b10│b11│b12│b13│
└───┴───┴───┘         ├───┼───┼───┼───┤
                       │b20│b21│b22│b23│
                       └───┴───┴───┴───┘
       │                        │
       │ Reshape(2,1,3)         │ Reshape(1,3,4) ── transpose(-1,-2) ──→ (1,4,3)
       ▼                        ▼
  (2, 1, 3)                (1, 4, 3)
       │                        │
       │ Expand(2,4,3)          │ Expand(2,4,3)
       ▼                        ▼
  (2, 4, 3)                (2, 4, 3)
       │                        │
       └───────── Mul ──────────┘
                        │
                        ▼
                   product: (2, 4, 3)
                        │
                        │ Sum(axis=-1)
                        ▼
                   output: (2, 4)
```

## Backward Pass

The gradient flows through `Sum` first, then `Mul`.

### Chain Rule Structure

```
         A ──┐
              ├── Expand ──┐
              │            │
              │            ├── Mul ──┐
              │            │         │
              ├── Expand ──┘         │
         B ──┐                       │
              ├── Transpose ──┐      │
              │               ├── Sum ──→ C
              └── Reshape ────┘      │
              (implicit)             │
                                     ▼
                                  output_grad
```

### `Sum.backward` (from `mlops.py:163`)

```python
def backward(self, output_grad):
    grad = output_grad
    if not self.keepdim:
        # axis=-1, so insert 1 at last position
        new_shape = keepdim_shape_from_reduced(shape, axis, ndim)
        grad = grad.reshape(new_shape)   # (2,4) → (2,4,1)
    return grad.expand(input_shape)      # (2,4,1) → (2,4,3)
```

After `Sum.backward`, the gradient has shape `(2,4,3)` — the same as the product.

### `Mul.backward` (from `mlops.py:6`)

```python
def backward(self, output_grad):
    x, y = self.saved_tensors         # x=expanded_A, y=expanded_B
    dx = output_grad * y              # (2,4,3) * (2,4,3)
    dy = output_grad * x              # (2,4,3) * (2,4,3)
    return dx, dy
```

### `Expand.backward` (from `mlops.py:152`)

```python
def backward(self, output_grad):
    # Sum over axes where input had size 1
    return output_grad.reduce_op(SUM, shape_to_axis(input_shape, output_grad.shape), True)
```

So for `dx` with shape `(2,4,3)` to reduce back to `A`'s shape `(2,1,3)`:
- `shape_to_axis((2,1,3), (2,4,3))` = `[1]` (axis 1 differs)
- Sum over axis 1: `(2,4,3) → sum(1) → (2,1,3)` ✓

Then the `Reshape.backward` undoes the reshape back to `(2,3)`.

### Result

```
grad_A = reshape(sum_axis1(  output_grad * B_original_transposed  ))
grad_B = reshape(transpose(  sum_axis0(A_original * output_grad)  ))

Which is equivalent to:
grad_A = output_grad @ B^T     (conceptually)
grad_B = A^T @ output_grad     (conceptually)
```

## Edge Cases

### 1D @ 2D: `(3,) @ (3,4)`

```python
x.shape = (3,)      y.shape = (3, 4)
dx=1, dy=2
axis_y = -min(2,2) = -2

min(dx-1, dy-1, 1) = min(0, 1, 1) = 0   ← no batch dim inserted

x.reshape(*x.shape[0:-1], *[], x.shape[-1])   → x.reshape(3)  (no-op)
y.reshape(*y.shape[0:-2], *[], *y.shape[-2:]) → y.reshape(3, 4)  (no-op)
y.transpose(-1, -2)  → y.shape = (4, 3)

# broadcast: (3,) vs (4,3)
# padded: x→(1,3), y→(4,3)
# expand x: (4,3)
# mul → (4,3), sum(-1) → (4,)
```

### 2D @ 1D: `(2,3) @ (3,)`

```python
x.shape = (2,3)      y.shape = (3,)
dx=2, dy=1
axis_y = -min(1,2) = -1

min(dx-1, dy-1, 1) = min(1, 0, 1) = 0

x.reshape(*x.shape[0:-1], *[], x.shape[-1])   → x.reshape(2, 3)
y.reshape(*y.shape[0:-2], *[], *y.shape[axis_y:]) → y.reshape(3)
y.transpose(-1, -1)  → no-op  (y stays (3,))

# broadcast: (2,3) vs (3,)
# padded: (2,3) vs (1,3)
# expand both: (2,3)
# mul → (2,3), sum(-1) → (2,)
```

## Key Files Reference

| File | What it contains |
|---|---|
| `tensor.py:244-255` | `broadcasted()` — shape alignment + expand |
| `tensor.py:304-312` | `matmul()` — the 9-line implementation |
| `mlops.py:6-13` | `Mul.forward` / `Mul.backward` |
| `mlops.py:146-153` | `Expand.forward` / `Expand.backward` |
| `mlops.py:156-175` | `Sum.forward` / `Sum.backward` |
| `helpers.py:20-22` | `shape_to_axis()` — find axes that differ |

# MiniGrad Operations: Implementation Guide

All tensor operations in MiniGrad decompose into a small set of **primitive ops**:
`Reshape`, `Expand`, `Permute`, `Sum`, and element-wise `Mul`/`Add`.

> The key insight: even complex ops like `matmul`, `conv2d`, and `pooling` are built by composing these primitives.

---

## 1. Primitive Movement Ops

### 1.1 Reshape — `MovementOps.RESHAPE`

Changes the logical shape of a tensor **without moving data**.

```
Input:  shape (2, 6)
Data:   [a b c d e f g h i j k l]

Reshape(3, 4)
Output: shape (3, 4)
Data:   [a b c d]
        [e f g h]
        [i j k l]
```

**Forward:** `x.movement_op(RESHAPE, new_shape)`  
**Backward:** Undo via `RESHAPE` back to `input_shape`.

---

### 1.2 Expand — `MovementOps.EXPAND`

Broadcasts a dimension of size **1** to a larger size by **virtually repeating** elements.
No data is copied — it just sets stride to 0 on the broadcast axis.

```
Input:  shape (1, 3)          Output: shape (4, 3)
        ┌───┬───┬───┐                 ┌───┬───┬───┐
        │ a │ b │ c │                 │ a │ b │ c │
        └───┴───┴───┘                 ├───┼───┼───┤
                                      │ a │ b │ c │
                                      ├───┼───┼───┤
                                      │ a │ b │ c │
                                      ├───┼───┼───┤
                                      │ a │ b │ c │
                                      └───┴───┴───┘
         dim 0: stride = 0  →  all rows read from same offset
```

**Forward:** `x.movement_op(EXPAND, target_shape)`  
**Backward:** Sum the gradient along the expanded axes to recover original shape:

`grad.movement_op(SUM, shape_to_axis(input_shape, output_shape), keepdim=True)`

---

### 1.3 Permute — `MovementOps.PERMUTE`

Reorders dimensions (like `transpose` with arbitrary axis order).

```
Input:  shape (2, 3, 5)     Permute(2, 0, 1) → shape (5, 2, 3)

        axis 0 → 2
        axis 1 → 0
        axis 2 → 1
```

**Forward:** `x.movement_op(PERMUTE, order)`  
**Backward:** Apply the **inverse** permutation.

```python
# Inverse: sort indices by their position in input_order
backward_order = tuple(sorted(range(n), key=lambda i: input_order.index(i)))
```

---

### 1.4 Sum (Reduce) — `ReduceOps.SUM`

Collapses a tensor along specified axes by summing.

```
Input:  shape (2, 3)
        ┌───┬───┬───┐
        │ 1 │ 2 │ 3 │
        ├───┼───┼───┤
        │ 4 │ 5 │ 6 │
        └───┴───┴───┘

Sum(axis=0)      → shape (3,)     Sum(axis=1)      → shape (2,)
  [1+4, 2+5, 3+6] = [5, 7, 9]      [1+2+3, 4+5+6] = [6, 15]

Sum(axis=1, keepdim=True) → shape (2, 1)
  [[6], [15]]
```

**Forward:** `x.reduce_op(SUM, axis, keepdim)`  
**Backward:** Reshape grad back to `keepdim` shape (if needed), then `EXPAND` back to input shape.

```python
def backward(grad):
    if not keepdim:
        grad = grad.reshape(keepdim_shape)   # re-insert 1s on reduced axes
    return grad.expand(input_shape)          # broatcast upstream gradient
```

This is the **inverse of Expand**: `Expand` broadcasts forward → `Sum` reduces backward.

---

## 2. Matrix Multiplication: `tensor.py:304`

Matmul is implemented as **expand → multiply → sum** — the "outer product + reduction" trick.

### The Algorithm

```python
def matmul(self, other):
    # 1. Reshape both to add broadcast dims for batched matmul
    x = self.reshape(*self.shape[:-1], *[1]*min(dx-1,dy-1,1), self.shape[-1])
    y = other.reshape(*other.shape[:-2], *[1]*min(dx-1,dy-1,1), *other.shape[-2:])
      .transpose(-1, -2)  # align the sum dimension

    # 2. Element-wise multiply (implicitly expands via broadcasting)
    # 3. Sum over the last axis
    return (x * y).sum(axis=-1)
```

### Visual Example: `A(2,3) @ B(3,4)` → `C(2,4)`

```
Step 1: Reshape & Transpose
────────────────────────────
  A: (2, 3)          B: (3, 4)          B^T: (4, 3)

Step 2: Expand to same shape for element-wise multiply
───────────────────────────────────────────────────────

  A_expanded: (2, 4, 3)          B^T_expanded: (2, 4, 3)
  ┌─────────────────────┐        ┌─────────────────────┐
  │ a00 a01 a02 │ repeat│        │ b00 b10 b20 │ b00… │
  │ a00 a01 a02 │  4x   │        │ b01 b11 b21 │ b01… │
  │ a00 a01 a02 │       │        │ b02 b12 b22 │ b02… │
  │ a00 a01 a02 │       │        │ b03 b13 b23 │ b03… │
  ├─────────────────────┤        ├─────────────────────┤
  │ a10 a11 a12 │ repeat│        │ (same as above)     │
  │ a10 a11 a12 │  4x   │        │                     │
  │ a10 a11 a12 │       │        │                     │
  │ a10 a11 a12 │       │        │                     │
  └─────────────────────┘        └─────────────────────┘
                  \                   /
             Step 3: Mul   (element-wise)
                        ↓
        (2, 4, 3) product tensor (each cell = A_row_k * B_col_k)

             Step 4: Sum(axis=-1)
                        ↓
        C: (2, 4)  = [[a0·b0, a0·b1, a0·b2, a0·b3],
                       [a1·b0, a1·b1, a1·b2, a1·b3]]
```

### Why this works

`C[i,j] = sum_k A[i,k] * B[k,j]`

By transposing `B` to `(j,k)`, we align the `k` axis so that multiplying `A_expanded[i,j,k] * B_expanded[i,j,k]` and summing over `k` yields exactly the dot product.

### Backward

```python
# grad w.r.t A = grad @ B^T   →  matmul(grad, B.transpose())
# grad w.r.t B = A^T @ grad   →  matmul(A.transpose(), grad)
```

These are computed at the `Mul` and `Sum` level:
- `Sum.backward` → expands the gradient along axis=-1
- `Mul.backward` → distributes gradient to each parent

---

## 3. Broadcasting (Binary Ops): `tensor.py:244`

All binary ops (`add`, `mul`, `sub`, `pow`) go through `broadcasted()`:

```python
def broadcasted(fxn, x, y):
    # 1. Align ndim by left-padding shape with 1s
    x, y = [t.reshape([1]*(max_ndim - t.ndim) + list(t.shape)) for t in [x, y]]

    # 2. Compute output shape: max of each dimension
    ret_shape = tuple(max(sx, sy) for sx, sy in zip(x.shape, y.shape))

    # 3. Expand both to output shape, then apply op
    return fxn.apply(x.expand(*ret_shape), y.expand(*ret_shape))
```

### Visual: `(3,) + (1,)` → `(1,3) + (1,1)` → both `(1,3)` → result `(1,3)`

```
x: [1, 2, 3]       y: [5]

Reshape:           Reshape:
  x: (1, 3)          y: (1, 1)

Expand:            Expand:
  x: (1, 3)          y: (1, 3)
  [1, 2, 3]          [5, 5, 5]

Add:
  [1+5, 2+5, 3+5] = [6, 7, 8]
```

### Backward of binary ops

| Op  | `grad(x)`     | `grad(y)`     |
|-----|---------------|----------------|
| Add | `output_grad` | `output_grad`  |
| Mul | `output_grad * y` | `output_grad * x` |
| Sub | `output_grad` | `-output_grad` |
| Pow | `y * x^(y-1) * grad` | `log(x) * x^y * grad` |

The sum-reduction from `Expand.backward` automatically handles broadcasting in the backward pass.

---

## 4. Reduce Ops: Sum, Max, Mean, Var

### Sum (`Sum`, `mlops.py:156`)

```
Forward:  reduce_op(SUM, axis, keepdim)
Backward: if not keepdim → reshape to keepdim_shape
          expand back to input_shape
```

### Max (`Max`, `mlops.py:106`)

Max backward uses the "straight-through estimator":

```python
def backward(grad_output):
    max_is_1s = (x == ret_expanded)       # 1-hot mask of max locations
    div = max_is_1s.sum(axis, keepdim)    # count of tied max values
    max_is_amount = max_is_1s / div       # divide gradient equally among ties
    return max_is_amount * grad_output_expanded
```

### Mean, Var, Std

Mean is `Sum / N`:

```python
def mean(self, axis=None):
    out = self.sum(axis=axis, keepdim=keepdim)
    return out * (prod(out.shape) / prod(self.shape))
```

Var and Std are expressed as compositions of mean, square, and sqrt.

---

## 5. Pooling: `tensor.py:324`

Pooling uses **reshape tricks** instead of explicit loops.

### Visual: MaxPool2d with 2×2 kernel

```
Input:  (1, 1, 4, 4)          Reshape: (1, 1, 2, 2, 2, 2)
                              ┌──────────┬──────────┐
┌────┬────┬────┬────┐         │ group 0  │ group 1  │
│ 1  │ 2  │ 3  │ 4  │         ├────┬─────┼────┬─────┤
├────┼────┼────┼────┤         │ 1  │ 2   │ 3  │ 4   │
│ 5  │ 6  │ 7  │ 8  │         │ 5  │ 6   │ 7  │ 8   │
├────┼────┼────┼────┤         ├────┴─────┼────┴─────┤
│ 9  │ 10 │ 11 │ 12 │         │ group 2  │ group 3  │
├────┼────┼────┼────┤         ├────┬─────┼────┬─────┤
│ 13 │ 14 │ 15 │ 16 │         │ 9  │ 10  │ 11 │ 12  │
└────┴────┴────┴────┘         │ 13 │ 14  │ 15 │ 16  │
                              └────┴─────┴────┴─────┘

    _pool2d reshapes (N, C, H, W) → (N, C, H//py, py, W//px, px)

    max(axis=(3,5)) → (1, 1, 2, 2)    # max over the py, px dims
    mean(axis=(3,5)) → (1, 1, 2, 2)   # average over the py, px dims
```

```
Result: (1, 1, 2, 2)
┌──────┬──────┐
│  6   │  8   │
├──────┼──────┤
│  14  │  16  │
└──────┴──────┘
```

---

## 6. Conv2d: `mlops.py:196`

Conv2d is implemented via `im2col` — the sliding window is expressed as a **convolution processing op** rather than explicit expand-matmul.

```
Forward:  processing_op(CONV, weight, conv_args)
Backward:
  - dx:   Conv transpose (flip weights, swap in/out channels, apply stride upsample)
  - dw:   Conv of input with output_grad (each batch becomes a channel group)
```

The `ConvArgs` namedtuple holds stride, dilation, padding, output shape, etc.

---

## 7. Summary: Op Composition Table

| High-level op | Composition |
|---------------|-------------|
| `A + B` | `reshape → expand → add` |
| `A * B` | `reshape → expand → mul` |
| `A @ B` | `reshape → transpose → expand → mul → sum(-1)` |
| `sum(axis)` | `reduce(SUM)` |
| `mean(axis)` | `reduce(SUM) * (N_reduced / N_total)` |
| `max(axis)` | `reduce(MAX)` |
| `max_pool2d` | `reshape → reduce(MAX)` |
| `avg_pool2d` | `reshape → reduce(SUM) * (1/kernel_size)` |
| `conv2d` | `processing_op(CONV)` |
| `softmax` | `exp / sum(exp)` |
| `layer_norm` | `mean → sub → pow(2) → mean → sqrt → div` |

---

## 8. Architecture Cheat Sheet

```
Tensor (user-facing)
  │
  ├── lazydata: LazyBuffer         # lazy computation graph
  ├── grad: Optional[Tensor]       # accumulated gradient
  ├── _ctx: Function               # operation that created this tensor
  │
  └── backward() → topo-sort → chain-rule

Function (operation context)
  ├── forward(lazydata, ...) → lazydata
  └── backward(grad) → parent grads

LazyBuffer (computation graph node)
  ├── op: LazyOp  (op, src[], arg)
  ├── shape: tuple
  └── realized: DeviceBuffer (after computation)

Core Primitives:
  MovementOps: RESHAPE | EXPAND | PERMUTE | PAD | SHRINK | FLIP | MASKED_FILL | STRIDED
  BinaryOps:   MUL | ADD | SUB | POW | DIV | CMPEQ
  ReduceOps:   SUM | MAX
  UnaryOps:    RELU | EXP | LOG | NEG | RECIPROCAL | SIGN | NOOP
  ProcessingOps: CONV | CONV1D
```

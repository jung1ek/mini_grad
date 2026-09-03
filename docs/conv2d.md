# Convolution (Conv2D): Forward and Backward

## Source Files

| File | Role |
|---|---|
| `tensor.py:334-337` | `Tensor.conv2d()` — user-facing API |
| `mlops.py:196-234` | `Conv2D.forward` / `Conv2D.backward` |
| `ops_cpu.py:57-63` | `CPUBuffer.processing_op(CONV)` — the actual GEMM |
| `helpers.py:47-71` | `get_conv_args()` — parameter computation |

---

## The Forward Pass

### High-Level Flow

```
Input x: (N, C_in, H, W)
Weight w: (C_out, C_in, H_k, W_k)
Output: (N, C_out, H_out, W_out)

        x ──→ im2col (STRIDED view) ──┐
                                       ├── einsum GEMM ──→ reshape ──→ output
        w ──→ reshape(groups) ────────┘
```

### Step 1: Compute Convolution Arguments (`get_conv_args`)

From `helpers.py:47`:

```python
ConvArgs = namedtuple("ConvArgs", [
    'H', 'W',         # kernel spatial size
    'groups',         # number of groups
    'rcout',          # output channels per group = cout/groups
    'cin',            # input channels per group = cin/groups
    'oy', 'ox',       # output spatial size
    'iy', 'ix',       # input spatial size
    'sy', 'sx',       # stride
    'bs',             # batch size
    'cout',           # total output channels
    'py', 'py_', 'px', 'px_',  # padding (before, after for H and W)
    'dy', 'dx',       # dilation
    'out_shape'       # (N, C_out, H_out, W_out)
])
```

Key formulas:

```
H_out = (H_in + pad_top + pad_bottom - dilation * (H_k - 1) - 1) / stride + 1
W_out = (W_in + pad_left + pad_right - dilation * (W_k - 1) - 1) / stride + 1
```

### Step 2: im2col — Unfold Sliding Windows (`ops_cpu.py:59`)

The `STRIDED` movement op creates a **view** of the input where each (H_k, W_k) receptive field is materialized as a separate slice, without copying data.

```python
tx = x.movement_op(MovementOps.STRIDED, (
    (C.bs, C.groups * C.cin * x.shape[2] * x.shape[3]),  # batch stride
    (C.groups, C.cin * x.shape[2] * x.shape[3]),          # group stride
    (C.oy, C.sy * x.shape[3]),                             # output y stride
    (C.ox, C.sx),                                          # output x stride
    (C.cin, x.shape[2] * x.shape[3]),                      # input channel stride
    (C.H, C.dy * x.shape[3]),                              # kernel y stride
    (C.W, C.dx),                                           # kernel x stride
))
```

**Result shape:** `(N, groups, oy, ox, cin_per_group, H_k, W_k)`

```
Input x (N=1, C_in=4, H=5, W=5)        im2col view (1,1,3,3,4,3,3)
                                        ┌──────────────────────────────┐
  ┌──────────────┐                      │ patch(0,0)  4×3×3           │
  │  C0  C1      │                      │ patch(0,1)  4×3×3           │
  │  C2  C3      │   kernel=(3,3)       │ patch(0,2)  4×3×3           │
  │      5×5     │   stride=1           │ patch(1,0)  4×3×3           │
  └──────────────┘                      │ patch(1,1)  4×3×3           │
                                        │ ...                          │
            stride=1, no padding:       │ Total: 9 patches             │
            output = (1,4,3,3)          └──────────────────────────────┘
```

Visualizing one patch extraction:

```
Input (C=4, H=5, W=5)                  Patch at (oy=0, ox=0)
                                        ┌─────┬─────┬─────┐
  C0: ┌──┬──┬──┬──┬──┐                 │(0,0)│(0,1)│(0,2)│
      ├──┼──┼──┼──┼──┤                 ├─────┼─────┼─────┤
      │←── 3 ──→│  │  │                 │(1,0)│(1,1)│(1,2)│
      └──┴──┴──┴──┴──┘                 ├─────┼─────┼─────┤
                                        │(2,0)│(2,1)│(2,2)│
  C1: ┌──┬──┬──┬──┬──┐                 └─────┴─────┴─────┘
      │  │  │  │  │  │
      └──┴──┴──┴──┴──┘                 → flattened: C0_patch, C1_patch, ...
      ...                               → 4 channels × 9 = 36 elements
```

### Step 3: Reshape Weights per Group

```python
tw = w.reshape((C.groups, C.rcout, C.cin, C.H, C.W))
```

```
Original weights: (cout, cin, H_k, W_k) = (4, 4, 3, 3)
  groups=1:    (1, 4, 4, 3, 3)
  groups=2:    (2, 2, 2, 3, 3)
```

### Step 4: Batched GEMM via `einsum`

```python
out = np.einsum("nGhwCHW, GkCHW -> nGkhw", tx, tw)
```

| Symbol | Meaning |
|---|---|
| `n` | batch index |
| `G` | group index |
| `h`, `w` | output spatial position |
| `C` | input channel (within group) |
| `H`, `W` | kernel spatial position |
| `k` | output channel (within group) |

**What the einsum computes:**

For each batch `n`, group `G`, output position `(h,w)`, output channel `k`:

```
out[n,G,k,h,w] = sum_{C,H,W} tx[n,G,h,w,C,H,W] * tw[G,k,C,H,W]
                = sum_{C,H,W} x_patch[n,G,h,w,C,H,W] * w[G,k,C,H,W]
```

This is exactly a 2D convolution: at each `(h,w)`, take the patch, dot it with each filter `k`, and write the result.

### Step 5: Reshape Output

```python
out.reshape((C.bs, C.groups * C.rcout, C.oy, C.ox))
```

```
einsum output: (N, groups, oy, ox, rcout)   (after spatial dims contracted)
                    ↓
reshaped:      (N, groups*rcout, oy, ox)
              = (N, cout, oy, ox)            ✓
```

### Complete Forward Diagram

```
x: (N, C_in, H, W)
       │
       │ STRIDED (im2col)
       ▼
tx: (N, groups, oy, ox, cin, H_k, W_k)
       │
       │              w: (cout, cin, H_k, W_k)
       │                   │
       │                   │ reshape(groups, rcout, cin, H_k, W_k)
       │                   ▼
       │              tw: (groups, rcout, cin, H_k, W_k)
       │                   │
       └─── einsum("nGhwCHW, GkCHW -> nGkhw") ──┘
                        │
                        ▼
              (N, groups, oy, ox, rcout)
                        │
                        │ reshape(N, groups*rcout, oy, ox)
                        ▼
              out: (N, cout, oy, ox)
```

---

## The Backward Pass

Conv2D.backward computes **two gradients**:

```
dL/dx  — gradient w.r.t input (for upstream layers)
dL/dw  — gradient w.r.t weights (for optimizer update)
```

```
output_grad: (N, cout, oy, ox)
       │
       ├──→ dx branch ──→ dL/dx: (N, cin, H, W)
       │
       └──→ dw branch ──→ dL/dw: (cout, cin, H_k, W_k)
```

### dx Branch — Gradient w.r.t Input

Concept: **Convolution with transposed (rotated) filters**.

Forward: `y = x * w` (convolution)  
Backward: `dx = output_grad ★ w_rotated` (convolution with 180° rotated weights)

#### Step dx.1 — Upsample Gradient (if stride > 1)

When stride > 1 in the forward pass, the gradient must be "dilated" by inserting zeros between elements.

```python
if C.sx > 1 or C.sy > 1:
    # Insert zeros between elements
    xt = xt.movement_op(RESHAPE, (N, C_out, H_out, 1, W_out, 1))
    xt = xt.movement_op(PAD, ((0,0), (0,0), (0,0), (0, C.sy-1), (0,0), (0, C.sx-1)))
    xt = xt.movement_op(RESHAPE, (N, C_out, H_out*C.sy, W_out*C.sx))
```

**Visual (stride=2):**

```
Forward: stride=2
  Input:  [a1 a2 a3 a4 a5]    kernel=[k1 k2 k3]
  y[0] = a1*k1 + a2*k2 + a3*k3
  y[1] = a3*k1 + a4*k2 + a5*k3

Backward:
  output_grad: [g0 g1]
  upsample:    [g0 0 g1]    ← insert stride-1 zeros between elements
  Conv with rotated kernel on upsampled → dx
```

#### Step dx.2 — Rotate Weights 180° and Swap Channels

```python
wt = w.movement_op(RESHAPE, (C.groups, C.rcout, C.cin, C.H, C.W))
      .movement_op(PERMUTE, (0, 2, 1, 3, 4))   # swap C_in ↔ C_out per group
      .movement_op(FLIP, (3, 4))                # flip H, W (180° rotation)
wt = wt.movement_op(RESHAPE, (C.groups*C.cin, C.rcout, C.H, C.W))
```

**Visual:**

```
Original weight filter (C_out=2, C_in=3, H_k=3, W_k=3):

    C_out=0          C_out=1
  ┌─────────────┐  ┌─────────────┐
  │ C0 C1 C2    │  │ C0 C1 C2    │   Separate C_in for each C_out
  │  3×3        │  │  3×3        │
  └─────────────┘  └─────────────┘

Step 1: Reshape into groups
  (groups=1, rcout=2, cin=3, 3, 3)

Step 2: Permute (0, 2, 1, 3, 4) → swap filter channel and input channel
  (groups=1, cin=3, rcout=2, 3, 3)

Effect: rotated weights act as the transposed convolution filter.
In a conv transpose: C_out becomes C_in, and vice versa.

Step 3: Flip (3, 4) — 180° rotation

  Before flip:                After flip (H and W):
  ┌──┬──┬──┐                  ┌──┬──┬──┐
  │ 1│ 2│ 3│                  │ 9│ 8│ 7│
  ├──┼──┼──┤                  ├──┼──┼──┤
  │ 4│ 5│ 6│                  │ 6│ 5│ 4│
  ├──┼──┼──┤                  ├──┼──┼──┤
  │ 7│ 8│ 9│                  │ 3│ 2│ 1│
  └──┴──┴──┘                  └──┴──┴──┘
```

#### Step dx.3 — Compute Padding for Backward Conv

```python
py, px = (C.H-1)*C.dy - C.py, (C.W-1)*C.dx - C.px
Cdx = get_conv_args(xt.shape, wt.shape, out_shape=x.shape,
                    dilation=(C.dy, C.dx), padding=(py, px), groups=C.groups)
```

The padding is adjusted so that the output of this backward conv matches the **original input shape**.

#### Step dx.4 — Run the Backward Conv

```python
dx = xt.processing_op(ProcessingOps.CONV, wt, Cdx)
```

### dx Branch — Full Flow Diagram

```
output_grad: (N, cout, oy, ox)
       │
       │ if stride > 1: upsample (reshape → pad → reshape)
       ▼
xt: (N, cout, oy_up, ox_up)                  w: (cout, cin, H_k, W_k)
       │                                           │
       │                                           │ reshape(g, rcout, cin, H, W)
       │                                           ▼
       │                                      (g, rcout, cin, H, W)
       │                                           │
       │                                           │ permute(0,2,1,3,4)
       │                                           ▼
       │                                      (g, cin, rcout, H, W)
       │                                           │
       │                                           │ flip(3,4)
       │                                           ▼
       │                                      (g, cin, rcout, H, W) ← rotated
       │                                           │
       │                                           │ reshape(g*cin, rcout, H, W)
       │                                           ▼
       │                                      wt: (g*cin, rcout, H, W)
       │                                           │
       └───────── conv(xt, wt, adjusted_padding) ──┘
                        │
                        ▼
                 dx: (N, cin, H, W)
```

---

### dw Branch — Gradient w.r.t Weights

Concept: **Correlation between input and output gradient**.

Forward: `y = x * w` (convolution)  
Backward: `dw = x ⊗ output_grad` (correlation — like conv with swapped roles)

#### Step dw.1 — Transform Input into (cin, groups*bs, iy, ix)

Each (batch, group) pair becomes an independent "image" channel.

```python
xdw = x.movement_op(RESHAPE, (C.bs, C.groups, C.cin, C.iy, C.ix))
      .movement_op(PERMUTE, (2, 1, 0, 3, 4))  # cin, groups, bs, iy, ix
xdw = xdw.movement_op(RESHAPE, (C.cin, C.groups*C.bs, C.iy, C.ix))
```

**Visual (bs=2, groups=2, cin=2, iy=4, ix=4):**

```
Original input: (2, 4, 4, 4)
  groups=2, cin=2 → total C_in=4

Step 1: Reshape (2, 2, 2, 4, 4)
  ┌─────────────────────────────────┐
  │ batch=0                         │
  │   group=0: [cin0, cin1] 4×4     │
  │   group=1: [cin0, cin1] 4×4     │
  ├─────────────────────────────────┤
  │ batch=1                         │
  │   group=0: [cin0, cin1] 4×4     │
  │   group=1: [cin0, cin1] 4×4     │
  └─────────────────────────────────┘

Step 2: Permute (2,1,0,3,4) → (cin, groups, bs, 4, 4)
  ┌─────────────────────────────────┐
  │ cin=0                           │
  │   group=0: [batch0, batch1] 4×4 │
  │   group=1: [batch0, batch1] 4×4 │
  ├─────────────────────────────────┤
  │ cin=1                           │
  │   group=0: [batch0, batch1] 4×4 │
  │   group=1: [batch0, batch1] 4×4 │
  └─────────────────────────────────┘

Step 3: Reshape (2, 4, 4, 4)
  cin=0: [g0b0, g0b1, g1b0, g1b1]  →  4 "channels"
  cin=1: [g0b0, g0b1, g1b0, g1b1]  →  4 "channels"
  → (2, 4, 4, 4)
```

#### Step dw.2 — Transform output_grad into (cout, bs, oy, ox)

```python
grad_output_dw = output_grad.movement_op(PERMUTE, (1, 0, 2, 3))
# (bs, cout, oy, ox) → (cout, bs, oy, ox)
```

#### Step dw.3 — Compute Conv Arguments

```python
Cdw = get_conv_args(xdw.shape, grad_output_dw.shape,
       out_shape=(w.shape[1], w.shape[0], w.shape[2], w.shape[3]),
       padding=(C.py, C.px), stride=(C.dy, C.dx),
       dilation=(C.sy, C.sx), groups=C.groups)
```

The `out_shape` is set to `(cin, cout, H_k, W_k)` — the shape of the weight tensor we're computing. Stride and dilation are **swapped** compared to the forward pass.

#### Step dw.4 — Compute dw via Conv

```python
dw = xdw.processing_op(ProcessingOps.CONV, grad_output_dw, Cdw)
      .movement_op(PERMUTE, (1, 0, 2, 3))  # (cin, cout, H, W) → (cout, cin, H, W)
```

Here, `xdw` acts as the "image" and `grad_output_dw` acts as the "kernel". The conv performs:

```
dw[cout, cin, h, w] = sum_{bs} xdw[cin, group*bs + ? , ...] ⊗ grad_output_dw[cout, bs, ...]
```

The final `PERMUTE(1,0,2,3)` restores the standard weight layout `(cout, cin, H_k, W_k)`.

### dw Branch — Full Flow Diagram

```
x: (N, cin_total, H, W)
       │
       │ reshape(N, groups, cin, H, W)
       │ permute(cin, groups, N, H, W)
       │ reshape(cin, groups*N, H, W)
       ▼
xdw: (cin, groups*bs, H, W)         output_grad: (N, cout, oy, ox)
       │                                      │
       │ "image"                              │ permute(cout, N, oy, ox)
       │                                      ▼
       │                              grad_output_dw: (cout, bs, oy, ox)
       │                                      │
       │                                      │ "kernel"
       └────────── conv(xdw, grad_output_dw) ──┘
                        │
                        │ (with stride=c.sy, dilation=c.dy for proper alignment)
                        ▼
               (cin, cout, H_k, W_k)
                        │
                        │ permute(cout, cin, H_k, W_k)
                        ▼
               dw: (cout, cin, H_k, W_k)
```

---

## Complete Forward + Backward Flow

```
Forward:
  x ──→ STRIDED(im2col) ──┐
                           ├── einsum ──→ reshape ──→ y
  w ──→ reshape(groups) ──┘

Backward dx:
  output_grad ──→ [upsample if stride>1] ──┐
                                           ├── conv ──→ dx
  w ──→ reshape ──→ permute ──→ flip ──────┘

Backward dw:
  x ──→ reshape ──→ permute ──┐
                               ├── conv ──→ permute ──→ dw
  output_grad ──→ permute ────┘
```

---

## Parameter Reference

`mlops.py:198-200`:
```python
def forward(self, x, w, stride=1, groups=1, dilation=1, padding=0):
    self.conv_args = get_conv_args(
        x.shape, w.shape,
        stride=stride, groups=groups,
        dilation=dilation, padding=padding
    )
    return x.processing_op(ProcessingOps.CONV, w, self.conv_args)
```

| Parameter | Meaning | Default |
|---|---|---|
| `stride` | Step size of the sliding window | 1 |
| `groups` | Number of channel groups | 1 |
| `dilation` | Spacing between kernel elements | 1 |
| `padding` | Zero padding on input edges | 0 |
| `x.shape` | `(N, C_in, H_in, W_in)` | — |
| `w.shape` | `(C_out, C_in, H_k, W_k)` | — |

### Grouped Convolution

When `groups > 1`:
- `C_in` must equal `groups * cin_per_group`
- `C_out` must equal `groups * rcout_per_group`
- Each group processes `cin_per_group` input channels and produces `rcout_per_group` output channels
- Groups are computed independently in the einsum via the `G` index

### Tensor Shape Flow Summary

```
Forward:
  Input:    (N, groups*cin,   H_in,   W_in)
  Weight:   (groups*rcout, groups*cin, H_k, W_k)
  im2col:   (N, groups, oy, ox, cin, H_k, W_k)
  w_reshaped: (groups, rcout, cin, H_k, W_k)
  einsum:   (N, groups, oy, ox, rcout)
  Output:   (N, groups*rcout, oy, ox)

Backward dx:
  output_grad:  (N, groups*rcout, oy, ox)
  w_transformed: (groups*cin, rcout, H_k, W_k)  [rotated 180°, channels swapped]
  dx:           (N, groups*cin, H_in, W_in)

Backward dw:
  x_transformed: (cin, groups*N, H_in, W_in)
  grad_transformed: (groups*rcout, N, oy, ox)
  dw:            (groups*rcout, cin, H_k, W_k)
```

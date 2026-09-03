# Computation Graph: Lazy Tensors, Graph Creation, and Backward Flow

## Source Files

| File | Role |
|---|---|
| `tensor.py:10-33` | `Tensor` class — wraps `LazyBuffer`, stores `_ctx` (graph edge) |
| `tensor.py:172-205` | `Tensor.backward` — topological sort + chain rule |
| `tensor.py:378-405` | `Function` class — operation context, `apply()` |
| `lazy.py:22-184` | `LazyBuffer` — lazy computation DAG node |
| `ops.py:17-21` | `LazyOp` — the actual AST node (NamedTuple) |
| `ops.py:23-52` | `GenericExecAST` — tree-walking executor |

---

## The Three-Layer Architecture

```
Tensor (user-facing)
  │
  ├── lazydata: LazyBuffer     ← the computation DAG
  ├── _ctx: Function           ← the backward edge (how this tensor was made)
  ├── grad: Optional[Tensor]   ← accumulated gradient
  │
  └── relies on Function to connect forward & backward

Function (operation bridge)
  │
  ├── forward(lazydata...) → lazydata     ← builds more LazyBuffer nodes
  ├── backward(output_grad) → gradients   ← chain rule
  ├── parents: tuple[Tensor]              ← keeps backward graph alive
  └── saved_tensors: list[LazyBuffer]     ← cached intermediates for backward

LazyBuffer (DAG node — pure computation)
  │
  ├── op: LazyOp(op, src, arg)     ← the AST node
  ├── shape: tuple                 ← inferred shape
  ├── device: str
  └── realized: DeviceBuffer       ← None until compute()
```

---

## 1. Graph Creation: How Forward Ops Build the DAG

### 1.1 The Entry Point: `Function.apply`

Every operation enters through `Function.apply` (`tensor.py:395-405`):

```python
@classmethod
def apply(cls, *x: Tensor, **kwargs) -> Tensor:
    # 1. Create context (stores parents)
    ctx = cls(x[0].device, *x)

    # 2. Forward pass — operates on LazyBuffers, returns LazyBuffer
    ret_data = ctx.forward(*[t.lazydata for t in x], **kwargs)

    # 3. Wrap result in a Tensor
    ret = Tensor(data=ret_data, device=ctx.device, requires_grad=ctx.requires_grad)

    # 4. Attach context for backprop (only if gradient needed)
    if ctx.requires_grad:
        ret._ctx = ctx

    return ret
```

**What happens at each step:**

```
User code:        c = a.matmul(b)

Step 1: ctx = MatMul(a.device, a, b)
           ctx.parents = (a, b)
           ctx.need_input_grad = [True, True]  (if both require grad)
           ctx.requires_grad = True

Step 2: ret_data = ctx.forward(a.lazydata, b.lazydata)
           → internally creates new LazyBuffer nodes:
             LazyOp(RESHAPE, ...)
             LazyOp(PERMUTE, ...)
             LazyOp(EXPAND, ...)
             LazyOp(MUL, ...)
             LazyOp(SUM, ...)

Step 3: ret = Tensor(ret_data, requires_grad=True)

Step 4: ret._ctx = ctx
```

### 1.2 Visual Graph Structure

```
After c = a.matmul(b):

  Tensor a               Tensor b               Tensor c
  ├── lazydata ─────────→ LB_a                  ├── lazydata ──→ LB_c
  ├── _ctx: None         ├── _ctx: None          ├── _ctx: MatMul
  └── grad: None         └── grad: None          │     ├── parents: (a, b)
                                                 │     ├── saved_tensors: [...]
                                                 │     └── (forward already ran)
                                                 └── grad: None ← populated later

  LazyBuffer graph (a.lazydata and b.lazydata feed into ops):

    LB_a ──→ RESHAPE ──→ EXPAND ──┐
                                   ├── MUL ──→ SUM ──→ LB_c
    LB_b ──→ RESHAPE ──→ PERMUTE ──┘
                         (transpose)
```

---

## 2. LazyBuffer: The DAG Node

### 2.1 Structure

```python
class LazyBuffer:
    shape: tuple        # output shape of this node
    device: str
    op_type: OpType     # LoadOps | UnaryOps | BinaryOps | ReduceOps | MovementOps
    op: LazyOp          # AST node: (op_enum, src_tuple, arg)
    realized: DeviceBuffer  # computed data (None until forced)
    children: ...       # (reserved for future graph traversal)

class LazyOp(NamedTuple):
    op: Op              # enum value: BinaryOps.MUL, MovementOps.EXPAND, etc.
    src: Tuple          # tuple of parent LazyBuffers or LazyOps
    arg: Any            # extra params: shape, axis, order, etc.
```

### 2.2 Leaf Nodes (LoadOps)

```python
@staticmethod
def fromCPU(x, device):
    return LazyBuffer(
        shape=x.shape,
        device=device,
        op_type=LoadOps,
        op=LazyOp(LoadOps.FROMCPU, src=(), arg=x)  # arg = numpy array
    )
```

### 2.3 Internal Nodes

Each operation takes parent `LazyBuffer(s)`, wraps them in a `LazyOp`, and produces a new `LazyBuffer`:

```python
def binary_op(self, op, other):
    return LazyBuffer(
        shape=self.shape,                # shape must match for binary ops
        device=self.device,
        op_type=BinaryOps,
        op=LazyOp(op, (self, other))     # src = (left, right)
    )

def movement_op(self, op, arg):
    # ... shape computation based on op type ...
    return LazyBuffer(
        shape=computed_shape,
        device=self.device,
        op_type=MovementOps,
        op=LazyOp(op, (self,), arg=arg)  # src = (input,)
    )

def reduce_op(self, op, axis, keepdim):
    return LazyBuffer(
        shape=reduce_shape(self.shape, axis, keepdim),
        device=self.device,
        op_type=ReduceOps,
        op=LazyOp(op, (self,), arg=(axis, keepdim))
    )
```

### 2.4 Op merging (fusion)

When consecutive ops of the same type can be combined, LazyBuffer merges them to keep the graph shallower (`lazy.py:134-141`):

```python
# If previous op was also RESHAPE/EXPAND/SHRINK, skip intermediate node
if self.realized is None and self.op.op == op:
    if op in [RESHAPE, EXPAND, SHRINK]:
        return self.op.src[0].movement_op(op, arg)
    elif op is PERMUTE:
        return self.op.src[0].movement_op(op, compose(self.op.arg, arg))
    elif op is PAD:
        return self.op.src[0].movement_op(op, merge_padding(self.op.arg, arg))
```

### 2.5 Caching (DAG deduplication)

`lazy.py:25-37` — identical ops return the **same** LazyBuffer object:

```python
def __new__(cls, shape, device, op_type, op):
    if op_type == LoadOps or op.op in LoadOps:
        return super().__new__(cls)            # no caching for loads

    wop = (device, op_type, get_weakop(op))    # weakref-based key

    if wop not in LazyBuffer.lazy_cache:
        LazyBuffer.lazy_cache[wop] = ret = super().__new__(cls)

    return LazyBuffer.lazy_cache[wop]           # cache hit → same object
```

This means if two tensors compute `a * 2` and `b * 2` with identical shapes, they share the same LazyBuffer — the computation runs only once.

---

## 3. The Two Graphs: Tensor Graph vs LazyBuffer Graph

It's critical to understand there are **two separate graphs**:

```
Tensor Graph (for autograd)           LazyBuffer Graph (for computation)
═══════════════════════════           ═══════════════════════════════════

  Tensor a ────┐                       LB_a (LOAD)
                │                         │
                ├── Tensor c ───          │ RESHAPE
                │       │                 │
  Tensor b ────┘       │                 LB_x ──┐
                        │                        │ EXPAND
                  _ctx: MatMul(p)                 │
                        │                       LB_y ──┐
                        │   p.parents = (a, b)          │ MUL
                        │                        LB_z ──┐
                        │                               │ SUM
                        │                              LB_c
                        ▼
                  grad via backward()              realize() → CPU/GPU
```

| Graph | Node type | Edges | Purpose |
|---|---|---|---|
| Tensor graph | `Tensor` | `_ctx` → `Function` → `parents` | Backpropagation (chain rule) |
| Computation graph | `LazyBuffer` | `LazyOp.src` tuples | Lazy execution + op fusion |

The **Tensor graph** is what `backward()` traverses.  
The **LazyBuffer graph** is what `realize()` executes.

---

## 4. Lazy Execution: When Does Computation Happen?

### 4.1 Lazy Mode (default: `LAZY=1`)

The graph is built incrementally but **nothing is computed** until explicitly requested:

```python
c = a.matmul(b)      # builds LazyBuffer DAG only
c.realize()          # forces computation: walks the LazyOp tree
```

### 4.2 Realization

`lazy.py:89-105`:

```python
def realize(self):
    if self.realized is not None:
        return self.realized                    # skip if already computed

    # dispatch based on op type
    realized = _realize[self.op_type]()         # exec_ast → walks tree
    self.realized = realized

    # free graph memory (delete LazyOp tree)
    if self.op_type != LoadOps:
        del self.op
        del self.children

    return self.realized
```

Each op type has its own realization method, but they all go through `GenericExecAST.exec_ast` (for CPU) or `GPUBuffer.schedule` (for GPU).

### 4.3 AST Execution (`ops.py:24-52`)

```python
@classmethod
def exec_ast(cls, ast: LazyOp):
    # If it's a LazyBuffer with realized data
    if hasattr(ast, "realize"):
        return ast.realize()

    # Otherwise: recurse into sources, then apply the op
    rel_srcs = [cls.exec_ast(x) for x in ast.src]

    if ast.op in UnaryOps:   return cls.unary_op(rel_srcs[0], ast.op)
    if ast.op in BinaryOps:  return cls.binary_op(rel_srcs[0], ast.op, rel_srcs[1])
    if ast.op in ReduceOps:  return cls.reduce_op(rel_srcs[0], ast.op, *ast.arg)
    if ast.op in MovementOps: return cls.movement_op(rel_srcs[0], ast.op, ast.arg)
    if ast.op in ProcessingOps: return cls.processing_op(rel_srcs[0], ast.op, rel_srcs[1], ast.arg)
```

**Execution is a recursive post-order tree walk.** Children are realized first, then the parent op is applied.

### 4.4 Eager Mode (`LAZY=0`)

```python
def __init__(self, ...):
    # ...
    if not LAZY:
        self.realize()
```

Every op immediately realizes — no graph building, no fusion.

---

## 5. The Backward Pass: `tensor.py:172-205`

### 5.1 Topological Sort: `deepwalk()`

```python
def deepwalk(self):
    def _deepwalk(node, visited, nodes):
        visited.add(node)
        if node._ctx:
            for child in node._ctx.parents:
                if child not in visited:
                    _deepwalk(child, visited, nodes)
            nodes.append(node)
        return nodes
    return _deepwalk(self, set(), [])
```

This produces a list of tensors in **reverse topological order** using DFS. Leaf tensors (no `_ctx`) are omitted because they have no backward to run.

### 5.2 backward() — Full Flow

```python
def backward(self):
    # 1. Seed gradient: dL/dy = 1
    self.grad = Tensor([1.0], requires_grad=False, device=self.device)

    # 2. Walk in reverse topological order
    for node in reversed(self.deepwalk()):
        # Skip if no parent needs gradient
        if not any(x.requires_grad for x in node._ctx.parents):
            continue

        # 3. Call the operation's backward
        grads = node._ctx.backward(node.grad.lazydata)

        # 4. Wrap gradients as Tensors
        grads = [Tensor(g, ...) if g is not None else None
                 for g in ([grads] if len(parents) == 1 else grads)]

        # 5. Accumulate into parents
        for t, g in zip(node._ctx.parents, grads):
            if g is not None and t.requires_grad:
                assert g.shape == t.shape
                if t.grad is None:
                    t.grad = g
                else:
                    t.grad = t.grad + g    # gradient accumulation
```

### 5.3 Visual Backward Flow

```
Example: c = a.matmul(b), then c.backward()

Graph built during forward (Tensor graph):
                                        backward() order
                                        ═══════════════
  a ──┐                                  ④ (grad flows into a)
       │
       ├── MatMul ──→ c                    ③
       │               │
  b ──┘               │ (seed: 1)          ④ (grad flows into b)
                       │
                       ▼
                    c.grad = [1.0]
                       │
           backward() starts at c:
                       │
           ① c._ctx.backward(c.grad)
              → Sum.backward: expand grad to product shape
              → Mul.backward: distribute to expanded_a, expanded_b
              → Expand.backward: sum over broadcast axes
              → Reshape/Permute.backward: undo transforms
                       │
           ② grads = [grad_a, grad_b]  (as Tensor, not LazyBuffer)
                       │
           ③ accumulate grad_a into a.grad
           ④ accumulate grad_b into b.grad
```

### 5.4 Op Merging in the Tensor Graph

Note that a single `matmul` `Function` does NOT correspond to one LazyBuffer op. The `Function.forward` runs entirely during the forward pass, creating **multiple LazyBuffer nodes** internally. The backward also runs entirely at backward time, using `saved_tensors` to compute gradients.

```
matmul.forward:
  ┌────────────────────────────────────────────┐
  │  x.reshape(...)     → LB1                  │
  │  y.reshape(...)     → LB2                  │  ← all happen now
  │  y.transpose(...)   → LB3                  │
  │  (x * y)            → LB4                  │
  │  .sum(-1)           → LB5 (= output)       │
  └────────────────────────────────────────────┘

matmul.backward:
  ┌────────────────────────────────────────────┐
  │  Sum.backward  (uses saved ret)            │
  │  Mul.backward   (uses saved x, y)          │  ← all happen later
  │  Expand.backward (uses saved input_shape)  │
  │  Reshape.backward (uses saved input_shape) │
  └────────────────────────────────────────────┘
```

---

## 6. Full Lifecycle of a Tensor Operation

### Example: `c = (a * b).sum()`

```
Step 1: a * b
─────────────
  a.lazydata = LB_a (LOAD: FROMCPU, arg=np.array([...]))
  b.lazydata = LB_b (LOAD: FROMCPU, arg=np.array([...]))

  Tensor.broadcasted(Tensor._mul, a, b):
    a_expanded = Expand.apply(a, ret_shape)
       → ctx1 = Expand(a.device, a)
       → ctx1.forward(LB_a, shape=ret_shape)
       → LazyBuffer(shape, MOVEMENT, LazyOp(EXPAND, (LB_a,), arg=shape))
       → t1 = Tensor(LB_expanded_a, requires_grad=True)
       → t1._ctx = ctx1

    b_expanded = Expand.apply(b, ret_shape)
       → t2 = Tensor(LB_expanded_b, requires_grad=True)
       → t2._ctx = ctx2

    result = Mul.apply(t1, t2)
       → ctx3 = Mul(a.device, t1, t2)
       → ctx3.forward(LB_expanded_a, LB_expanded_b)
       → LazyBuffer(shape, BINARY, LazyOp(MUL, (LB_expanded_a, LB_expanded_b)))
       → t3 = Tensor(LB_product, requires_grad=True)
       → t3._ctx = ctx3

Step 2: .sum()
───────────────
  Sum.apply(t3, axis=None, keepdim=False)
    → ctx4 = Sum(t3.device, t3)
    → ctx4.forward(LB_product, axis=None, keepdim=False)
    → LazyBuffer((1,), REDUCE, LazyOp(SUM, (LB_product,), arg=((0,1), False)))
    → c = Tensor(LB_scalar, requires_grad=True)
    → c._ctx = ctx4

Step 3: Graph state after forward:
────────────────────────────────────
  Tensor graph:
    a ──→ Expand ──→ t1 ──┐
                           ├── Mul ──→ t3 ──→ Sum ──→ c
    b ──→ Expand ──→ t2 ──┘

  LazyBuffer graph:
    LB_a ──→ EXPAND ──→ LB_exp_a ──┐
                                    ├── MUL ──→ LB_prod ──→ SUM ──→ LB_c
    LB_b ──→ EXPAND ──→ LB_exp_b ──┘

Step 4: c.backward()
─────────────────────
  deepwalk(c) = [Sum, Mul, Expand_a, Expand_b]
  reversed = [Expand_b, Expand_a, Mul, Sum]  ← wait, let me re-check

  Actually, deepwalk:
    start at c (Sum node)
      → visit t3 (Mul node, not visited)
        → visit t1 (Expand, not visited)
          → a has no _ctx, skip
        → visit t2 (Expand, not visited)
          → b has no _ctx, skip
        → nodes: [t1, t2]
      → visit t3._ctx? No, t3 is visited.
      Wait, let me re-read:

  def _deepwalk(node, visited, nodes):
    visited.add(node)
    if node._ctx:
      for child in node._ctx.parents:
        if child not in visited:
          _deepwalk(child, visited, nodes)
      nodes.append(node)
    return nodes

  Start: _deepwalk(c, {}, [])
    visited={c}
    c._ctx exists (Sum)
      child=t3, not visited → _deepwalk(t3, {c}, [])
        visited={c, t3}
        t3._ctx exists (Mul)
          child=t1, not visited → _deepwalk(t1, {c,t3}, [])
            visited={c,t3,t1}
            t1._ctx exists (Expand)
              child=a, not visited → _deepwalk(a, {c,t3,t1}, [])
                visited={c,t3,t1,a}
                a._ctx = None, return []
              nodes=[a,... no wait a is not appended]
              Actually, append happens only if _ctx exists.
              a._ctx = None → nodes is still []
            nodes.append(t1) → nodes=[t1]  
            return [t1]
          child=t2, not visited → _deepwalk(t2, {c,t3,t1}, [t1])
            ... similar, t2._ctx → no children to append (b._ctx=None)
            nodes.append(t2) → nodes=[t1, t2]
        nodes.append(t3) → nodes=[t1, t2, t3]
    nodes.append(c) → nodes=[t1, t2, t3, c]
    return [t1, t2, t3, c]

  reversed = [c, t3, t2, t1]

  Backward order:
   ① Sum.backward(c.grad)
      → expands grad to product shape
      → grad for t3 = expanded_grad

   ② Mul.backward(t3.grad)
      → saved x=LB_exp_a, y=LB_exp_b (from forward)
      → grad_t1 = t3.grad * LB_exp_b
      → grad_t2 = t3.grad * LB_exp_a

   ③ Expand.backward(grad_t1)  (for t1)
      → sum over axis where input had dim=1
      → grad_a = reduced_grad

   ④ Expand.backward(grad_t2)  (for t2)
      → sum over axis where input had dim=1
      → grad_b = reduced_grad

  Accumulation:
    a.grad = grad_a
    b.grad = grad_b
```

---

## 7. Graph Type Summary

```
                    Tensor Graph                    LazyBuffer Graph
                    ════════════                    ═══════════════
Nodes               Tensor                          LazyBuffer

Edges               _ctx → Function → parents       op.src tuple (LazyOp)

Built by            Function.apply                  each *_op() method

Traversed by        backward() (autograd)           realize() / exec_ast

Purpose             Gradient propagation            Computation execution

Lifetime            Kept until backward()           Deleted after realize()
                    (or .detach() to detach)

Memory              Tensor._ctx keeps parents        LazyOp keeps srcs
                    alive (prevents GC)

Optimization        —                               Op merging (same-type
                                                    consecutive ops)
                                                    Caching (WeakValueDict)
```

## 8. Key Design Decisions

### Why two graphs?

- **Tensor graph** follows the autograd pattern (PyTorch-style). Each `Function` knows its parents and how to compute gradients.
- **LazyBuffer graph** enables op fusion, lazy execution, and backend-agnostic computation. The same LazyBuffer graph can be executed on CPU (via `GenericExecAST`) or GPU (via `GPUBuffer.schedule`).

### Why lazy execution?

1. **Op fusion**: Consecutive `RESHAPE`/`EXPAND` ops are merged into one.
2. **Caching**: Identical computations share the same LazyBuffer object.
3. **Kernel scheduling**: GPU backends can batch multiple ops into a single kernel launch.

### Why does `Function` keep `parents` (Tensor references)?

```python
class Function:
    def __init__(self, device, *tensors):
        self.parents = tensors  # keeps tensors alive
```

Without this, the Tensor graph would be garbage collected. `_ctx` holds a `Function`, which holds `parents`, which are the input tensors — so the full graph stays alive until `backward()` consumes it (or `del c._ctx`).

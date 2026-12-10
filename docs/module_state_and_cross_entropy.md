# Module State Dict / Save-Load and CrossEntropy `ignore_index`

## Source Files

| File | Role |
|---|---|
| `minigrad/nn.py` | Whole-module `state_dict`/`load_state_dict`, buffer tracking, `CrossEntropyLoss` fix |
| `minigrad/__init__.py` | `save()` / `load()` helpers (torch-like API shape) |
| `minigrad/lazy.py` | Pickle support for `LazyBuffer` so saved tensors can be restored |
| `tests/module_test.py` | State dict + save/load coverage |
| `tests/nn_test.py` | `ignore_index` coverage for cross entropy |

---

## Module state dict (whole state)

`Module.state_dict()` now returns a full module state tree instead of only a flat parameter map:

- `__class__`: module class name
- `params`: this module's parameters (detached tensors)
- `buffers`: registered buffers (detached tensors / values)
- `modules`: child module states (recursive)
- `attrs`: other non-internal module attributes (e.g. config/runtime attrs)

This captures module attributes alongside parameters, similar in intent to torch module state handling.

`Module.load_state_dict(state, strict=True)` loads into an **existing** module object:

- restores parameters via `Parameter.update(...)`
- restores buffers and rebinds them as attributes
- recursively loads child modules
- restores saved non-internal attrs
- returns `self`

For compatibility, `load_state_dict` also accepts the old flat format `{name: Tensor}` containing parameter names (e.g. `"linear1.weight"`).

### Buffers

`register_buffer(name, attr)` now records buffers in `_buffers` (and sets the attribute). `named_buffers()` / `buffers()` expose them recursively.

## Save / load (torch-like usage)

`minigrad.save(obj, path)` pickles `obj.state_dict()` when available (module), otherwise pickles the object directly.

`minigrad.load(path, obj=None)` unpickles state from disk:

- `minigrad.load(path)` returns the saved state/object
- `minigrad.load(path, module)` loads state into the existing module object and returns that module

Example:

```python
import minigrad

minigrad.save(model, "ckpt.pkl")

fresh = MyModel(...)
minigrad.load("ckpt.pkl", fresh)  # loads into existing object
```

### Pickle support

`LazyBuffer` implements `__getstate__`/`__setstate__` (stores CPU data + shape/device) and a pickle-safe `__new__` so tensor-backed module state can be pickled and restored.

## CrossEntropyLoss `ignore_index`

`CrossEntropyLoss(ignore_index=-100)` was fixed/implemented to handle ignored targets:

- supports one-hot targets `(N, C)` (existing path), with mask-based ignore handling
- supports class-index targets `(N,)` / integer target tensors by building per-sample NLL and masking ignored entries
- ignored class indices are remapped to a safe index for gather/one-hot lookup, then excluded via keep-mask
- loss is normalized by the number of non-ignored samples (`sum / keep.sum()`)

This fixes the previous broken behavior where `targets[:, self.ignore_index]` was applied unconditionally (failing for `-100`) and the mean was divided incorrectly.

## Tests added/updated

- `tests/module_test.py`
  - validates whole-state `state_dict` structure
  - validates flat-dict backward-compatible loading
  - validates nested module load into an existing module object
  - validates `minigrad.save` / `minigrad.load(path, obj)` restores params and non-parameter attrs
- `tests/nn_test.py`
  - adds `cross_entropy_ignore_index_test()` (class-index targets with `ignore_index=-100`, forward + backward vs torch)
  - includes ignore-index case in `TestNN.test_cross_entropy`

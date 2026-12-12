from __future__ import annotations

import numpy as np

from minigrad.tensor import Tensor, Function, _run_backward


class Checkpoint(Function):
    """Gradient checkpointing: run `module` forward without saving the inner graph,
    and recompute it during backward. Saves memory at the cost of one extra
    forward pass per checkpointed block.

    Only a single Tensor output is supported.
    """

    @classmethod
    def apply(cls, module, *inputs: Tensor) -> Tensor:
        """Run `module(*inputs)` with gradient checkpointing. The inner graph is discarded.
        """
        ctx = cls(inputs[0].device, *inputs)
        ctx.module = module
        ctx.rng_state = np.random.get_state()
        ctx.training = getattr(Tensor, "training", True)
        params = module.parameters() if hasattr(module, "parameters") else []
        # inputs are parents; module params are NOT parents but may require grad.
        ctx.needs_grad = (
            Tensor.grad_enabled
            and (
                any(t.requires_grad for t in inputs)
                or any(p.requires_grad for p in params)
            )
        )
        ctx.requires_grad = ctx.needs_grad
        # save detached input refs (keep their lazydata; no graph)
        ctx.save_for_backward(*[t.lazydata for t in inputs])
        ctx.input_meta = [(t.requires_grad, t.shape) for t in inputs]

        with Tensor.no_grad():
            out = module(*inputs)
        if not isinstance(out, Tensor):
            raise TypeError("checkpoint: module must return a Tensor")

        ret = Tensor(out.lazydata, device=ctx.device, requires_grad=ctx.requires_grad)
        if ctx.requires_grad:
            ret._ctx = ctx
        return ret

    def backward(self, output_grad):
        """Calculate gradients for the checkpointed module. Recomputes the forward pass
        with the original inputs, then runs backward to get the gradients for those inputs.
        """
        cur_rng = np.random.get_state()
        cur_training = getattr(Tensor, "training", True)
        try:
            np.random.set_state(self.rng_state)
            Tensor.training = self.training

            # rebuild inputs as fresh leaves (so grads land here, not in the
            # original graph; originals get their grads returned below)
            local_inputs = []
            for ld, (req, _) in zip(self.saved_tensors, self.input_meta):
                t = Tensor(ld, device=self.device, requires_grad=req)
                local_inputs.append(t)

            out = self.module(*local_inputs)
            if not isinstance(out, Tensor):
                raise TypeError("checkpoint: module must return a Tensor")
            out_grad_t = Tensor(output_grad, device=self.device, requires_grad=False)
            _run_backward([out], [out_grad_t])

        finally:
            np.random.set_state(cur_rng)
            Tensor.training = cur_training

        # grads for the checkpoint's declared parents (the original inputs).
        # Module parameter grads were accumulated directly into the shared
        # Parameter objects during the local backward.
        grads = tuple(
            (li.grad.lazydata if (li.grad is not None and req) else None)
            for li, (req, _) in zip(local_inputs, self.input_meta)
        )
        # the engine expects a bare grad for single-parent ops, a tuple otherwise
        return grads[0] if len(self.parents) == 1 else grads


def checkpoint(module, *inputs: Tensor) -> Tensor:
    """Run `module(*inputs)` with gradient checkpointing.

    During forward the inner graph is discarded; during backward the block is
    recomputed so only one block's activations are live at a time.
    """
    if not Tensor.grad_enabled:
        return module(*inputs)
    params = module.parameters() if hasattr(module, "parameters") else []
    needs = any(t.requires_grad for t in inputs) or any(
        p.requires_grad for p in params
    )
    if not needs:
        return module(*inputs)
    return Checkpoint.apply(module, *inputs)

"""CPU vs GPU micro-benchmark for the minigrad backends.

Run directly:  .venv/bin/python scripts/bench_gpu.py

Design notes:
  * Every iteration creates FRESH tensors + gc.collect() so the LazyBuffer
    weak-value cache cannot mask a re-computation. This mirrors real use
    (upload inputs, run ops, read outputs).
  * Also reports growth of the OpenCL kernel cache: ~0 growth across repeats
    means stable-cache-key works (no per-call cl.Program JIT).

Expected before the stable-kernel-cache fix: add 1M ~40ms (constant re-JIT),
full-sum 1M ~60ms (serial reduce), matmul ~50ms. After: elementwise ~1-2ms,
sum/dot drop to the serial-reduce bound, matmul ~ a few ms.
"""

import gc
import time
import numpy as np
from minigrad.tensor import Tensor
from minigrad.llops.ops_gpu import CL


def fresh(n):
    return Tensor(np.ascontiguousarray(n))


def bench(label, fn_cpu, fn_gpu, n=8, warmup=3):
    for _ in range(warmup):
        fn_cpu(); fn_gpu()
    gc.collect()
    t0 = time.perf_counter()
    for _ in range(n):
        fn_cpu()
    tc = (time.perf_counter() - t0) / n

    gc.collect()
    t0 = time.perf_counter()
    for _ in range(n):
        fn_gpu()
    tg = (time.perf_counter() - t0) / n

    print(f"{label:38s} cpu={tc*1e3:9.3f}ms  gpu={tg*1e3:9.3f}ms  "
          f"gpu/cpu={tg/tc:6.2f}x", flush=True)


def main():
    N = 1 << 20
    xc = np.random.randn(N).astype(np.float32)
    yc = np.random.randn(N).astype(np.float32)

    def c_add(): return fresh(xc).add(fresh(yc)).numpy()
    def g_add(): return fresh(xc).to("gpu").add(fresh(yc).to("gpu")).numpy()
    bench("add 1M (fresh tensors)", c_add, g_add)

    def c_sum(): return fresh(xc).sum().numpy()
    def g_sum(): return fresh(xc).to("gpu").sum().numpy()
    bench("sum 1M (fresh tensors)", c_sum, g_sum)

    def c_dot(): return fresh(xc).dot(fresh(yc)).numpy()
    def g_dot(): return fresh(xc).to("gpu").dot(fresh(yc).to("gpu")).numpy()
    bench("dot 1M (fresh tensors)", c_dot, g_dot)

    A = np.random.randn(512, 1024).astype(np.float32)
    W = np.random.randn(1024, 512).astype(np.float32)
    def c_mm(): return fresh(A).dot(fresh(W)).numpy()
    def g_mm(): return fresh(A).to("gpu").dot(fresh(W).to("gpu")).numpy()
    bench("matmul 512x1024x512 (fwd)", c_mm, g_mm)

    def c_mm_b(): return fresh(A).dot(fresh(W)).square().mean().backward()
    def g_mm_b(): return fresh(A).to("gpu").dot(fresh(W).to("gpu")).square().mean().backward()
    bench("matmul 512x1024x512 (fwd+bwd)", c_mm_b, g_mm_b)

    Xc = np.random.randn(16, 64, 7, 7).astype(np.float32)
    Wc = np.random.randn(128, 64, 3, 3).astype(np.float32)
    def c_cv(): return fresh(Xc).conv2d(fresh(Wc)).numpy()
    def g_cv(): return fresh(Xc).to("gpu").conv2d(fresh(Wc).to("gpu")).numpy()
    bench("conv 16x64x7x7 / 128 (fwd)", c_cv, g_cv)

    def c_cv_b(): return fresh(Xc).conv2d(fresh(Wc)).square().mean().backward()
    def g_cv_b(): return fresh(Xc).to("gpu").conv2d(fresh(Wc).to("gpu")).square().mean().backward()
    bench("conv 16x64x7x7 / 128 (fwd+bwd)", c_cv_b, g_cv_b)

    caches = len(CL._kernel_cache)
    print(f"\nOpenCL kernel cache entries after all benches: {caches}")


if __name__ == "__main__":
    main()
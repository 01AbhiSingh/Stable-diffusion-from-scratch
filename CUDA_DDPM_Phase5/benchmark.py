"""Phase 5 against the best Python can do.

    python3 benchmark.py            # timings, then where the GPU time goes
    python3 benchmark.py --sweep    # also tune chunk_pixels for the new kernels

Everything runs the same weights, batch and BF16 precision. "Python" rows use only
PyTorch operations; the restructured one gets every trick Phase 5 gets.
"""
import argparse
import collections
import copy
import gc
import json
import statistics
import tempfile
import time
from types import SimpleNamespace

import torch

import paths
import ddpm_fused
import torch_ops
from common import load_unet
from diffusion.sampling import sample_step as phase2_step
from diffusion.scheduler import ddpmScheduler
from fast_sampler import FastSampler
from fast_unet import optimize_unet, to_bf16_weights
from fused_unet import FusedUNet

DEV = "cuda"


def python_loop(model, sched, shape, autocast=False):
    @torch.inference_mode()
    def run(steps):
        x = torch.randn(shape, device=DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=autocast):
            for t in range(sched.T - 1, sched.T - 1 - steps, -1):
                x = phase2_step(model, x, t, sched)
    return run


def cuda_loop(model, sched, shape):
    sampler = FastSampler(model, sched, shape, device=DEV)

    def run(steps):
        sampler.reset()
        sampler.run(steps)
    return run


def build_rows(base, sched, shape):
    """(name, is_python, cudnn_benchmark, build)"""
    def eager():
        return python_loop(copy.deepcopy(base), sched, shape, autocast=True)

    def compiled_tuned():
        m = to_bf16_weights(copy.deepcopy(base)).to(memory_format=torch.channels_last)
        m = torch.compile(m, mode="reduce-overhead")
        return python_loop(lambda x, t: m(x.bfloat16(), t), sched, shape)

    def compiled_rebuilt():
        m = torch.compile(FusedUNet(base, torch_ops, timesteps=sched.T), mode="reduce-overhead")
        return python_loop(lambda x, t: SimpleNamespace(sample=m(x, t, False)[0]), sched, shape)

    def phase4():
        return cuda_loop(optimize_unet(copy.deepcopy(base)), sched, shape)

    def phase5():
        return cuda_loop(FusedUNet(base, ddpm_fused, timesteps=sched.T), sched, shape)

    return [
        ("Phase 2 eager", True, False, eager),
        ("torch.compile, tuned (last winner)", True, False, compiled_tuned),
        ("torch.compile, rebuilt UNet", True, False, compiled_rebuilt),
        ("Phase 4 CUDA", False, False, phase4),
        ("Phase 5 CUDA", False, False, phase5),
        # cudnn.benchmark lets cuDNN time its convolution algorithms and keep the fastest.
        ("torch.compile, tuned   + cudnn.benchmark", True, True, compiled_tuned),
        ("torch.compile, rebuilt + cudnn.benchmark", True, True, compiled_rebuilt),
        ("Phase 5 CUDA           + cudnn.benchmark", False, True, phase5),
        ("(Phase 2 eager again: drift check)", None, False, eager),
    ]


def measure(run, steps, trials):
    times = []
    for _ in range(trials):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(steps)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000 / steps)
    return times


OURS = ("merge_kernel", "stats_kernel", "apply_kernel", "upsample_kernel", "attention_kernel",
        "ddpm_reverse_kernel", "gn_nhwc")
CONV = ("fprop", "cudnn", "cutlass", "gemm", "xmma", "conv")


def gpu_breakdown(run, steps=10):
    """GPU time per step by kernel type, from the profiler."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(steps)
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        prof.export_chrome_trace(f.name)
        with open(f.name) as g:
            events = [e for e in json.load(g)["traceEvents"] if e.get("cat") == "kernel"]
    groups = collections.defaultdict(lambda: [0, 0.0])
    for e in events:
        name = e["name"]
        label = next((k for k in OURS if k in name), None)
        if label is None:
            label = ("compiler-generated (triton)" if name.startswith("triton") else
                     "attention (flash)" if "flash" in name else
                     "convolution / matmul" if any(c in name for c in CONV) else "other PyTorch")
        groups[label][0] += 1
        groups[label][1] += e["dur"]
    for label, (n, us) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        print(f"    {label:30s} {n / steps:7.1f} launches {us / steps:9.1f} us")
    print(f"    {'total GPU time':30s} {len(events) / steps:7.1f} launches "
          f"{sum(e['dur'] for e in events) / steps:9.1f} us")


def sweep(B):
    from benchmark_kernels import gpu_us
    chunks = [8, 16, 32, 64]
    print(f"\nMicroseconds of GPU time by chunk_pixels (batch {B})")
    print(f"{'':34s} " + " ".join(f"{c:>8d}" for c in chunks))
    for C, S in [(64, 32), (128, 16), (256, 16), (256, 8), (512, 8)]:
        def image(channels):
            return torch.randn(B, channels, S, S, device=DEV).bfloat16().to(memory_format=torch.channels_last)
        a, r, half = image(C), image(C), image(C // 2)
        w, b = torch.ones(C, device=DEV), torch.zeros(C, device=DEV)
        table, t = torch.randn(10, C, device=DEV), torch.zeros(B, dtype=torch.long, device=DEV)
        cases = {
            "merge residual + norm": lambda c: ddpm_fused.merge_norm(a, b, r, None, w, b, 32, 1e-5, True, c),
            "merge residual + concat + norm": lambda c: ddpm_fused.merge_norm(
                half, b[: C // 2], half, half, w, b, 32, 1e-5, True, c),
            "norm with table": lambda c: ddpm_fused.norm(a, table, t, w, b, 32, 1e-5, True, c),
        }
        print(f"{C} x {S} x {S}")
        for name, fn in cases.items():
            print(f"  {name:32s} " + " ".join(f"{gpu_us(lambda: fn(c)):8.2f}" for c in chunks))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    base, cfg = load_unet(args.checkpoint, DEV)
    sched = ddpmScheduler(cfg["diffusion"], device=DEV)
    if not 1 <= args.steps <= sched.T:
        p.error(f"--steps must be between 1 and {sched.T}")
    shape = (args.batch_size, 1, 32, 32)
    torch._dynamo.config.recompile_limit = 32
    print(f"{torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | batch {args.batch_size}\n")

    results, rows = [], build_rows(base, sched, shape)
    for name, is_python, cudnn_benchmark, build in rows:
        torch.backends.cudnn.benchmark = cudnn_benchmark
        run = build()
        run(20)  # warm-up, compilation, cuDNN's own search
        times = measure(run, args.steps, args.trials)
        results.append(dict(name=name, python=is_python, ms=statistics.median(times),
                            min=min(times), max=max(times)))
        print(f"{name:42s} {results[-1]['ms']:7.3f} ms/step   ({min(times):.3f}-{max(times):.3f})")
        run = None
        gc.collect()
        torch.cuda.empty_cache()

    timed = results[:-1]
    best_py = min((r for r in timed if r["python"]), key=lambda r: r["ms"])
    best_cuda = min((r for r in timed if not r["python"]), key=lambda r: r["ms"])
    eager = timed[0]["ms"]
    ratio = best_py["ms"] / best_cuda["ms"]
    print(f"\nBest Python: {best_py['ms']:.3f} ms  {best_py['name']}  ({eager / best_py['ms']:.2f}x vs eager)")
    print(f"Best CUDA:   {best_cuda['ms']:.3f} ms  {best_cuda['name']}  ({eager / best_cuda['ms']:.2f}x vs eager)")
    print(f"CUDA vs best Python: {ratio:.3f}x " + ("-> CUDA wins" if ratio > 1 else "-> Python wins"))
    print(f"Drift between the two eager runs: {results[-1]['ms'] / eager - 1:+.1%} "
          "(a smaller gap than this is noise)")

    with open(paths.HERE / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nWhere the GPU time goes, per step")
    for best in (best_py, best_cuda):
        _, _, cudnn_benchmark, build = next(r for r in rows if r[0] == best["name"])
        torch.backends.cudnn.benchmark = cudnn_benchmark
        run = build()
        run(20)
        print(f"  {best['name']}")
        gpu_breakdown(run)
        run = None
        gc.collect()
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = False
    if args.sweep:
        sweep(args.batch_size)


if __name__ == "__main__":
    main()

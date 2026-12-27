"""Time one full reverse step (UNet + DDPM update) for every version of the project.

    python3 benchmark_all.py
    python3 benchmark_all.py --checkpoint ../BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt

All versions use the same UNet weights, batch size and image size. Speed does not
depend on the weights, so a checkpoint is optional.
"""
import argparse
import copy
import gc
import importlib.util
import json
import statistics
import sys
import time
from contextlib import nullcontext

import torch

from common import HERE, PHASE1, PHASE3, load_unet
from diffusion.sampling import sample_step as phase2_step
from diffusion.scheduler import ddpmScheduler
from fast_sampler import FastSampler
from fast_unet import fuse_groupnorm_silu, optimize_unet, to_bf16_weights

DEV = "cuda"


def load_phase1_step():
    spec = importlib.util.spec_from_file_location("phase1_sampling", PHASE1 / "sampling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sample_step


def python_loop(step_fn, shape, T, autocast):
    """Runs a Phase 1/2/3 style step the way those projects run it."""
    @torch.inference_mode()
    def run(steps):
        x = torch.randn(shape, device=DEV)
        amp = torch.autocast(DEV, dtype=torch.bfloat16) if autocast else nullcontext()
        with amp:
            for t in range(T - 1, T - 1 - steps, -1):
                x = step_fn(x, t)
    return run


def fast_loop(sampler):
    def run(steps):
        sampler.reset()
        sampler.run(steps)
    return run


def build_versions(base, sched, shape):
    """(name, function that builds run(steps)). Built one at a time to save VRAM."""
    B, T = shape[0], sched.T

    def phase1():
        step, m = load_phase1_step(), copy.deepcopy(base)
        return python_loop(lambda x, t: step(m, x, torch.full((B,), t, device=DEV), sched), shape, T, False)

    def phase2():
        m = copy.deepcopy(base)
        return python_loop(lambda x, t: phase2_step(m, x, t, sched), shape, T, True)

    def phase2_compiled():
        torch._dynamo.config.recompile_limit = 32
        m = torch.compile(copy.deepcopy(base), mode="reduce-overhead")
        return python_loop(lambda x, t: phase2_step(m, x, t, sched), shape, T, True)

    def phase2_compiled_tuned():
        # The same non-kernel improvements Phase 4 gets, so the comparison is fair.
        m = to_bf16_weights(copy.deepcopy(base)).to(memory_format=torch.channels_last)
        m = torch.compile(m, mode="reduce-overhead")
        bf16_model = lambda x, t: m(x.bfloat16(), t)
        return python_loop(lambda x, t: phase2_step(bf16_model, x, t, sched), shape, T, False)

    def phase3():
        sys.path.insert(0, str(PHASE3))
        from diffusion.cuda_sampling import sample_step_cuda
        m = copy.deepcopy(base)
        return python_loop(lambda x, t: sample_step_cuda(m, x, t, sched), shape, T, True)

    def fast(prepare, **kw):
        return lambda: fast_loop(FastSampler(prepare(copy.deepcopy(base)), sched, shape, device=DEV, **kw))

    return [
        ("Phase 1  brute force (FP32)", phase1),
        ("Phase 2  eager (BF16)", phase2),
        ("Phase 2  torch.compile", phase2_compiled),
        ("torch.compile + ch.last + BF16 weights", phase2_compiled_tuned),
        ("Phase 3  CUDA reverse kernel", phase3),
        # Phase 4, one change at a time:
        ("Phase 4a new reverse kernel only", fast(lambda m: m, autocast=True, use_graph=False)),
        ("Phase 4b + fused GroupNorm+SiLU", fast(fuse_groupnorm_silu, autocast=True, use_graph=False)),
        ("Phase 4c1 + BF16 weights", fast(lambda m: to_bf16_weights(fuse_groupnorm_silu(m)), use_graph=False)),
        ("Phase 4c2 + channels_last", fast(optimize_unet, use_graph=False)),
        ("Phase 4d + CUDA graph  (final)", fast(optimize_unet)),
        # Control: how much would the graph give without the GroupNorm kernel?
        ("Control: 4a + CUDA graph", fast(lambda m: m, autocast=True)),
    ]


def measure(run, steps, trials):
    run(20)  # warm-up; also triggers torch.compile
    times = []
    for _ in range(trials):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(steps)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000 / steps)
    return times


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=200, help="timed steps per trial")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--output", default=str(HERE / "benchmark_results.json"))
    args = p.parse_args()

    base, cfg = load_unet(args.checkpoint, DEV)
    sched = ddpmScheduler(cfg["diffusion"], device=DEV)
    if not 1 <= args.steps <= sched.T:
        p.error(f"--steps must be between 1 and {sched.T}")
    shape = (args.batch_size, 1, 32, 32)
    print(f"{torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | batch {args.batch_size}")

    versions = build_versions(base, sched, shape)
    versions.append(("(Phase 2 eager again: drift check)", versions[1][1]))
    results = []
    for name, build in versions:
        try:
            run = build()
            times = measure(run, args.steps, args.trials)
        except ImportError as e:
            print(f"  skipped {name}: {e}")
            continue
        results.append({"name": name, "ms_per_step": statistics.median(times),
                        "min": min(times), "max": max(times)})
        print(f"  {name:40s} {results[-1]['ms_per_step']:8.3f} ms/step")
        run = None
        gc.collect()
        torch.cuda.empty_cache()

    ms = {r["name"]: r["ms_per_step"] for r in results}
    compiled = [ms[versions[i][0]] for i in (2, 3) if versions[i][0] in ms]
    refs = [ms[versions[0][0]], ms[versions[1][0]], min(compiled)]  # best compiled row
    print(f"\n{'':40s} {'ms/step':>8s} {'min-max':>15s} {'s/1000 steps':>13s} "
          f"{'vs P1':>7s} {'vs P2':>7s} {'vs compile':>10s}")
    for r in results:
        m = r["ms_per_step"]
        r["speedup_vs"] = dict(zip(("phase1", "phase2", "best_compiled"), (x / m for x in refs)))
        print(f"{r['name']:40s} {m:8.3f} {r['min']:7.3f}-{r['max']:<7.3f} {m:13.2f} "
              f"{refs[0] / m:6.2f}x {refs[1] / m:6.2f}x {refs[2] / m:9.2f}x")
    drift = results[-1]["ms_per_step"] / refs[1] - 1
    print(f"\nDrift between the two Phase 2 runs: {drift:+.1%}. "
          "Differences smaller than this are noise (laptop GPUs slow down when hot).")
    with open(args.output, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "batch": args.batch_size, "steps": args.steps, "results": results}, f, indent=2)
    print("Saved", args.output)


if __name__ == "__main__":
    main()

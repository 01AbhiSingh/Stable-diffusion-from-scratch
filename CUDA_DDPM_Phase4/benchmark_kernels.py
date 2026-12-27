"""GPU-only time of each GroupNorm+SiLU and reverse-step implementation.

    python3 benchmark_kernels.py
    python3 benchmark_kernels.py --sweep     # tune chunk_pixels for your GPU

Calls are recorded into a CUDA graph, so Python overhead is not measured.
"""
import argparse
import statistics
import sys

import torch
import torch.nn.functional as F

import common
import ddpm_fast
from diffusion.scheduler import ddpmScheduler
from fast_sampler import reverse_table

sys.path.insert(0, str(common.PHASE3))
try:
    import gn_silu_cuda
except ImportError:
    gn_silu_cuda = None
try:
    import ddpm_cuda
except ImportError:
    ddpm_cuda = None

# Every GroupNorm+SiLU in this UNet at batch 16: (channels, size) -> calls per step.
# Counted from profiler_results/unet_eager.json.
SITES = {(64, 32): 8, (128, 32): 2, (192, 32): 1, (64, 16): 1, (128, 16): 6, (192, 16): 1,
         (256, 16): 1, (384, 16): 1, (128, 8): 1, (256, 8): 10, (384, 8): 1, (512, 8): 2}


@torch.inference_mode()
def gpu_us(fn, calls=20, replays=50, trials=7):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    out = []
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end) * 1000 / (replays * calls))
    return statistics.median(out)


def groupnorm(B):
    total = {}
    print(f"\nGroupNorm+SiLU, BF16 in and out, batch {B}: microseconds of GPU time per call")
    print(f"{'C x H x W':>14s} {'calls/step':>10s} {'PyTorch':>9s} {'Phase 3':>9s} {'P4 NCHW':>9s} {'P4 NHWC':>9s}")
    for (C, S), calls in SITES.items():
        x = torch.randn(B, C, S, S, device="cuda", dtype=torch.bfloat16)
        x_cl = x.to(memory_format=torch.channels_last)
        w, b = torch.ones(C, device="cuda"), torch.zeros(C, device="cuda")
        fns = {
            # What autocast really runs: cast up, GroupNorm, SiLU, cast down.
            "PyTorch": lambda: F.silu(F.group_norm(x.float(), 32, w, b, 1e-5)).bfloat16(),
            "Phase 3": (lambda: gn_silu_cuda.forward(x, w, b, 32, 1e-5)) if gn_silu_cuda else None,
            "P4 NCHW": lambda: ddpm_fast.gn_silu(x, w, b, 32),
            "P4 NHWC": lambda: ddpm_fast.gn_silu(x_cl, w, b, 32),
        }
        row = {k: gpu_us(f) if f else float("nan") for k, f in fns.items()}
        for k, v in row.items():
            total[k] = total.get(k, 0) + v * calls
        print(f"{f'{C} x {S} x {S}':>14s} {calls:10d} " + " ".join(f"{v:9.2f}" for v in row.values()))
    print(f"{'per UNet step':>14s} {sum(SITES.values()):10d} " + " ".join(f"{v:9.1f}" for v in total.values()))
    print("NHWC also removes layout conversions around the convolutions; those are not in this table.")


def sweep(B):
    chunks = [8, 16, 32, 64, 128, 256]
    print(f"\nP4 NHWC, microseconds per call by chunk_pixels (batch {B})")
    print(f"{'C x H x W':>14s} " + " ".join(f"{c:>8d}" for c in chunks))
    for C, S in [(64, 32), (128, 16), (256, 16), (256, 8), (512, 8)]:
        x = torch.randn(B, C, S, S, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        w, b = torch.ones(C, device="cuda"), torch.zeros(C, device="cuda")
        print(f"{f'{C} x {S} x {S}':>14s} " + " ".join(
            f"{gpu_us(lambda: ddpm_fast.gn_silu(x, w, b, 32, 1e-5, c)):8.2f}" if c <= S * S else f"{'-':>8s}"
            for c in chunks))


def reverse(B):
    s = ddpmScheduler(common.load_config()["diffusion"], device="cuda")
    table = reverse_table(s).to("cuda")
    x, eps = torch.randn(B, 1, 32, 32, device="cuda"), torch.randn(B, 1, 32, 32, device="cuda").bfloat16()
    t, seed = torch.full((B,), 500, device="cuda"), torch.zeros(1, dtype=torch.long, device="cuda")

    def pytorch():
        mean = s.sqrt_recip_alpha[500] * (x - s.betas[500] / s.sqrt_one_minus_alpha_bar[500] * eps.float())
        return mean + s.posterior_variance[500].sqrt() * torch.randn_like(x)

    fns = {"PyTorch": pytorch, "Phase 4": lambda: ddpm_fast.reverse_(x, eps, table, t, seed)}
    if ddpm_cuda:
        fns["Phase 3"] = lambda: ddpm_cuda.reverse(
            x, eps.float(), torch.randn_like(x), s.betas, s.sqrt_one_minus_alpha_bar,
            s.sqrt_recip_alpha, s.posterior_variance, 500)
    print(f"\nReverse step including noise generation, batch {B}: microseconds of GPU time")
    for k in sorted(fns):
        print(f"  {k}: {gpu_us(fns[k]):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--sweep", action="store_true")
    a = p.parse_args()
    print(torch.cuda.get_device_name(0), "| PyTorch", torch.__version__)
    groupnorm(a.batch_size)
    reverse(a.batch_size)
    if a.sweep:
        sweep(a.batch_size)

"""Phase 5 against plain PyTorch and the original UNet.

    python3 tests/test_phase5.py          # real CUDA extension
    python3 tests/test_phase5.py --cpu    # same kernel source, emulated on the CPU
"""
import argparse
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
CPU = parser.parse_args().cpu
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import paths  # noqa: E402
if CPU:
    sys.path.insert(0, str(paths.PHASE4 / "tests"))
    import emulated_ddpm_fast
    import emulated_ddpm_fused
    sys.modules["ddpm_fast"], sys.modules["ddpm_fused"] = emulated_ddpm_fast, emulated_ddpm_fused
import ddpm_fused  # noqa: E402
import torch_ops  # noqa: E402
from common import load_unet  # noqa: E402
from fused_unet import FusedUNet  # noqa: E402

DEV = "cpu" if CPU else "cuda"


def image(B, C, H, W, dtype):
    return torch.randn(B, C, H, W, device=DEV).to(dtype).to(memory_format=torch.channels_last)


def close(got, want, what):
    """FP32: tight. BF16: at most about one rounding step."""
    assert got.shape == want.shape and got.dtype == want.dtype, what
    if want.dim() == 4:
        assert got.is_contiguous(memory_format=torch.channels_last), what
    rel, abs_ = (2**-7, 2e-4) if got.dtype == torch.bfloat16 else (1e-5, 2e-5)
    err, want = (got.double() - want.double()).abs(), want.double().abs()
    assert (err <= want * rel + abs_).all(), (what, err.max().item())


@torch.inference_mode()
def test_ops():
    sizes = [(3, 64, 32, 32, 64), (2, 128, 16, 16, 64), (2, 256, 8, 8, 128), (2, 256, 8, 8, 256),
             (2, 32, 7, 5, 64)]
    for dtype in (torch.float32, torch.bfloat16):
        for B, C, H, W, Cs in sizes:
            a, r, s = image(B, C, H, W, dtype), image(B, C, H, W, dtype), image(B, Cs, H, W, dtype)
            bias = torch.randn(C, device=DEV)
            for res in (None, r):
                for skip in (None, s):
                    what = f"{(B, C, H, W, Cs)} {dtype} residual={res is not None} skip={skip is not None}"
                    close(ddpm_fused.merge(a, bias, res, skip), torch_ops.merge(a, bias, res, skip), what)
                    n = C + (Cs if skip is not None else 0)
                    w, b = 1 + 0.1 * torch.randn(n, device=DEV), 0.1 * torch.randn(n, device=DEV)
                    for silu in (True, False):
                        for chunk in (0, 7):
                            args = (a, bias, res, skip, w, b, 32, 1e-5, silu, chunk)
                            for g, e in zip(ddpm_fused.merge_norm(*args), torch_ops.merge_norm(*args)):
                                close(g, e, "merge_norm " + what)
                close(ddpm_fused.upsample2x(a, bias, res), torch_ops.upsample2x(a, bias, res), "upsample")
            w, b = 1 + 0.1 * torch.randn(C, device=DEV), 0.1 * torch.randn(C, device=DEV)
            table, t = torch.randn(10, C, device=DEV), torch.randint(0, 10, (B,), device=DEV)
            args = (a, table, t, w, b, 32, 1e-5, True, 0)
            close(ddpm_fused.norm(*args), torch_ops.norm(*args), "norm")
        for N, heads in ((64, 32), (49, 4), (256, 8)):
            qkv, bias = torch.randn(2, N, 24 * heads, device=DEV).to(dtype), torch.randn(24 * heads, device=DEV)
            got, want = ddpm_fused.attention(qkv, bias, heads), torch_ops.attention(qkv, bias, heads)
            err = (got.float() - want.float()).abs().max().item()
            assert err < (0.05 if dtype == torch.bfloat16 else 1e-5), ("attention", N, err)
    print("PASS operations: merge, merge+norm, norm, upsample, attention; FP32 and BF16")


@torch.inference_mode()
def test_unet():
    torch.backends.cudnn.allow_tf32 = False  # compare in true FP32
    unet, _ = load_unet(None, DEV)
    torch.manual_seed(1)
    x, t = torch.randn(3, 1, 32, 32, device=DEV), torch.tensor([999, 500, 0], device=DEV)
    exact = unet(x, t).sample
    std = exact.std().item()
    for name, ops in (("PyTorch ops", torch_ops), ("CUDA kernels", ddpm_fused)):
        err = (FusedUNet(unet, ops, torch.float32)(x, t).sample - exact).abs().max().item() / std
        assert err < 1e-3, (name, err)
        print(f"PASS rebuilt UNet in FP32, {name}: max error {err:.1e} of output std")

    def rms(y):
        return (y.float() - exact).square().mean().sqrt().item() / std

    with torch.autocast(DEV, dtype=torch.bfloat16):
        phase2 = rms(unet(x, t).sample)
    phase5 = rms(FusedUNet(unet, ddpm_fused)(x, t).sample)
    assert phase5 < 1.5 * phase2 + 1e-3, (phase5, phase2)
    print(f"PASS rebuilt UNet in BF16: error vs FP32 {phase5:.2e} (Phase 2 autocast: {phase2:.2e})")


@torch.inference_mode()
def test_sampler():
    from diffusion.scheduler import ddpmScheduler
    from fast_sampler import FastSampler
    unet, cfg = load_unet(None, DEV)
    sched = ddpmScheduler(cfg["diffusion"], device=DEV)
    out = []
    for use_graph in ((False,) if CPU else (False, True)):
        s = FastSampler(FusedUNet(unet, ddpm_fused), sched, (4, 1, 32, 32), use_graph=use_graph, device=DEV)
        s.reset(seed=7)
        s.run(3 if CPU else 20)
        out.append(s.x.clone())
        assert s.x.isfinite().all() and (s.t == sched.T - 1 - (3 if CPU else 20)).all()
    if not CPU:
        torch.testing.assert_close(out[0], out[1], atol=1e-2, rtol=1e-2)
    print("PASS sampler" + (" (graph part needs a GPU)" if CPU else ": graph replay matches eager"))


torch.manual_seed(42)
test_ops()
test_unet()
test_sampler()
print("\nAll Phase 5 tests passed" + (" in emulation." if CPU else f" on {torch.cuda.get_device_name(0)}."))

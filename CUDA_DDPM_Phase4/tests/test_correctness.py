"""Compare the Phase 4 kernels with PyTorch.

    python3 tests/test_correctness.py          # real CUDA extension
    python3 tests/test_correctness.py --cpu    # same kernel source, emulated on the CPU
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
CPU = parser.parse_args().cpu
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "Optimized_DDPM" / "Optimized_DDPM")]
if CPU:
    import emulated_ddpm_fast
    sys.modules["ddpm_fast"] = emulated_ddpm_fast
import ddpm_fast  # noqa: E402
from diffusion.scheduler import ddpmScheduler  # noqa: E402
from models.unet import get_model  # noqa: E402
from utils.config import load_config  # noqa: E402
import fast_sampler  # noqa: E402
import fast_unet  # noqa: E402

DEV = "cpu" if CPU else "cuda"
FORMATS = {"NCHW": torch.contiguous_format, "NHWC": torch.channels_last}


def reference(x, w, b, groups, eps=1e-5):
    """What Phase 2 computes: under autocast, GroupNorm and SiLU run in FP32."""
    return F.silu(F.group_norm(x.float(), groups, w, b, eps))


def test_groupnorm():
    shapes = [((4, 64, 32, 32), 32), ((4, 192, 32, 32), 32), ((4, 384, 16, 16), 32),
              ((4, 512, 8, 8), 32), ((2, 64, 7, 9), 16), ((3, 48, 5, 5), 1), ((2, 6, 3, 1), 3)]
    for shape, groups in shapes:
        C = shape[1]
        w, b = 1 + 0.1 * torch.randn(C, device=DEV), 0.1 * torch.randn(C, device=DEV)
        base = torch.randn(shape, device=DEV)
        # Inputs that break careless variance code: huge offset, constant group, outlier pivot.
        cases = {"normal": base, "offset": base + 1000.0, "constant": torch.full_like(base, 3.0)}
        outlier = base.clone(); outlier[:, :, 0, 0] = 50.0
        cases["outlier"] = outlier
        for layout, fmt in FORMATS.items():
            for case, data in cases.items():
                x = data.to(memory_format=fmt)
                exact = F.silu(F.group_norm(x.double(), groups, w.double(), b.double(), 1e-5))
                out = ddpm_fast.gn_silu(x, w, b, groups)
                assert out.stride() == x.stride(), "layout must be preserved"
                err = (out.double() - exact).abs().max().item()
                # A pivot k standard deviations away costs about k^2 * 1e-7 accuracy. The
                # outlier case is k = 27; 2e-4 is still far below BF16's 4e-3 resolution.
                limit = 2e-4 * exact.abs().max().item() if case == "outlier" else 2e-5
                assert err < limit, (shape, layout, case, err)
            x = base.to(torch.bfloat16).to(memory_format=fmt)
            out = ddpm_fast.gn_silu(x, w, b, groups)
            want = reference(x, w, b, groups).to(torch.bfloat16)
            # At most one BF16 rounding step apart.
            assert ((out.float() - want.float()).abs() <= want.float().abs() * 2**-7 + 1e-5).all(), (shape, layout)
    x = torch.randn(4, 64, 32, 32, device=DEV).to(memory_format=torch.channels_last)
    w, b = torch.ones(64, device=DEV), torch.zeros(64, device=DEV)
    want = ddpm_fast.gn_silu(x, w, b, 32)
    for chunk in (7, 32, 100, 256, 5000):
        torch.testing.assert_close(ddpm_fast.gn_silu(x, w, b, 32, 1e-5, chunk), want, atol=2e-6, rtol=1e-5)
    print("PASS GroupNorm+SiLU: 7 shapes, 2 layouts, FP32 and BF16, edge cases, chunk sizes")


def test_reverse(sched):
    table = fast_sampler.reverse_table(sched).to(DEV)
    seed = torch.zeros(1, dtype=torch.long, device=DEV)
    for shape in [(1, 1, 32, 32), (16, 1, 32, 32), (7, 3, 33, 35)]:
        for step in (999, 500, 1, 0):
            x, eps, z = (torch.randn(shape, device=DEV) for _ in range(3))
            t = torch.full((shape[0],), step, device=DEV)
            for dtype in (torch.float32, torch.bfloat16):
                e = eps.to(dtype)
                want = sched.sqrt_recip_alpha[step] * (
                    x - sched.betas[step] / sched.sqrt_one_minus_alpha_bar[step] * e.float())
                if step > 0:
                    want = want + sched.posterior_variance[step].sqrt() * z
                got = x.clone()
                ddpm_fast.reverse_(got, e, table, t, seed, z)
                torch.testing.assert_close(got, want, atol=3e-6, rtol=1e-5)
    print("PASS reverse step: matches Phase 2 for the same noise")


def test_noise(sched):
    # Isolate the kernel's noise: with x = eps = 0 the output is sigma * z.
    B, shape = 64, (64, 1, 64, 64)
    table = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 1000, device=DEV)

    def noise(step, seed, first=0):
        x = torch.zeros(shape, device=DEV)
        ddpm_fast.reverse_(x, torch.zeros_like(x), table, torch.full((B,), step, device=DEV),
                           torch.tensor([seed], device=DEV))
        return x.double()

    a, n = noise(500, 1), 64 * 64 * 64
    se = 1 / math.sqrt(n)
    assert abs(a.mean()) < 5 * se and abs(a.var() - 1) < 5 * math.sqrt(2) * se
    assert abs((a**3).mean()) < 5 * math.sqrt(15) * se and abs((a**4).mean() - 3) < 5 * math.sqrt(96) * se
    s = a.flatten().sort().values
    cdf = 0.5 * (1 + torch.erf(s / math.sqrt(2)))
    ks = (cdf - (torch.arange(n, device=DEV) + 0.5) / n).abs().max().item()
    assert ks < 1.95 * se, ks
    assert torch.equal(a, noise(500, 1)), "same seed and step must repeat"
    others = {"step": noise(499, 1), "seed": noise(500, 2), "seed high bits": noise(500, 1 + 2**32),
              "image": a.roll(1, 0), "pixel": a.roll(1, -1), "quad": a.roll(4, -1)}
    for name, o in others.items():
        assert abs((a * o).mean()) < 5 * se, name
    print(f"PASS in-kernel noise: moments, KS distance {ks:.5f}, independent across step/seed/image/pixel")


def test_forward(sched):
    for shape in [(1, 1, 32, 32), (128, 1, 32, 32), (7, 3, 33, 35)]:
        x0, eps = torch.randn(shape, device=DEV), torch.randn(shape, device=DEV)
        t = torch.randint(0, 1000, (shape[0],), device=DEV); t[0] = 0; t[-1] = 999
        want = (sched.sqrt_alpha_bar[t].view(-1, 1, 1, 1) * x0
                + sched.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1) * eps)
        got = ddpm_fast.forward(x0, eps, t, sched.sqrt_alpha_bar, sched.sqrt_one_minus_alpha_bar)
        torch.testing.assert_close(got, want, atol=3e-6, rtol=1e-5)
    print("PASS forward step: matches Phase 2")


@torch.inference_mode()
def test_unet(cfg):
    torch.backends.cudnn.allow_tf32 = False  # else "FP32" convolutions round to 10 bits
    torch.manual_seed(0)
    ref = get_model(cfg).to(DEV).eval()
    x, t = torch.randn(2, 1, 32, 32, device=DEV), torch.tensor([500, 500], device=DEV)
    exact = ref(x, t).sample
    for channels_last in (False, True):
        m = fast_unet.fuse_groupnorm_silu(copy.deepcopy(ref), channels_last)
        if channels_last:
            m = m.to(memory_format=torch.channels_last)
        err = (m(x, t).sample - exact).abs().max().item() / exact.std().item()
        assert err < 1e-3, err
        print(f"PASS UNet FP32, fused GroupNorm, channels_last={channels_last}: "
              f"max error {err:.1e} of output std")
    fused = sum(isinstance(m, fast_unet.GroupNormSiLU) for m in m.modules())
    with torch.autocast(DEV, dtype=torch.bfloat16):
        phase2 = ref(x, t).sample.float()
    phase4 = fast_unet.optimize_unet(copy.deepcopy(ref))(x.bfloat16(), t).sample.float()
    e2, e4 = ((o - exact).square().mean().sqrt().item() / exact.std().item() for o in (phase2, phase4))
    print(f"     BF16 error vs FP32 (relative RMS): Phase 2 autocast {e2:.2e}, Phase 4 {e4:.2e}; "
          f"{fused} GroupNorm+SiLU pairs fused")
    assert e4 < 1.5 * e2 + 1e-3, "Phase 4 must be about as accurate as Phase 2's autocast"
    print("PASS UNet BF16: as accurate as Phase 2")


@torch.inference_mode()
def test_full_sampling(sched):
    """1000 real sampler steps on data whose perfect denoiser is known.

    If the data is N(mean, std^2), E[eps | x_t] has a closed form. Sampling with it
    must give back that mean and std, which checks table, noise and loop together.
    """
    mean, std, ab = 0.7, 0.5, sched.alpha_bar

    def perfect_model(x, t, return_dict=False):
        a = ab[t].view(-1, 1, 1, 1)
        return ((1 - a).sqrt() * (x.float() - a.sqrt() * mean) / (a * std**2 + 1 - a),)

    s = fast_sampler.FastSampler(perfect_model, sched, (8, 1, 32, 32), use_graph=not CPU,
                                 autocast=not CPU, device=DEV)
    if CPU:
        s._step = lambda: (ddpm_fast.reverse_(s.x, perfect_model(s.x, s.t)[0], s.table, s.t, s.seed),
                           s.t.sub_(1))
    x = s.sample(seed=3)
    assert abs(x.mean() - mean) < 0.03 and abs(x.std() - std) < 0.03, (x.mean(), x.std())
    print(f"PASS full 1000-step sampling: target mean {mean} std {std}, "
          f"got {x.mean():.3f} and {x.std():.3f}")


@torch.inference_mode()
def test_graph(cfg, sched):
    torch.manual_seed(0)
    model = fast_unet.optimize_unet(get_model(cfg).to(DEV))
    out = []
    for use_graph in (False, True):
        s = fast_sampler.FastSampler(model, sched, (4, 1, 32, 32), use_graph=use_graph)
        s.reset(seed=7); s.run(20)
        assert (s.t == sched.T - 21).all(), "timestep must advance on the GPU"
        out.append(s.x.clone())
    torch.testing.assert_close(out[0], out[1], atol=1e-2, rtol=1e-2)
    print("PASS CUDA graph: 20 replayed steps match 20 eager steps")


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = load_config()
    sched = ddpmScheduler(cfg["diffusion"], device=DEV)
    test_groupnorm()
    test_reverse(sched)
    test_noise(sched)
    test_forward(sched)
    test_full_sampling(sched)
    test_unet(cfg)
    if CPU:
        import ctypes
        for ctr, key, want in [  # published Random123 test vectors
            ([0] * 4, [0] * 2, "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
            ([0xFFFFFFFF] * 4, [0xFFFFFFFF] * 2, "408f276d 41c83b0e a20bc7c6 6d5451fd"),
            ([0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344], [0xA4093822, 0x299F31D0],
             "d16cfe09 94fdcceb 5001e420 24126ea1")]:
            c = (ctypes.c_uint32 * 4)(*ctr)
            ddpm_fast.lib.emu_philox(c, *map(ctypes.c_uint32, key))
            assert " ".join(f"{v:08x}" for v in c) == want
        x = torch.cat([torch.randn(200000) * 10.0 ** torch.randint(-30, 30, (200000,)),
                       torch.tensor([0.0, -0.0, math.inf, -math.inf, 3.4e38, 1e-45])])
        y = torch.empty_like(x, dtype=torch.bfloat16)
        ddpm_fast.lib.emu_bf16_round(ddpm_fast._p(x), ddpm_fast._p(y), x.numel())
        assert torch.equal(y, x.bfloat16())
        print("PASS Philox matches the published test vectors; BF16 rounding is bit-exact")
        print("\nAll emulated tests passed. Now run without --cpu on your GPU.")
    else:
        test_graph(cfg, sched)
        print(f"\nAll tests passed on {torch.cuda.get_device_name(0)}.")

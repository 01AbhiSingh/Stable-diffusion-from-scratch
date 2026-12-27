"""Stand-in for the compiled extension: same functions, CPU tensors, same kernel source."""
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import torch

_here = Path(__file__).resolve().parent
_so = Path(tempfile.mkdtemp()) / "emu.so"
subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off",
                str(_here / "cpu_emulator.cpp"), "-o", str(_so)], check=True)
lib = ct.CDLL(str(_so))


def _p(t):
    return None if t is None else ct.c_void_p(t.data_ptr())


def gn_silu(x, weight, bias, groups, eps=1e-5, chunk_pixels=0):
    B, C, H, W = x.shape
    assert x.dtype in (torch.float32, torch.bfloat16) and C % groups == 0
    assert weight.dtype == bias.dtype == torch.float32
    if x.is_contiguous():
        chunk = 0
    else:
        assert x.is_contiguous(memory_format=torch.channels_last)
        chunk = min(chunk_pixels or max(32, (H * W + 15) // 16), H * W)  # as in bindings.cpp
    out = torch.empty_like(x)
    lib.emu_gn(int(x.dtype == torch.bfloat16), _p(x), _p(weight), _p(bias), _p(out),
               B, C, H * W, groups, ct.c_float(eps), chunk)
    return out


def reverse_(x, eps, table, t, seed, noise=None):
    assert x.is_contiguous() and eps.is_contiguous() and x.shape == eps.shape
    lib.emu_reverse(int(eps.dtype == torch.bfloat16), _p(x), _p(eps), _p(noise), _p(table),
                    _p(t), _p(seed), x.shape[0], x[0].numel())


def forward(x0, eps, t, sqrt_ab, sqrt_1m_ab):
    out = torch.empty_like(x0)
    lib.emu_forward(_p(x0), _p(eps), _p(t), _p(sqrt_ab), _p(sqrt_1m_ab), _p(out),
                    x0.shape[0], x0[0].numel())
    return out

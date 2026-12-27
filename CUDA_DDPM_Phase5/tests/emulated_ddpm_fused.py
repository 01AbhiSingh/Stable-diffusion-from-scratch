"""Stand-in for the ddpm_fused extension: CPU tensors, same kernel source."""
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import torch

_here = Path(__file__).resolve().parent
_so = Path(tempfile.mkdtemp()) / "emu5.so"
subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-w",
                f"-I{_here.parents[1] / 'CUDA_DDPM_Phase4' / 'csrc'}",
                str(_here / "cpu_emulator_phase5.cpp"), "-o", str(_so)], check=True)
lib = ct.CDLL(str(_so))
NHWC = torch.channels_last


class NormArgs(ct.Structure):
    _fields_ = [("w", ct.c_void_p), ("b", ct.c_void_p), ("groups", ct.c_int), ("eps", ct.c_float),
                ("silu", ct.c_int), ("chunk", ct.c_int)]


def _p(t):
    return None if t is None else ct.c_void_p(t.data_ptr())


def _norm(w, b, groups, eps, silu, chunk, C, hw):
    assert w.dtype == b.dtype == torch.float32 and w.numel() == b.numel() == C and C % groups == 0
    chunk = chunk or (16 if hw <= 64 and C <= 256 else max(32, (hw + 15) // 16))  # as in bindings
    return NormArgs(w.data_ptr(), b.data_ptr(), groups, eps, int(silu), min(chunk, hw))


def _bf(x):
    return int(x.dtype == torch.bfloat16)


def _check(a, *others):
    for o in (a, *others):
        assert o is None or (o.is_contiguous(memory_format=NHWC) and o.dtype == a.dtype), "layout/dtype"


def merge_norm(a, bias, r, s, w, b, groups, eps, silu, chunk=0, only_merge=False):
    _check(a, r, s)
    assert bias.dtype == torch.float32 and bias.numel() == a.shape[1]
    B, C1, H, W = a.shape
    C = C1 + (s.shape[1] if s is not None else 0)
    x = torch.empty(B, C, H, W, dtype=a.dtype).to(memory_format=NHWC)
    y = None if only_merge else torch.empty_like(x)
    n = None if only_merge else ct.byref(_norm(w, b, groups, eps, silu, chunk, C, H * W))
    lib.p5_merge(_bf(a), _p(a), _p(bias), _p(r), _p(s), B, C1, C, H * W, _p(x), n, _p(y))
    return x, y


def merge(a, bias, r, s):
    return merge_norm(a, bias, r, s, None, None, 0, 0, 0, only_merge=True)[0]


def norm(x, table, t, w, b, groups, eps, silu, chunk=0):
    _check(x)
    B, C, H, W = x.shape
    assert table.is_contiguous() and table.shape[1] == C and t.shape == (B,)
    y = torch.empty_like(x)
    lib.p5_norm(_bf(x), _p(x), _p(table), _p(t), B, C, H * W,
                ct.byref(_norm(w, b, groups, eps, silu, chunk, C, H * W)), _p(y))
    return y


def upsample2x(a, bias, r):
    _check(a, r)
    B, C, H, W = a.shape
    out = torch.empty(B, C, 2 * H, 2 * W, dtype=a.dtype).to(memory_format=NHWC)
    lib.p5_upsample(_bf(a), _p(a), _p(bias), _p(r), B, C, H, W, _p(out))
    return out


def attention(qkv, bias, heads):
    B, N, C = qkv.shape[0], qkv.shape[1], qkv.shape[2] // 3
    assert qkv.is_contiguous() and C == 8 * heads
    out = torch.empty(B, N, C, dtype=qkv.dtype)
    lib.p5_attention(_bf(qkv), _p(qkv), _p(bias), B, N, C, _p(out))
    return out

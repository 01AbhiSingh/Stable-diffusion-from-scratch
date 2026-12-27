"""The five Phase 5 operations in plain PyTorch.

Two jobs: the reference in the tests, and the strongest Python baseline. Under
torch.compile this gets every restructuring trick the CUDA version gets.
"""
import torch
import torch.nn.functional as F


def _group_norm(x, weight, bias, groups, eps, silu, dtype):
    y = F.group_norm(x, groups, weight, bias, eps)
    return (F.silu(y) if silu else y).to(dtype)


def merge(a, a_bias, residual, skip):
    x = a.float() + a_bias.view(1, -1, 1, 1)
    if residual is not None:
        x = x + residual.float()
    x = x.to(a.dtype)
    return x if skip is None else torch.cat([x, skip], dim=1)


def merge_norm(a, a_bias, residual, skip, weight, bias, groups, eps, silu, chunk_pixels=0):
    x = merge(a, a_bias, residual, skip)
    return x, _group_norm(x.float(), weight, bias, groups, eps, silu, a.dtype)


def norm(x, table, t, weight, bias, groups, eps, silu, chunk_pixels=0):
    return _group_norm(x.float() + table[t][:, :, None, None], weight, bias, groups, eps, silu, x.dtype)


def upsample2x(a, a_bias, residual):
    return F.interpolate(merge(a, a_bias, residual, None), scale_factor=2.0, mode="nearest")


def attention(qkv, bias, heads):
    B, N, C3 = qkv.shape
    q, k, v = (qkv.float() + bias).to(qkv.dtype).view(B, N, 3, heads, -1).permute(2, 0, 3, 1, 4)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C3 // 3)

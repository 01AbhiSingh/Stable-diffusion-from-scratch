"""Swap the slow parts of a trained diffusers UNet for the fused CUDA kernel."""
import torch
from torch import nn
import torch.nn.functional as F
from diffusers.models.resnet import ResnetBlock2D

import ddpm_fast


class GroupNormSiLU(nn.Module):
    """SiLU(GroupNorm(x)) in one call. Keeps weight/bias in FP32."""

    def __init__(self, gn: nn.GroupNorm, channels_last: bool):
        super().__init__()
        self.groups, self.eps = gn.num_groups, gn.eps
        self.format = torch.channels_last if channels_last else torch.contiguous_format
        self.weight = nn.Parameter(gn.weight.detach().float().clone(), requires_grad=False)
        self.bias = nn.Parameter(gn.bias.detach().float().clone(), requires_grad=False)

    def forward(self, x):
        x = x.contiguous(memory_format=self.format)  # no-op when already in that layout
        return ddpm_fast.gn_silu(x, self.weight, self.bias, self.groups, self.eps)


class FP32GroupNorm(nn.Module):
    """Stock GroupNorm for the one attention block, which has no SiLU after it."""

    def __init__(self, gn: nn.GroupNorm):
        super().__init__()
        self.gn = gn.float()

    def forward(self, x):
        g = self.gn
        return F.group_norm(x.float(), g.num_groups, g.weight, g.bias, g.eps).to(x.dtype)


def fuse_groupnorm_silu(unet, channels_last=False):
    """Replace every GroupNorm -> SiLU pair. Inference only: there is no backward."""
    for block in [m for m in unet.modules() if isinstance(m, ResnetBlock2D)]:
        if not isinstance(block.nonlinearity, nn.SiLU) or block.time_embedding_norm != "default":
            raise ValueError("fuse_groupnorm_silu only supports plain SiLU ResnetBlock2D")
        block.norm1 = GroupNormSiLU(block.norm1, channels_last)
        block.norm2 = GroupNormSiLU(block.norm2, channels_last)
        # The block also applies this SiLU to the time embedding, so when it
        # becomes a no-op, that one has to move in front of the projection.
        block.nonlinearity = nn.Identity()
        if block.time_emb_proj is not None and not block.skip_time_act:
            block.time_emb_proj = nn.Sequential(nn.SiLU(), block.time_emb_proj)
    if not isinstance(unet.conv_act, nn.SiLU):
        raise ValueError("expected SiLU before conv_out")
    unet.conv_norm_out = GroupNormSiLU(unet.conv_norm_out, channels_last)
    unet.conv_act = nn.Identity()
    return unet


def to_bf16_weights(unet):
    """Store Conv/Linear weights in BF16 once, instead of autocast re-casting them
    on every step. Norms stay in FP32. Run the result WITHOUT autocast."""
    for module in list(unet.modules()):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.to(torch.bfloat16)
        for name, child in list(module.named_children()):
            if isinstance(child, nn.GroupNorm) and not isinstance(module, FP32GroupNorm):
                setattr(module, name, FP32GroupNorm(child))
    return unet


def optimize_unet(unet):
    """Everything together. Load the checkpoint BEFORE calling this: some
    parameters get new names. Changes the model in place."""
    unet.eval().requires_grad_(False)
    fuse_groupnorm_silu(unet, channels_last=True)
    to_bf16_weights(unet)
    return unet.to(memory_format=torch.channels_last)

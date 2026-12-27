"""The Phase 1/2 UNet, rebuilt around its convolutions. Same weights, same maths.

Normal PyTorch finishes every operation before the next one starts. Here a residual
block returns PENDING work instead of a finished tensor:

    (a, bias, residual)   meaning   a + bias + residual

Whoever needs the value next does the additions inside its own kernel, together with
the concat, GroupNorm, SiLU or upsampling it had to do anyway.
"""
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from diffusers.models.resnet import ResnetBlock2D


def as_nhwc(x):
    """channels_last, spelled out in the strides.

    With ONE channel, NCHW and NHWC memory are identical and PyTorch assumes NCHW. The
    first convolution would then return NCHW, with layout conversions around it.
    """
    B, C, H, W = x.shape
    x = x.contiguous(memory_format=torch.channels_last)
    return x.as_strided(x.shape, (C * H * W, 1, C * W, C)) if C == 1 else x


class FusedUNet(nn.Module):
    """Built from a trained diffusers UNet2DModel with FP32 weights. Inference only.

    ops: module with merge / merge_norm / norm / upsample2x / attention, either the
    compiled `ddpm_fused` extension or `torch_ops`.
    """

    def __init__(self, unet, ops, dtype=torch.bfloat16, timesteps=1000):
        super().__init__()
        self.ops, self.dtype, self._count = ops, dtype, 0
        self._check_supported(unet)
        with torch.no_grad():
            # The time embedding depends only on t, so compute it once for every t.
            steps = torch.arange(timesteps, device=unet.conv_in.weight.device)
            emb = F.silu(unet.time_embedding(unet.time_proj(steps)))

            self.conv_in = self._conv(unet.conv_in)
            self.down = [SimpleNamespace(
                resnets=[self._resnet(r, emb) for r in b.resnets],
                resample=self._conv(b.downsamplers[0].conv) if b.downsamplers else None,
            ) for b in unet.down_blocks]
            self.mid = [self._resnet(r, emb) for r in unet.mid_block.resnets]
            self.attn = self._attention(unet.mid_block.attentions[0])
            self.up = [SimpleNamespace(
                resnets=[self._resnet(r, emb) for r in b.resnets],
                resample=self._conv(b.upsamplers[0].conv) if b.upsamplers else None,
            ) for b in unet.up_blocks]
            self.norm_out = self._norm(unet.conv_norm_out)
            self.conv_out = self._conv(unet.conv_out)
            self.conv_out_bias = self._keep(unet.conv_out.bias.to(dtype))
        self.eval()

    # ------------------------------------------------------------ taking weights
    @staticmethod
    def _check_supported(unet):
        c = unet.config
        ok = (all(t == "DownBlock2D" for t in c.down_block_types)
              and all(t == "UpBlock2D" for t in c.up_block_types)
              and c.act_fn == "silu" and c.time_embedding_type == "positional"
              and c.resnet_time_scale_shift == "default" and not c.center_input_sample
              and c.class_embed_type is None and c.downsample_padding == 1 and c.dropout == 0
              and c.attention_head_dim == 8 and len(unet.mid_block.attentions) == 1
              and all(r.output_scale_factor == 1 and r.upsample is None and r.downsample is None
                      for r in unet.modules() if isinstance(r, ResnetBlock2D)))
        if not ok or unet.conv_in.weight.dtype != torch.float32:
            raise ValueError("FusedUNet supports only this project's UNet, with FP32 weights")

    def _keep(self, tensor):
        """Register as a buffer, so .to() and torch.compile see it."""
        name = f"w{self._count}"
        self._count += 1
        self.register_buffer(name, tensor.detach().clone(), persistent=False)
        return name

    def _conv(self, m):
        return SimpleNamespace(w=self._keep(as_nhwc(m.weight.to(self.dtype))), b=self._keep(m.bias.float()),
                               stride=m.stride[0], pad=m.padding[0])

    def _norm(self, m, silu=True):
        return SimpleNamespace(w=self._keep(m.weight.float()), b=self._keep(m.bias.float()),
                               args=(m.num_groups, m.eps, silu))

    def _resnet(self, m, emb):
        conv2 = self._conv(m.conv2)
        shortcut = None
        if m.conv_shortcut is not None:
            # Two biases added to the same place are one bias.
            shortcut = self._conv(m.conv_shortcut)
            conv2.b = self._keep(m.conv2.bias.float() + m.conv_shortcut.bias.float())
        return SimpleNamespace(
            norm1=self._norm(m.norm1), conv1=self._conv(m.conv1),
            table=self._keep((m.time_emb_proj(emb) + m.conv1.bias).float()),  # [T, C]
            norm2=self._norm(m.norm2), conv2=conv2, shortcut=shortcut)

    def _attention(self, m):
        q, k, v, out = m.to_q, m.to_k, m.to_v, m.to_out[0]
        return SimpleNamespace(
            norm=self._norm(m.group_norm, silu=False), heads=m.heads,
            qkv=self._keep(torch.cat([q.weight, k.weight, v.weight]).to(self.dtype)),
            qkv_bias=self._keep(torch.cat([q.bias, k.bias, v.bias]).float()),
            out=self._keep(out.weight.to(self.dtype)), out_bias=self._keep(out.bias.float()))

    # ------------------------------------------------------------------- running
    def _g(self, name):
        return getattr(self, name)

    def _run_conv(self, conv, x):
        return F.conv2d(x, self._g(conv.w), None, conv.stride, conv.pad)

    def _merge_norm(self, pending, skip, norm):
        return self.ops.merge_norm(*pending, skip, self._g(norm.w), self._g(norm.b), *norm.args, 0)

    def _run_resnet(self, r, pending, skip, t):
        x, h = self._merge_norm(pending, skip, r.norm1)
        h = self._run_conv(r.conv1, h)
        h = self.ops.norm(h, self._g(r.table), t, self._g(r.norm2.w), self._g(r.norm2.b), *r.norm2.args, 0)
        h = self._run_conv(r.conv2, h)
        residual = x if r.shortcut is None else self._run_conv(r.shortcut, x)
        return x, (h, self._g(r.conv2.b), residual)

    def _run_attention(self, a, pending):
        x, h = self._merge_norm(pending, None, a.norm)
        B, C, H, W = h.shape
        # NHWC memory already is [B, tokens, C]: a view, not a copy.
        tokens = h.permute(0, 2, 3, 1).reshape(B * H * W, C)
        qkv = F.linear(tokens, self._g(a.qkv)).view(B, H * W, 3 * C)
        h = self.ops.attention(qkv, self._g(a.qkv_bias), a.heads)
        h = F.linear(h.reshape(B * H * W, C), self._g(a.out))
        return h.view(B, H, W, C).permute(0, 3, 1, 2), self._g(a.out_bias), x

    def forward(self, x, t, return_dict=True):
        ops, skips = self.ops, []
        x = as_nhwc(x.to(self.dtype))
        pending = (self._run_conv(self.conv_in, x), self._g(self.conv_in.b), None)

        for stage in self.down:
            for r in stage.resnets:
                x, pending = self._run_resnet(r, pending, None, t)
                skips.append(x)  # the finished INPUT of this block
            if stage.resample is not None:
                x = ops.merge(*pending, None)
                skips.append(x)
                pending = (self._run_conv(stage.resample, x), self._g(stage.resample.b), None)

        x, pending = self._run_resnet(self.mid[0], pending, None, t)
        skips.append(x)
        pending = self._run_attention(self.attn, pending)
        _, pending = self._run_resnet(self.mid[1], pending, None, t)

        for stage in self.up:
            for r in stage.resnets:
                _, pending = self._run_resnet(r, pending, skips.pop(), t)
            if stage.resample is not None:
                x = ops.upsample2x(*pending)
                pending = (self._run_conv(stage.resample, x), self._g(stage.resample.b), None)

        _, h = self._merge_norm(pending, None, self.norm_out)
        out = F.conv2d(h, self._g(self.conv_out.w), self._g(self.conv_out_bias), 1, self.conv_out.pad)
        return SimpleNamespace(sample=out) if return_dict else (out,)

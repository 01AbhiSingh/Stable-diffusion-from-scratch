# Phase 5: the UNet rebuilt around its convolutions

Phase 4 made GroupNorm+SiLU 4x faster and still lost to a tuned `torch.compile`
(5.57 ms against 5.13 ms per step). Phase 5 goes after everything else.

## Run it

Phase 4 must already be built; Phase 5 uses its reverse kernel and sampler.

```bash
cd CUDA_DDPM_Phase5
python3 setup.py build_ext --inplace
python3 tests/test_phase5.py
python3 benchmark.py --sweep
python3 sample.py --checkpoint ../BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt
```

## What was left

From `unet_eager_channels_last.json` (RTX 4050, batch 16), GPU time per UNet call.
Convolutions: 3359 us. Glue between them that Phase 4 did not touch:

| Work | Launches | us | Phase 5 |
|---|---|---|---|
| Convolution bias adds | 51 | 363 | added inside the next kernel |
| Residual and time-embedding adds | 35 | 187 | added inside the next kernel |
| Concat with skip connections | 11 | 167 | done by the same pass |
| Nearest upsampling | 2 | 131 | one kernel, includes bias + residual |
| Attention | 1 | 62 | small custom kernel |
| Dividing by 1.0 (`output_scale_factor`) | 19 | 48 | removed |

## The idea: pending work

A residual block normally ends with `h + bias + residual`, written to memory. The next
block reads it back to concatenate, reads it again for GroupNorm, and so on. Each kernel
does almost no arithmetic; the time goes into moving memory and launching.

In `fused_unet.py` a block returns `(a, bias, residual)`: a promise, not a result. The next
operation needs to read the data anyway, so it does the additions on the way.

## Kernels (`csrc/fused_kernels.cuh`)

- **`merge_kernel`**: `x = concat(a + bias + residual, skip)`, plus the GroupNorm sums of
  `x`, in one pass. Replaces up to 4 launches. One thread per output channel, so each
  thread decides once where its data comes from, outside the loop.
- **`stats_kernel`**: GroupNorm sums of `x + table[t]`. The time embedding depends only on
  `t`, so sin/cos and all 19 Linear layers that produce it run once at start-up. The
  convolution bias is already added into the table.
- **`apply_kernel`**: the second half of GroupNorm, plus SiLU. The table entry goes into
  the constant that is added anyway, so it costs nothing per pixel.
- **`upsample_kernel`**: `nearest_2x(a + bias + residual)`: one read, four writes.
- **`attention_kernel`**: one block per (image, head), one thread per query. Keys and values
  sit in shared memory. Only for head dimension 8 and at most 512 tokens.

Convolutions still run on cuDNN. `cudnn.benchmark` lets it time several algorithms and keep
the fastest; the benchmark tests this for the Python versions too.

**A one-channel trap.** With C = 1, NCHW and NHWC memory are the same and PyTorch assumes
NCHW, so the first convolution got layout conversions around it. `as_nhwc()` spells out the
strides to prevent that.

## A fair opponent

`torch_ops.py` implements the same five operations in plain PyTorch. `FusedUNet` runs on
either, so `torch.compile, rebuilt UNet` gets the lookup table, the removed divisions and the
folded biases too. If Phase 5 beats that row, it is because of the CUDA kernels.

## Limits

Sampling only (no backward pass). Only this UNet architecture; anything else raises an error.

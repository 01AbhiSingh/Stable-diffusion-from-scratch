# Phase 4: optimized CUDA DDPM

Phase 3 stays untouched as the "before" version. This folder is inference only:
the fused GroupNorm kernel has no backward pass.

## Run it

```bash
cd CUDA_DDPM_Phase4
unset TORCH_CUDA_ARCH_LIST          # build for the GPU in this machine
python3 setup.py build_ext --inplace

python3 tests/test_correctness.py   # must pass before you trust any timing
python3 benchmark_all.py            # every version, full reverse step
python3 benchmark_kernels.py --sweep  # GPU time of individual kernels
python3 sample.py --checkpoint ../BruteForce_DDPM/checkpoints/ddpm_mnist_epoch_15.pt
```

To include Phase 3 in the benchmarks, build it for the same Python first:

```bash
cd ../CUDA_DDPM_Phase3/CUDA_DDPM
python3 setup.py build_ext --inplace && python3 setup_groupnorm.py build_ext --inplace
```

The Phase 3 README sets `TORCH_CUDA_ARCH_LIST="12.0"` (RTX 50 series). The saved
profiler traces come from an RTX 4050, which is architecture 8.9: a 12.0-only
build cannot run there.

## Why these changes

From `profiler_results/unet_eager.json` (RTX 4050, batch 16, BF16), per UNet call:

| Work | GPU ms |
|---|---|
| Convolutions | 3.09 |
| GroupNorm + SiLU | 1.49 |
| Layout conversions (NCHW <-> NHWC) | 0.81 |
| BF16 casts | 0.70 |
| Other copies | 0.38 |
| Everything else | 1.26 |
| **GPU busy** | **7.73** |
| Wall clock, with 715 kernel launches | 18.7 |

The Phase 3 kernels are not in this table at all: `ddpm_cuda.reverse` replaces a few
tiny operations after the UNet, and `gn_silu_cuda` was never connected to the UNet.
In the trace the GPU is idle about 59% of the time, but most of that is profiler overhead:
without the profiler a step takes 9.2 ms, not 18.7.

## Files

| File | Role |
|---|---|
| `csrc/kernels.cuh` | The CUDA kernels. Read this first. |
| `csrc/launch.cu` | Grid sizes and launches |
| `csrc/bindings.cpp` | Input checks, Python bindings |
| `fast_unet.py` | Puts the fused kernel into the UNet |
| `fast_sampler.py` | Coefficient table, CUDA graph |
| `tests/` | Tests; `--cpu` runs the same kernel source without a GPU |

## Code changes, old -> new

### 1. GroupNorm + SiLU, NCHW (`gn_silu_nchw_kernel`)

**One pass for mean and variance.** Old: loop for the mean, loop for the variance,
loop to apply, so every element was read three times. New: sum `d` and `d*d` together.

```cpp
const float d = load(x + i) - pivot;
sum += d;  sum_sq += d * d;          // var = E[d^2] - E[d]^2
```

`pivot` is one element of the group. Without it, `E[x^2] - E[x]^2` subtracts two big,
nearly equal numbers when the mean is large, and the variance is mostly rounding error.

**18 barriers -> 1.** Old: a tree reduction in shared memory, 1 + 8 `__syncthreads()`
per reduction, two reductions. All 256 threads wait at each one. New: each warp of 32
adds up in registers with `__shfl_xor_sync`, then the 8 warp totals meet at one barrier.

**No 64-bit division per element.** Old: `channel = ... + i / HW` with `int64_t`. GPUs
have no divide instruction, so that is a slow software routine. New: step the channel
forward with additions, and use 32-bit indices inside a group.

**Affine merged.** `((x-mean)*inv_std)*w + b` became `(x-pivot)*scale + shift`, with
`scale` and `shift` recomputed only when the channel changes.

**No BF16 rounding between GroupNorm and SiLU.** Phase 3 rounded there to imitate a pure
BF16 model. The sampler uses autocast, which keeps that value in FP32, so now we do too.

### 2. GroupNorm + SiLU, NHWC (`gn_nhwc_*_kernel`, new)

cuDNN runs these convolutions in NHWC. With NCHW tensors PyTorch converts around them.
With `channels_last`, the conversions vanish, but in the saved trace stock GroupNorm then
adds even more copies (`unet_eager_channels_last.json`: 1.98 ms). A kernel that reads
NHWC directly removes both.

In NHWC a group is a few channels out of every pixel, so "one block per group" would use
only a small part of each cache line. Instead `blockDim.x == C`: one thread per channel,
each block walks a chunk of pixels, and neighbouring threads read neighbouring addresses.
Kernel 1 writes partial sums per chunk, kernel 2 adds them and applies. Adding stored
partials, rather than using `atomicAdd`, keeps results identical from run to run.

`chunk_pixels` trades parallelism against partial sums to add. The default is at least 32
pixels and at most 16 chunks. It was 64 at first; the sweep on an RTX 4050 showed 32 is up
to 1.6x faster at 8x8 and 16x16, because 64 gave an 8x8 image a single block, which walks
all 64 pixels one after another. `benchmark_kernels.py --sweep` measures it on your GPU.

### 3. Reverse step (`ddpm_reverse_kernel`)

- **Coefficients once, not per pixel.** Old: 4 table reads, a division and a `sqrtf` for
  every pixel, always with the same result. New: `reverse_table()` prepares
  `{c_x, c_eps, sigma}` once, and the update is `c_x*x - c_eps*eps + sigma*z`.
- **Noise generated in the kernel** (Philox + Box-Muller) instead of a separate
  `torch.randn` launch and buffer. One Philox call gives 4 numbers, so one thread does
  4 pixels. The noise differs from PyTorch's for the same seed; its distribution does not.
- **Reads BF16 `eps` directly** and updates `x` in place: no cast launch, no new buffer.
- **`t`, `seed` and the table are pointers.** See the next section.

### 4. Whole step as a CUDA graph (`fast_sampler.py`)

Normally Python launches hundreds of kernels per step. A CUDA graph records them once and
replays them with one call. The catch: arguments are frozen at capture. Phase 3 passed
`timestep` by value, so a captured step would repeat the same timestep forever. Now the
timestep lives on the GPU and the graph itself decrements it (`t.sub_(1)`), and the noise
is a pure function of `(seed, t, image, pixel)`, so each replay gets fresh noise.

### 5. UNet weights (`fast_unet.py`)

Under autocast in inference mode, FP32 weights are cast to BF16 again on every step
(most of the 190 casts per call). They are now stored in BF16 once. GroupNorm
weights stay FP32.

### 6. Forward step (`ddpm_forward_kernel`)

The image index is now `blockIdx.y`, so no thread divides `i / pixels_per_image`.

### Static check of the compiled code (RTX 40 machine code, nvcc 13.2)

| Kernel | Instructions | Barriers |
|---|---|---|
| GroupNorm BF16, Phase 3 | 1199 | 18 |
| GroupNorm BF16, Phase 4 NCHW | 558 | 1 |
| Forward, Phase 3 | 149 | 0 |
| Forward, Phase 4 | 40 | 0 |

This shows the code got simpler. It is not a speed measurement.

## Measured (RTX 4050 Laptop, PyTorch 2.13, batch 16)

First run, before the `chunk_pixels` change above:

| Version | ms/step | vs Phase 2 |
|---|---|---|
| Phase 1 | 12.89 | 0.71x |
| Phase 2 eager | 9.21 | 1.00x |
| Phase 2 `torch.compile` | 6.41 | 1.44x |
| Phase 3 | 9.14 | 1.01x |
| 4a new reverse kernel | 9.26 | 0.99x |
| 4b + fused GroupNorm+SiLU | 7.28 | 1.27x |
| 4c + channels_last, BF16 weights | 5.82 | 1.58x |
| 4d + CUDA graph (final) | 5.66 | 1.63x |
| Control: 4a + graph | 8.89 | 1.04x |

GroupNorm+SiLU GPU time per step: PyTorch 2204 us, Phase 3 850 us, Phase 4 NCHW 600 us,
Phase 4 NHWC 634 us.

The graph gives only 3-4%: the profiler trace overstated how long the GPU was idle.
`benchmark_all.py` now also times `torch.compile` with BF16 weights and channels_last, and
"vs compile" uses the faster of the two compiled rows.

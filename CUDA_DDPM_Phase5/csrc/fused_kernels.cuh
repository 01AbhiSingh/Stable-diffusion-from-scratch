// Phase 5 device code: kernels that swallow everything between the convolutions.
//
// Conventions, for all kernels here:
//   * Layout is NHWC. One thread per channel, one block per chunk of pixels,
//     blockIdx.y = image. Neighbouring threads read neighbouring addresses.
//   * T is float or bf16. Arithmetic is always FP32.
//   * Convolutions run WITHOUT bias. The bias is a per-channel constant, so the next
//     kernel adds it to a value it already holds in a register.
#pragma once
#include "kernels.cuh"  // Phase 4: bf16, load/store, silu, finish_stats

template <typename T> __device__ __forceinline__ float rounded(float v);
template <> __device__ __forceinline__ float rounded<float>(float v) { return v; }
template <> __device__ __forceinline__ float rounded<bf16>(float v) {
    bf16 b; store(&b, v); return load(&b);
}
// Stores v and returns the value memory now holds, rounding only once.
__device__ __forceinline__ float store_rounded(float* p, float v) { *p = v; return v; }
__device__ __forceinline__ float store_rounded(bf16* p, float v) {
    bf16 b; store(&b, v); *p = b; return load(&b);
}

// Adds the per-channel sums of one group and writes them to
// stats[image][chunk][group] = {sum, sum_sq}. Needs 2*C floats of shared memory.
__device__ __forceinline__ void write_group_stats(float sum, float sum_sq, float* stats,
                                                  int groups, int channels_per_group) {
    const int C = blockDim.x, channel = threadIdx.x;
    DYNAMIC_SHARED(float, shared);
    shared[channel] = sum;
    shared[C + channel] = sum_sq;
    __syncthreads();
    if (channel % channels_per_group != 0) return;
    sum = 0.0f; sum_sq = 0.0f;
    for (int c = channel; c < channel + channels_per_group; ++c) {
        sum += shared[c];
        sum_sq += shared[C + c];
    }
    float* s = stats + 2 * ((static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * groups
                            + channel / channels_per_group);
    s[0] = sum;
    s[1] = sum_sq;
}

// ------------------------------------------------------------------------- merge
//   out = concat(a + bias + residual, skip)        and, if stats != nullptr,
//   the GroupNorm partial sums of out.
// Replaces up to four PyTorch launches (bias add, residual add, concat, first half of
// GroupNorm) with one pass over memory.
template <typename T>
__global__ void merge_kernel(const T* __restrict__ a, const float* __restrict__ bias,
                             const T* __restrict__ residual,       // [.., C1] or nullptr
                             const T* __restrict__ skip, int C1,   // [.., C - C1] or nullptr
                             T* __restrict__ out, float* __restrict__ stats,
                             int groups, int channels_per_group, int hw, int chunk_pixels) {
    const int C = blockDim.x, C2 = C - C1;
    const int channel = threadIdx.x;
    const int64_t image = static_cast<int64_t>(blockIdx.y) * hw;
    a += image * C1;
    if (residual) residual += image * C1;
    if (skip) skip += image * C2;
    out += image * C;

    // Each thread owns one output channel, so where it reads from never changes.
    const bool from_a = channel < C1;
    const T* src = from_a ? a + channel : skip + (channel - C1);
    const T* res = (from_a && residual) ? residual + channel : nullptr;
    const float add = from_a ? bias[channel] : 0.0f;
    const int stride = from_a ? C1 : C2;

    // The pivot is pixel 0 of the group's first channel, AFTER merging. Every chunk
    // recomputes it, because the block that writes it may not have run yet.
    float pivot = 0.0f;
    if (stats) {
        const int g = channel - channel % channels_per_group;
        if (g < C1) pivot = load(a + g) + bias[g] + (residual ? load(residual + g) : 0.0f);
        else pivot = load(skip + (g - C1));
        pivot = rounded<T>(pivot);
    }

    const int first = blockIdx.x * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;
    float sum = 0.0f, sum_sq = 0.0f;
    for (int p = first; p < last; ++p) {
        float v = load(src + p * stride) + add;
        if (res) v += load(res + p * stride);
        v = store_rounded(out + p * C + channel, v);  // normalize exactly what we store
        const float d = v - pivot;
        sum += d;
        sum_sq += d * d;
    }
    if (stats) write_group_stats(sum, sum_sq, stats, groups, channels_per_group);
}

// -------------------------------------------------------------------------- norm
// GroupNorm partial sums of (x + add), where add = table[t][channel] holds
// "convolution bias + projected time embedding". Nothing is written back.
template <typename T>
__global__ void stats_kernel(const T* __restrict__ x, const float* __restrict__ table,
                             const int64_t* __restrict__ t, float* __restrict__ stats,
                             int groups, int channels_per_group, int hw, int chunk_pixels) {
    const int C = blockDim.x, channel = threadIdx.x;
    x += static_cast<int64_t>(blockIdx.y) * hw * C;
    const float* add = table + t[blockIdx.y] * C;
    const int g = channel - channel % channels_per_group;
    const float offset = add[channel] - (load(x + g) + add[g]);  // x + offset = value - pivot

    const int first = blockIdx.x * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;
    float sum = 0.0f, sum_sq = 0.0f;
    for (int p = first; p < last; ++p) {
        const float d = load(x + p * C + channel) + offset;
        sum += d;
        sum_sq += d * d;
    }
    write_group_stats(sum, sum_sq, stats, groups, channels_per_group);
}

// Second half of GroupNorm, for both kernels above. table/t may be nullptr (no add).
template <typename T>
__global__ void apply_kernel(const T* __restrict__ x, const float* __restrict__ table,
                             const int64_t* __restrict__ t, const float* __restrict__ stats,
                             const float* __restrict__ weight, const float* __restrict__ bias,
                             T* __restrict__ out, int groups, int channels_per_group, int hw,
                             int chunk_pixels, float eps, bool use_silu) {
    const int C = blockDim.x, channel = threadIdx.x;
    const int64_t image = static_cast<int64_t>(blockIdx.y) * hw * C;
    x += image;
    out += image;

    const int chunks = gridDim.x, group = channel / channels_per_group;
    const float* s = stats + 2 * (static_cast<int64_t>(blockIdx.y) * chunks * groups + group);
    float sum = 0.0f, sum_sq = 0.0f;
    for (int k = 0; k < chunks; ++k) {
        sum += s[2 * k * groups];
        sum_sq += s[2 * k * groups + 1];
    }
    float shifted_mean, inv_std;
    finish_stats(sum, sum_sq, 1.0f / (channels_per_group * hw), eps, shifted_mean, inv_std);

    const int g = group * channels_per_group;
    float offset = -load(x + g);
    if (table) {
        const float* add = table + t[blockIdx.y] * C;
        offset = add[channel] - (load(x + g) + add[g]);
    }
    const float scale = inv_std * weight[channel];
    const float shift = bias[channel] - shifted_mean * scale;

    const int first = blockIdx.x * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;
    for (int p = first; p < last; ++p) {
        const int i = p * C + channel;
        const float y = (load(x + i) + offset) * scale + shift;
        store(out + i, use_silu ? silu(y) : y);
    }
}

// ------------------------------------------------------------------- upsample 2x
// out = nearest_2x(a + bias + residual)
template <typename T>
__global__ void upsample_kernel(const T* __restrict__ a, const float* __restrict__ bias,
                                const T* __restrict__ residual, T* __restrict__ out,
                                int height, int width, int chunk_pixels) {
    const int C = blockDim.x, channel = threadIdx.x, hw = height * width;
    const int64_t image = static_cast<int64_t>(blockIdx.y) * hw * C;
    a += image + channel;
    if (residual) residual += image + channel;
    out += 4 * image + channel;

    const float add = bias[channel];
    const int row = 2 * width * C;                       // one output row
    const int first = blockIdx.x * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;
    int px = first % width, py = first / width;
    for (int p = first; p < last; ++p) {
        float v = load(a + p * C) + add;
        if (residual) v += load(residual + p * C);
        T* o = out + 2 * py * row + 2 * px * C;
        store(o, v); store(o + C, v); store(o + row, v); store(o + row + C, v);
        if (++px == width) { px = 0; ++py; }
    }
}

// --------------------------------------------------------------------- attention
// Self-attention for short sequences. One block per (image, head), one thread per
// query token. qkv is [B, N, 3*C]: one matrix multiply produced q, k and v together.
template <int D, typename T>
__global__ void attention_kernel(const T* __restrict__ qkv, const float* __restrict__ bias,
                                 T* __restrict__ out, int C) {
    const int N = blockDim.x, token = threadIdx.x;
    const int h = blockIdx.x * D;                        // first channel of this head
    qkv += (static_cast<int64_t>(blockIdx.y) * N + token) * 3 * C;

    DYNAMIC_SHARED(float, shared);                       // keys, then values: 2*N*D floats
    float* keys = shared;
    float* values = shared + N * D;
    float q[D];
    const float scale = rsqrtf(static_cast<float>(D));
#pragma unroll
    for (int j = 0; j < D; ++j) {
        q[j] = (load(qkv + h + j) + bias[h + j]) * scale;
        keys[token * D + j] = load(qkv + C + h + j) + bias[C + h + j];
        values[token * D + j] = load(qkv + 2 * C + h + j) + bias[2 * C + h + j];
    }
    __syncthreads();

    // Pass 1 finds the largest score, so that exp() in pass 2 cannot overflow.
    float top = -INFINITY;
    for (int n = 0; n < N; ++n) {
        float score = 0.0f;
#pragma unroll
        for (int j = 0; j < D; ++j) score += q[j] * keys[n * D + j];
        top = fmaxf(top, score);
    }
    float total = 0.0f, acc[D];
#pragma unroll
    for (int j = 0; j < D; ++j) acc[j] = 0.0f;
    for (int n = 0; n < N; ++n) {
        float score = 0.0f;
#pragma unroll
        for (int j = 0; j < D; ++j) score += q[j] * keys[n * D + j];
        const float w = expf(score - top);
        total += w;
#pragma unroll
        for (int j = 0; j < D; ++j) acc[j] += w * values[n * D + j];
    }
    out += (static_cast<int64_t>(blockIdx.y) * N + token) * C + h;
    const float inv = 1.0f / total;
#pragma unroll
    for (int j = 0; j < D; ++j) store(out + j, acc[j] * inv);
}

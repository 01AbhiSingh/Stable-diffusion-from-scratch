// Device code only: no PyTorch headers, so tests/ can also compile it for the CPU.
#pragma once
#include <cstdint>

// ---------------------------------------------------------------- BF16 <-> FP32
// BF16 is the top 16 bits of an FP32 number, so conversion is a shift.
struct bf16 { uint16_t bits; };

union FloatBits { float f; uint32_t u; };

__device__ __forceinline__ float load(const float* p)  { return *p; }
__device__ __forceinline__ float load(const bf16* p) {
    FloatBits v; v.u = static_cast<uint32_t>(p->bits) << 16; return v.f;
}
__device__ __forceinline__ void store(float* p, float x) { *p = x; }
__device__ __forceinline__ void store(bf16* p, float x) {
    if (x != x) { p->bits = 0x7FC0; return; }                  // NaN
    FloatBits v; v.f = x;
    // Round to nearest, ties to even (what PyTorch does).
    p->bits = static_cast<uint16_t>((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float silu(float z) { return z / (1.0f + expf(-z)); }

// Turn running sums of (x - pivot) and (x - pivot)^2 into the two numbers the
// apply loop needs. Subtracting a pivot first keeps mean(x^2) - mean(x)^2 from
// cancelling to garbage when the mean is large compared with the spread.
// The pivot is just one element of the group; it only has to be roughly typical.
//   (x - mean) / std * weight + bias   ==   (x - pivot) * scale + shift
//   scale = inv_std * weight,   shift = bias - shifted_mean * scale
__device__ __forceinline__ void finish_stats(float sum, float sum_sq, float inv_n, float eps,
                                             float& shifted_mean, float& inv_std) {
    shifted_mean = sum * inv_n;                                // = mean - pivot
    float var = sum_sq * inv_n - shifted_mean * shifted_mean;
    if (var < 0.0f) var = 0.0f;                                // rounding only
    inv_std = rsqrtf(var + eps);
}

// ------------------------------------------------- GroupNorm + SiLU, NCHW layout
// One block per (image, group). A group is one contiguous run of memory here.
constexpr int GN_THREADS = 256;
constexpr int GN_WARPS = GN_THREADS / 32;

template <typename T>
__global__ void gn_silu_nchw_kernel(const T* __restrict__ x,
                                    const float* __restrict__ weight,
                                    const float* __restrict__ bias,
                                    T* __restrict__ out,
                                    int groups, int channels_per_group, int hw,
                                    float eps) {
    const int tid = threadIdx.x;
    const int group = blockIdx.x % groups;
    const int n = channels_per_group * hw;                     // elements per group
    const int64_t base = static_cast<int64_t>(blockIdx.x) * n;
    x += base;
    out += base;

    // 1. Both moments in ONE pass over memory.
    const float pivot = load(x);
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < n; i += GN_THREADS) {
        const float d = load(x + i) - pivot;
        sum += d;
        sum_sq += d * d;
    }

    // 2a. Add up the 32 threads of each warp in registers (no barrier).
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum, offset);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    // 2b. Combine the 8 warp totals: a single barrier for the whole kernel.
    __shared__ float warp_sum[GN_WARPS], warp_sum_sq[GN_WARPS];
    if ((tid & 31) == 0) {
        warp_sum[tid >> 5] = sum;
        warp_sum_sq[tid >> 5] = sum_sq;
    }
    __syncthreads();
    sum = 0.0f; sum_sq = 0.0f;
    for (int w = 0; w < GN_WARPS; ++w) {
        sum += warp_sum[w];
        sum_sq += warp_sum_sq[w];
    }

    float shifted_mean, inv_std;
    finish_stats(sum, sum_sq, 1.0f / n, eps, shifted_mean, inv_std);

    // 3. Normalize + affine + SiLU.
    // Track the channel by stepping, instead of dividing by hw per element.
    int channel = group * channels_per_group + tid / hw;
    int offset_in_channel = tid % hw;
    float scale = 0.0f, shift = 0.0f;
    int loaded = -1;
    for (int i = tid; i < n; i += GN_THREADS) {
        if (channel != loaded) {
            scale = inv_std * weight[channel];
            shift = bias[channel] - shifted_mean * scale;
            loaded = channel;
        }
        store(out + i, silu((load(x + i) - pivot) * scale + shift));
        offset_in_channel += GN_THREADS;
        while (offset_in_channel >= hw) { offset_in_channel -= hw; ++channel; }
    }
}

// ------------------------------------------------- GroupNorm + SiLU, NHWC layout
// In NHWC a group is scattered (a few channels out of every pixel), so one block
// per group would waste most of each cache line. Instead: one thread per channel,
// blockDim.x == C, and each block walks a chunk of pixels. Neighbouring threads
// then read neighbouring addresses, for every pixel.
//
// Kernel 1 writes partial sums  stats[image][chunk][group] = {sum, sum_sq}.
template <typename T>
__global__ void gn_nhwc_stats_kernel(const T* __restrict__ x,
                                     float* __restrict__ stats,
                                     int groups, int channels_per_group, int hw,
                                     int chunk_pixels) {
    const int C = blockDim.x;
    const int channel = threadIdx.x;
    const int chunk = blockIdx.x;
    const int group = channel / channels_per_group;
    x += static_cast<int64_t>(blockIdx.y) * hw * C;            // this image

    const float pivot = load(x + group * channels_per_group);  // same for all chunks
    const int first = chunk * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int p = first; p < last; ++p) {
        const float d = load(x + p * C + channel) - pivot;
        sum += d;
        sum_sq += d * d;
    }

    DYNAMIC_SHARED(float, shared);                             // 2*C floats
    shared[channel] = sum;
    shared[C + channel] = sum_sq;
    __syncthreads();

    if (channel % channels_per_group == 0) {                   // one thread per group
        sum = 0.0f; sum_sq = 0.0f;
        for (int c = channel; c < channel + channels_per_group; ++c) {
            sum += shared[c];
            sum_sq += shared[C + c];
        }
        float* s = stats + 2 * ((static_cast<int64_t>(blockIdx.y) * gridDim.x + chunk)
                                * groups + group);
        s[0] = sum;
        s[1] = sum_sq;
    }
}

// Kernel 2 adds up the chunks and applies. No barrier, no shared memory.
template <typename T>
__global__ void gn_nhwc_apply_kernel(const T* __restrict__ x,
                                     const float* __restrict__ stats,
                                     const float* __restrict__ weight,
                                     const float* __restrict__ bias,
                                     T* __restrict__ out,
                                     int groups, int channels_per_group, int hw,
                                     int chunk_pixels, float eps) {
    const int C = blockDim.x;
    const int channel = threadIdx.x;
    const int group = channel / channels_per_group;
    const int64_t image = static_cast<int64_t>(blockIdx.y) * hw * C;
    x += image;
    out += image;

    const int chunks = gridDim.x;
    const float* s = stats + 2 * (static_cast<int64_t>(blockIdx.y) * chunks * groups + group);
    float sum = 0.0f, sum_sq = 0.0f;
    for (int k = 0; k < chunks; ++k) {
        sum += s[2 * k * groups];
        sum_sq += s[2 * k * groups + 1];
    }
    const float pivot = load(x + group * channels_per_group);  // same pivot as kernel 1
    float shifted_mean, inv_std;
    finish_stats(sum, sum_sq, 1.0f / (channels_per_group * hw), eps, shifted_mean, inv_std);

    // This thread only ever sees one channel, so scale/shift are loaded once.
    const float scale = inv_std * weight[channel];
    const float shift = bias[channel] - shifted_mean * scale;

    const int first = blockIdx.x * chunk_pixels;
    const int last = (first + chunk_pixels < hw) ? first + chunk_pixels : hw;
    for (int p = first; p < last; ++p) {
        const int i = p * C + channel;
        store(out + i, silu((load(x + i) - pivot) * scale + shift));
    }
}

// ----------------------------------------------- Random numbers inside the kernel
// Philox4x32-10: a pure function (counter, key) -> 4 random uint32. No state to
// store, so every thread can compute its own numbers independently.
__device__ __forceinline__ void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c[0];
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c[2];
        const uint32_t c0 = static_cast<uint32_t>(p1 >> 32) ^ c[1] ^ k0;
        const uint32_t c2 = static_cast<uint32_t>(p0 >> 32) ^ c[3] ^ k1;
        c[1] = static_cast<uint32_t>(p1);
        c[3] = static_cast<uint32_t>(p0);
        c[0] = c0;
        c[2] = c2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

// Box-Muller: 2 uniforms -> 2 independent standard normals.
__device__ __forceinline__ void box_muller(uint32_t a, uint32_t b, float& z0, float& z1) {
    const float u = (static_cast<float>(a) + 0.5f) * 2.3283064365386963e-10f;  // (0, 1]
    const float v = static_cast<float>(b) * 2.3283064365386963e-10f;
    const float r = sqrtf(-2.0f * logf(u));
    float s, c;
    sincospif(2.0f * v, &s, &c);
    z0 = r * c;
    z1 = r * s;
}

// ------------------------------------------------------------- DDPM reverse step
// x <- c_x * x - c_eps * eps + sigma * z,  in place.
// table[t] = {c_x, c_eps, sigma, unused}, prepared once in Python.
//
// t, seed and table are POINTERS on purpose. A CUDA graph freezes the arguments
// of every kernel at capture time, so anything that changes between steps has to
// be read from GPU memory.
//
// One thread handles 4 pixels because one Philox call yields 4 numbers.
constexpr int REV_THREADS = 256;

template <typename T>
__global__ void ddpm_reverse_kernel(float* x,
                                    const T* __restrict__ eps,
                                    const float* __restrict__ noise,   // or nullptr
                                    const float* __restrict__ table,
                                    const int64_t* __restrict__ t_ptr,
                                    const int64_t* __restrict__ seed_ptr,
                                    int pixels) {                      // C*H*W
    const int quad = blockIdx.x * REV_THREADS + threadIdx.x;
    const int first = quad * 4;
    if (first >= pixels) return;

    const int64_t t = t_ptr[blockIdx.y];
    const float c_x   = table[4 * t];
    const float c_eps = table[4 * t + 1];
    const float sigma = table[4 * t + 2];                              // 0 at t == 0

    float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (noise == nullptr) {
        // Counter = (position, image, timestep): never repeats within a sample.
        uint32_t c[4] = {static_cast<uint32_t>(quad), blockIdx.y,
                         static_cast<uint32_t>(t), 0u};
        const uint64_t seed = static_cast<uint64_t>(*seed_ptr);
        philox4x32_10(c, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
        box_muller(c[0], c[1], z[0], z[1]);
        box_muller(c[2], c[3], z[2], z[3]);
    }

    const int64_t base = static_cast<int64_t>(blockIdx.y) * pixels + first;
    for (int k = 0; k < 4 && first + k < pixels; ++k) {
        const int64_t i = base + k;
        const float n = noise ? noise[i] : z[k];
        x[i] = c_x * x[i] - c_eps * load(eps + i) + sigma * n;
    }
}

// ------------------------------------------------------------- DDPM forward step
// x_t = sqrt(ab[t]) * x0 + sqrt(1 - ab[t]) * eps. blockIdx.y IS the image index,
// so no thread has to divide to find out which image its pixel belongs to.
constexpr int FWD_THREADS = 256;

__global__ void ddpm_forward_kernel(const float* __restrict__ x0,
                                    const float* __restrict__ eps,
                                    const int64_t* __restrict__ t,
                                    const float* __restrict__ sqrt_ab,
                                    const float* __restrict__ sqrt_1m_ab,
                                    float* __restrict__ out,
                                    int pixels) {
    const int p = blockIdx.x * FWD_THREADS + threadIdx.x;
    if (p >= pixels) return;
    const int64_t step = t[blockIdx.y];
    const int64_t i = static_cast<int64_t>(blockIdx.y) * pixels + p;
    out[i] = sqrt_ab[step] * x0[i] + sqrt_1m_ab[step] * eps[i];
}

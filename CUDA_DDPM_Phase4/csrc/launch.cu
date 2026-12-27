// Picks grid sizes and launches the kernels on PyTorch's current stream.
#include "launch.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#define DYNAMIC_SHARED(type, name) extern __shared__ type name[]
#include "kernels.cuh"

namespace {

cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

int ceil_div(int64_t a, int64_t b) { return static_cast<int>((a + b - 1) / b); }

template <typename T> const T* in(const at::Tensor& t) {
    return static_cast<const T*>(t.const_data_ptr());
}
template <typename T> T* mut(at::Tensor& t) { return static_cast<T*>(t.mutable_data_ptr()); }

template <typename T>
void gn_nchw(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
             int groups, float eps, at::Tensor& out) {
    const int cpg = x.size(1) / groups;
    const int hw = x.size(2) * x.size(3);
    gn_silu_nchw_kernel<T><<<static_cast<unsigned>(x.size(0) * groups), GN_THREADS, 0, stream()>>>(
        in<T>(x), in<float>(w), in<float>(b), mut<T>(out), groups, cpg, hw, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void gn_nhwc(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
             int groups, float eps, int chunk_pixels, at::Tensor& out) {
    const int B = x.size(0), C = x.size(1), cpg = C / groups;
    const int hw = x.size(2) * x.size(3);
    const dim3 grid(ceil_div(hw, chunk_pixels), B);

    // Scratch from PyTorch's caching allocator: normally no cudaMalloc. Safe to
    // release on return, because its memory can only be reused by later work on
    // this same stream, which runs after both kernels.
    at::Tensor stats = at::empty({B, static_cast<int64_t>(grid.x), groups, 2},
                                 x.options().dtype(at::kFloat).memory_format(at::MemoryFormat::Contiguous));

    gn_nhwc_stats_kernel<T><<<grid, C, 2 * C * sizeof(float), stream()>>>(
        in<T>(x), mut<float>(stats), groups, cpg, hw, chunk_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    gn_nhwc_apply_kernel<T><<<grid, C, 0, stream()>>>(
        in<T>(x), in<float>(stats), in<float>(w), in<float>(b), mut<T>(out),
        groups, cpg, hw, chunk_pixels, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void reverse(at::Tensor& x, const at::Tensor& eps, const at::Tensor& noise,
             const at::Tensor& table, const at::Tensor& t, const at::Tensor& seed) {
    const int pixels = x.numel() / x.size(0);
    const dim3 grid(ceil_div(pixels, 4 * REV_THREADS), x.size(0));
    ddpm_reverse_kernel<T><<<grid, REV_THREADS, 0, stream()>>>(
        mut<float>(x), in<T>(eps), noise.defined() ? in<float>(noise) : nullptr,
        in<float>(table), in<int64_t>(t), in<int64_t>(seed), pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_gn_silu_nchw(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
                         int groups, float eps, at::Tensor& out) {
    const c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == at::kFloat) gn_nchw<float>(x, w, b, groups, eps, out);
    else gn_nchw<bf16>(x, w, b, groups, eps, out);
}

void launch_gn_silu_nhwc(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
                         int groups, float eps, int chunk_pixels, at::Tensor& out) {
    const c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == at::kFloat) gn_nhwc<float>(x, w, b, groups, eps, chunk_pixels, out);
    else gn_nhwc<bf16>(x, w, b, groups, eps, chunk_pixels, out);
}

void launch_reverse(at::Tensor& x, const at::Tensor& eps, const at::Tensor& noise,
                    const at::Tensor& table, const at::Tensor& t, const at::Tensor& seed) {
    const c10::cuda::CUDAGuard guard(x.device());
    if (eps.scalar_type() == at::kFloat) reverse<float>(x, eps, noise, table, t, seed);
    else reverse<bf16>(x, eps, noise, table, t, seed);
}

void launch_forward(const at::Tensor& x0, const at::Tensor& eps, const at::Tensor& t,
                    const at::Tensor& sqrt_ab, const at::Tensor& sqrt_1m_ab, at::Tensor& out) {
    const c10::cuda::CUDAGuard guard(x0.device());
    const int pixels = x0.numel() / x0.size(0);
    const dim3 grid(ceil_div(pixels, FWD_THREADS), x0.size(0));
    ddpm_forward_kernel<<<grid, FWD_THREADS, 0, stream()>>>(
        in<float>(x0), in<float>(eps), in<int64_t>(t), in<float>(sqrt_ab),
        in<float>(sqrt_1m_ab), mut<float>(out), pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

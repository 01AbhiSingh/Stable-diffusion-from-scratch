#include "fused_launch.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#define DYNAMIC_SHARED(type, name) extern __shared__ type name[]
#include "fused_kernels.cuh"

namespace {

constexpr int HEAD_DIM = 8;

cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
unsigned ceil_div(int64_t a, int64_t b) { return static_cast<unsigned>((a + b - 1) / b); }

template <typename T> const T* in(const at::Tensor& t) {
    return t.defined() ? static_cast<const T*>(t.const_data_ptr()) : nullptr;
}
template <typename T> T* mut(at::Tensor& t) { return static_cast<T*>(t.mutable_data_ptr()); }

at::Tensor new_stats(const at::Tensor& x, dim3 grid, int groups) {
    return at::empty({x.size(0), static_cast<int64_t>(grid.x), groups, 2},
                     at::TensorOptions().device(x.device()).dtype(at::kFloat));
}

template <typename T>
void apply(const at::Tensor& x, const at::Tensor& table, const at::Tensor& t,
           const at::Tensor& stats, const Norm& n, at::Tensor& y, dim3 grid, int C, int hw) {
    apply_kernel<T><<<grid, C, 0, stream()>>>(
        in<T>(x), in<float>(table), in<int64_t>(t), in<float>(stats), in<float>(n.weight),
        in<float>(n.bias), mut<T>(y), n.groups, C / n.groups, hw, n.chunk_pixels, n.eps, n.silu);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void merge(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
           const at::Tensor& skip, at::Tensor& x, const Norm* n, at::Tensor* y) {
    const int C = x.size(1), hw = x.size(2) * x.size(3);
    const int chunk = n ? n->chunk_pixels : 32;
    const dim3 grid(ceil_div(hw, chunk), x.size(0));
    at::Tensor stats;
    if (n) stats = new_stats(x, grid, n->groups);
    merge_kernel<T><<<grid, C, n ? 2 * C * sizeof(float) : 0, stream()>>>(
        in<T>(a), in<float>(bias), in<T>(residual), in<T>(skip), static_cast<int>(a.size(1)),
        mut<T>(x), n ? mut<float>(stats) : nullptr, n ? n->groups : 1, n ? C / n->groups : C,
        hw, chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n) apply<T>(x, {}, {}, stats, *n, *y, grid, C, hw);
}

template <typename T>
void norm(const at::Tensor& x, const at::Tensor& table, const at::Tensor& t, const Norm& n,
          at::Tensor& y) {
    const int C = x.size(1), hw = x.size(2) * x.size(3);
    const dim3 grid(ceil_div(hw, n.chunk_pixels), x.size(0));
    at::Tensor stats = new_stats(x, grid, n.groups);
    stats_kernel<T><<<grid, C, 2 * C * sizeof(float), stream()>>>(
        in<T>(x), in<float>(table), in<int64_t>(t), mut<float>(stats), n.groups, C / n.groups,
        hw, n.chunk_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    apply<T>(x, table, t, stats, n, y, grid, C, hw);
}

template <typename T>
void upsample(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
              at::Tensor& out) {
    constexpr int chunk = 16;
    const int H = a.size(2), W = a.size(3);
    const dim3 grid(ceil_div(H * W, chunk), a.size(0));
    upsample_kernel<T><<<grid, static_cast<unsigned>(a.size(1)), 0, stream()>>>(
        in<T>(a), in<float>(bias), in<T>(residual), mut<T>(out), H, W, chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void attention(const at::Tensor& qkv, const at::Tensor& bias, at::Tensor& out) {
    const int N = qkv.size(1), C = out.size(2);
    const dim3 grid(C / HEAD_DIM, qkv.size(0));
    attention_kernel<HEAD_DIM, T><<<grid, N, 2 * N * HEAD_DIM * sizeof(float), stream()>>>(
        in<T>(qkv), in<float>(bias), mut<T>(out), C);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

#define DISPATCH(fn, tensor, ...)                          \
    const c10::cuda::CUDAGuard guard((tensor).device());   \
    if ((tensor).scalar_type() == at::kFloat) fn<float>(__VA_ARGS__); \
    else fn<bf16>(__VA_ARGS__)

void launch_merge(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
                  const at::Tensor& skip, at::Tensor& x, const Norm* n, at::Tensor* y) {
    DISPATCH(merge, a, a, bias, residual, skip, x, n, y);
}
void launch_norm(const at::Tensor& x, const at::Tensor& table, const at::Tensor& t,
                 const Norm& n, at::Tensor& y) {
    DISPATCH(norm, x, x, table, t, n, y);
}
void launch_upsample(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
                     at::Tensor& out) {
    DISPATCH(upsample, a, a, bias, residual, out);
}
void launch_attention(const at::Tensor& qkv, const at::Tensor& bias, at::Tensor& out) {
    DISPATCH(attention, qkv, qkv, bias, out);
}

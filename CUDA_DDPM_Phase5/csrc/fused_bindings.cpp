#include <torch/extension.h>
#include <algorithm>
#include "fused_launch.h"

namespace {

using OptTensor = std::optional<at::Tensor>;
constexpr auto NHWC = at::MemoryFormat::ChannelsLast;

void check_image(const at::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.numel() > 0, name, " must be a nonempty CUDA [B,C,H,W]");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16,
                name, " must be float32 or bfloat16");
    TORCH_CHECK(x.is_contiguous(NHWC), name, " must be channels_last");
    TORCH_CHECK(x.size(0) <= 65535, "batch size must be <= 65535");
}

void check_vector(const at::Tensor& v, const at::Tensor& x, int64_t n, const char* name) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == at::kFloat && v.is_contiguous() &&
                v.numel() == n, name, " must be float32 with ", n, " elements on ", x.device());
}

at::Tensor check_like(const OptTensor& r, const at::Tensor& a, bool same_channels, const char* name) {
    if (!r) return {};
    check_image(*r, name);
    TORCH_CHECK(r->device() == a.device() && r->scalar_type() == a.scalar_type() &&
                r->size(0) == a.size(0) && r->size(2) == a.size(2) && r->size(3) == a.size(3) &&
                (!same_channels || r->size(1) == a.size(1)), name, " does not match a");
    return *r;
}

at::Tensor new_image(const at::Tensor& like, int64_t C, int64_t H, int64_t W) {
    return at::empty({like.size(0), C, H, W}, like.options().memory_format(NHWC));
}

Norm make_norm(const at::Tensor& x, int64_t C, const at::Tensor& weight, const at::Tensor& bias,
               int64_t groups, double eps, bool silu, int64_t chunk) {
    TORCH_CHECK(C <= 1024, "one thread per channel: C must be <= 1024");
    TORCH_CHECK(groups > 0 && C % groups == 0, "channels must be divisible by groups");
    TORCH_CHECK(eps > 0 && chunk >= 0, "bad eps or chunk_pixels");
    check_vector(weight, x, C, "weight");
    check_vector(bias, x, C, "bias");
    const int64_t hw = x.size(2) * x.size(3);
    // Measured on an RTX 4050 with benchmark_kernels.py --sweep in Phase 4.
    if (chunk == 0) chunk = (hw <= 64 && C <= 256) ? 16 : std::max<int64_t>(32, (hw + 15) / 16);
    return {weight, bias, static_cast<int>(groups), static_cast<float>(eps), silu,
            static_cast<int>(std::min(chunk, hw))};
}

at::Tensor merge(const at::Tensor& a, const at::Tensor& a_bias, const OptTensor& residual,
                 const OptTensor& skip) {
    check_image(a, "a");
    check_vector(a_bias, a, a.size(1), "a_bias");
    const auto r = check_like(residual, a, true, "residual"), s = check_like(skip, a, false, "skip");
    const int64_t C = a.size(1) + (skip ? s.size(1) : 0);
    TORCH_CHECK(C <= 1024, "one thread per channel: C must be <= 1024");
    auto x = new_image(a, C, a.size(2), a.size(3));
    launch_merge(a, a_bias, r, s, x, nullptr, nullptr);
    return x;
}

std::tuple<at::Tensor, at::Tensor> merge_norm(
    const at::Tensor& a, const at::Tensor& a_bias, const OptTensor& residual, const OptTensor& skip,
    const at::Tensor& weight, const at::Tensor& bias, int64_t groups, double eps, bool silu,
    int64_t chunk_pixels) {
    check_image(a, "a");
    check_vector(a_bias, a, a.size(1), "a_bias");
    const auto r = check_like(residual, a, true, "residual"), s = check_like(skip, a, false, "skip");
    const int64_t C = a.size(1) + (skip ? s.size(1) : 0);
    const Norm n = make_norm(a, C, weight, bias, groups, eps, silu, chunk_pixels);
    auto x = new_image(a, C, a.size(2), a.size(3)), y = at::empty_like(x);
    launch_merge(a, a_bias, r, s, x, &n, &y);
    return {x, y};
}

at::Tensor norm(const at::Tensor& x, const at::Tensor& table, const at::Tensor& t,
                const at::Tensor& weight, const at::Tensor& bias, int64_t groups, double eps,
                bool silu, int64_t chunk_pixels) {
    check_image(x, "x");
    const int64_t C = x.size(1);
    TORCH_CHECK(table.dim() == 2 && table.size(1) == C, "table must be [T,C]");
    check_vector(table, x, table.numel(), "table");
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kLong && t.dim() == 1 &&
                t.size(0) == x.size(0) && t.is_contiguous(), "t must be int64 [B] on the GPU");
    const Norm n = make_norm(x, C, weight, bias, groups, eps, silu, chunk_pixels);
    auto y = at::empty_like(x);
    launch_norm(x, table, t, n, y);
    return y;
}

at::Tensor upsample2x(const at::Tensor& a, const at::Tensor& a_bias, const OptTensor& residual) {
    check_image(a, "a");
    check_vector(a_bias, a, a.size(1), "a_bias");
    TORCH_CHECK(a.size(1) <= 1024, "one thread per channel: C must be <= 1024");
    const auto r = check_like(residual, a, true, "residual");
    auto out = new_image(a, a.size(1), 2 * a.size(2), 2 * a.size(3));
    launch_upsample(a, a_bias, r, out);
    return out;
}

at::Tensor attention(const at::Tensor& qkv, const at::Tensor& bias, int64_t heads) {
    TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 3 && qkv.numel() > 0 && qkv.is_contiguous(),
                "qkv must be a contiguous CUDA [B,N,3C]");
    TORCH_CHECK(qkv.scalar_type() == at::kFloat || qkv.scalar_type() == at::kBFloat16, "bad qkv dtype");
    const int64_t N = qkv.size(1), C = qkv.size(2) / 3;
    TORCH_CHECK(qkv.size(2) == 3 * C && C == 8 * heads, "only head dimension 8 is compiled in");
    TORCH_CHECK(N <= 512, "keys and values must fit in shared memory: N <= 512");
    TORCH_CHECK(qkv.size(0) <= 65535, "batch size must be <= 65535");
    check_vector(bias, qkv, 3 * C, "bias");
    auto out = at::empty({qkv.size(0), N, C}, qkv.options());
    launch_attention(qkv, bias, out);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("merge", &merge, "concat(a + a_bias + residual, skip)");
    m.def("merge_norm", &merge_norm, "x = merge(...); returns (x, act(GroupNorm(x)))");
    m.def("norm", &norm, "act(GroupNorm(x + table[t]))");
    m.def("upsample2x", &upsample2x, "nearest_2x(a + a_bias + residual)");
    m.def("attention", &attention, "softmax(q k^T / sqrt(8)) v for qkv + bias");
}

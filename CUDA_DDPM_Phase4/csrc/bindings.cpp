// Input checks and Python bindings. No CUDA syntax here.
#include <torch/extension.h>
#include <limits>
#include "launch.h"

namespace {

constexpr int64_t MAX_GRID_Y = 65535;  // hardware limit on gridDim.y (= batch size)

void check(const at::Tensor& t, const at::Tensor& like, at::ScalarType dtype, const char* name) {
    TORCH_CHECK(t.device() == like.device(), name, " must be on ", like.device());
    TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, ", got ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_image(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.dim() == 4 && t.numel() > 0, name, " must be a nonempty CUDA [B,C,H,W]");
    TORCH_CHECK(t.size(0) <= MAX_GRID_Y, "batch size must be <= ", MAX_GRID_Y);
    TORCH_CHECK(t.numel() / t.size(0) < std::numeric_limits<int>::max() / 2, name, " images are too large");
}

bool is_float_or_bf16(const at::Tensor& t) {
    return t.scalar_type() == at::kFloat || t.scalar_type() == at::kBFloat16;
}

at::Tensor gn_silu(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                   int64_t groups, double eps, int64_t chunk_pixels) {
    check_image(x, "x");
    TORCH_CHECK(is_float_or_bf16(x), "x must be float32 or bfloat16");
    const int64_t C = x.size(1), hw = x.size(2) * x.size(3);
    TORCH_CHECK(groups > 0 && C % groups == 0, "channels must be divisible by groups");
    TORCH_CHECK(eps > 0, "eps must be positive");
    TORCH_CHECK(chunk_pixels >= 0, "chunk_pixels must be >= 0 (0 = automatic)");
    TORCH_CHECK(weight.numel() == C && bias.numel() == C, "weight and bias must have C elements");
    check(weight, x, at::kFloat, "weight");
    check(bias, x, at::kFloat, "bias");

    // Same layout in, same layout out.
    if (x.is_contiguous()) {
        TORCH_CHECK(x.size(0) * groups <= std::numeric_limits<int>::max(), "batch * groups too large");
        auto out = at::empty_like(x);
        launch_gn_silu_nchw(x, weight, bias, groups, eps, out);
        return out;
    }
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "x must be contiguous in NCHW or channels_last layout");
    TORCH_CHECK(C <= 1024, "channels_last path uses one thread per channel, so C must be <= 1024");
    if (chunk_pixels == 0) chunk_pixels = std::max<int64_t>(32, (hw + 15) / 16);  // <= 16 chunks
    auto out = at::empty_like(x);
    launch_gn_silu_nhwc(x, weight, bias, groups, eps, std::min(chunk_pixels, hw), out);
    return out;
}

void reverse_(at::Tensor x, const at::Tensor& eps, const at::Tensor& table, const at::Tensor& t,
              const at::Tensor& seed, const std::optional<at::Tensor>& noise) {
    check_image(x, "x");
    check(x, x, at::kFloat, "x");
    TORCH_CHECK(is_float_or_bf16(eps), "eps must be float32 or bfloat16");
    check(eps, x, eps.scalar_type(), "eps");
    TORCH_CHECK(eps.sizes() == x.sizes(), "eps must match x");
    check(table, x, at::kFloat, "table");
    TORCH_CHECK(table.dim() == 2 && table.size(1) == 4, "table must be [T,4]");
    check(t, x, at::kLong, "t");
    TORCH_CHECK(t.dim() == 1 && t.size(0) == x.size(0), "t must be [B]");
    check(seed, x, at::kLong, "seed");
    TORCH_CHECK(seed.numel() == 1, "seed must have one element");
    at::Tensor z;
    if (noise) {
        z = *noise;
        check(z, x, at::kFloat, "noise");
        TORCH_CHECK(z.sizes() == x.sizes(), "noise must match x");
    }
    launch_reverse(x, eps, z, table, t, seed);
}

at::Tensor forward(const at::Tensor& x0, const at::Tensor& eps, const at::Tensor& t,
                   const at::Tensor& sqrt_ab, const at::Tensor& sqrt_1m_ab) {
    check_image(x0, "x0");
    check(x0, x0, at::kFloat, "x0");
    check(eps, x0, at::kFloat, "eps");
    TORCH_CHECK(eps.sizes() == x0.sizes(), "eps must match x0");
    check(t, x0, at::kLong, "t");
    TORCH_CHECK(t.dim() == 1 && t.size(0) == x0.size(0), "t must be [B]");
    check(sqrt_ab, x0, at::kFloat, "sqrt_alpha_bar");
    check(sqrt_1m_ab, x0, at::kFloat, "sqrt_one_minus_alpha_bar");
    TORCH_CHECK(sqrt_ab.numel() == sqrt_1m_ab.numel(), "schedule arrays must have equal length");
    auto out = at::empty_like(x0);
    launch_forward(x0, eps, t, sqrt_ab, sqrt_1m_ab, out);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gn_silu", &gn_silu, "SiLU(GroupNorm(x)); NCHW or channels_last, FP32 or BF16",
          py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("groups"),
          py::arg("eps") = 1e-5, py::arg("chunk_pixels") = 0);
    m.def("reverse_", &reverse_, "One DDPM reverse step, in place. Values in t must be in [0, T).",
          py::arg("x"), py::arg("eps"), py::arg("table"), py::arg("t"), py::arg("seed"),
          py::arg("noise") = py::none());
    m.def("forward", &forward, "q(x_t | x_0). Values in t must be in [0, T).",
          py::arg("x0"), py::arg("eps"), py::arg("t"), py::arg("sqrt_alpha_bar"),
          py::arg("sqrt_one_minus_alpha_bar"));
}

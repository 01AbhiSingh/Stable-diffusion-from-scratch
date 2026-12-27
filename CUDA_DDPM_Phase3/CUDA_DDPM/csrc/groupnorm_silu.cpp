
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

// Defined in groupnorm_silu_kernel.cu
void groupnorm_silu_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    int64_t groups,
    float eps,
    at::Tensor& output
);

at::Tensor forward(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    int64_t groups,
    double eps
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.dim() == 4, "x must be [B,C,H,W]");
    TORCH_CHECK(x.numel() > 0, "x cannot be empty");
    TORCH_CHECK(x.is_contiguous(),
                "Only contiguous NCHW supported");

    TORCH_CHECK(
        x.scalar_type() == at::kFloat ||
        x.scalar_type() == at::kBFloat16,
        "Input must be FP32 or BF16"
    );

    const int64_t C = x.size(1);

    TORCH_CHECK(groups > 0 && groups <= C,
                "Invalid number of groups");
    TORCH_CHECK(C % groups == 0,
                "Channels must be divisible by groups");
    TORCH_CHECK(eps > 0, "eps must be positive");

    for (const auto& p : {weight, bias}) {
        TORCH_CHECK(p.is_cuda(), "Parameters must be CUDA");
        TORCH_CHECK(p.device() == x.device(),
                    "Parameters must be on same GPU");
        TORCH_CHECK(p.scalar_type() == at::kFloat,
                    "Parameters must be FP32");
        TORCH_CHECK(p.dim() == 1 && p.numel() == C,
                    "Parameters must have shape [C]");
        TORCH_CHECK(p.is_contiguous(),
                    "Parameters must be contiguous");
    }

    c10::cuda::CUDAGuard guard(x.device());

    auto output = at::empty_like(x);

    groupnorm_silu_cuda(
        x, weight, bias,
        groups, static_cast<float>(eps), output
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "forward",
        &forward,
        "Fused GroupNorm + SiLU forward (CUDA)"
    );
}

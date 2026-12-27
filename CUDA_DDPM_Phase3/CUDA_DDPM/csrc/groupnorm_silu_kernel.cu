
#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr int THREADS = 256;

template <typename scalar_t>
__global__ void fused_groupnorm_silu_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    scalar_t* __restrict__ output,
    int64_t C,
    int64_t HW,
    int groups,
    float eps
) {
    const int tid = threadIdx.x;

    // Each block processes one (batch, group).
    const int batch = blockIdx.x / groups;
    const int group = blockIdx.x % groups;

    const int64_t channels_per_group = C / groups;
    const int64_t group_elements = channels_per_group * HW;

    const int64_t base =
        (int64_t)batch * C * HW +
        (int64_t)group * group_elements;

    __shared__ float shared[THREADS];

    // ========================================================
    // 1. CALCULATE GROUP MEAN
    // ========================================================

    float local_sum = 0.0f;

    for (int64_t i = tid;
         i < group_elements;
         i += THREADS) {

        local_sum += static_cast<float>(x[base + i]);
    }

    shared[tid] = local_sum;
    __syncthreads();

    // Shared-memory tree reduction
    for (int stride = THREADS / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    const float mean = shared[0] / group_elements;

    // ========================================================
    // 2. CALCULATE GROUP VARIANCE
    // ========================================================

    float local_var = 0.0f;

    for (int64_t i = tid;
         i < group_elements;
         i += THREADS) {

        const float value =
            static_cast<float>(x[base + i]);

        const float diff = value - mean;

        local_var += diff * diff;
    }

    shared[tid] = local_var;
    __syncthreads();

    for (int stride = THREADS / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    const float variance = shared[0] / group_elements;
    const float inv_std = rsqrtf(variance + eps);

    // ========================================================
    // 3. NORMALIZE + AFFINE + SILU
    // ========================================================

    for (int64_t i = tid;
         i < group_elements;
         i += THREADS) {

        const int64_t channel =
            (int64_t)group * channels_per_group +
            i / HW;

        const float value =
            static_cast<float>(x[base + i]);

        // Group normalization
        float normalized = (value - mean) * inv_std;

        // Per-channel affine transform
        normalized =
            normalized * weight[channel] +
            bias[channel];

        // Preserve the intermediate output dtype of
        // an unfused GroupNorm -> SiLU sequence.
        const scalar_t rounded =
            static_cast<scalar_t>(normalized);

        const float z = static_cast<float>(rounded);

        // SiLU(z) = z / (1 + exp(-z))
        const float activated =
            z / (1.0f + expf(-z));

        output[base + i] =
            static_cast<scalar_t>(activated);
    }
}

void groupnorm_silu_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    int64_t groups,
    float eps,
    at::Tensor& output
) {
    const int64_t B = x.size(0);
    const int64_t C = x.size(1);
    const int64_t HW = x.size(2) * x.size(3);

    const int blocks = static_cast<int>(B * groups);

    const auto stream =
        at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND(
        at::ScalarType::BFloat16,
        x.scalar_type(),
        "groupnorm_silu_cuda",
        [&] {
            fused_groupnorm_silu_kernel<scalar_t>
                <<<blocks, THREADS, 0, stream>>>(
                    x.data_ptr<scalar_t>(),
                    weight.data_ptr<float>(),
                    bias.data_ptr<float>(),
                    output.data_ptr<scalar_t>(),
                    C,
                    HW,
                    static_cast<int>(groups),
                    eps
                );
        }
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

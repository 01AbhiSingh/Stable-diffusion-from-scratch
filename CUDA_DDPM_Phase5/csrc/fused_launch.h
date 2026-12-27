#pragma once
#include <ATen/ATen.h>

struct Norm {            // everything GroupNorm needs besides its input
    at::Tensor weight, bias;
    int groups;
    float eps;
    bool silu;
    int chunk_pixels;
};

// Undefined tensors mean "not present".
void launch_merge(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
                  const at::Tensor& skip, at::Tensor& x, const Norm* norm, at::Tensor* y);
void launch_norm(const at::Tensor& x, const at::Tensor& table, const at::Tensor& t,
                 const Norm& norm, at::Tensor& y);
void launch_upsample(const at::Tensor& a, const at::Tensor& bias, const at::Tensor& residual,
                     at::Tensor& out);
void launch_attention(const at::Tensor& qkv, const at::Tensor& bias, at::Tensor& out);

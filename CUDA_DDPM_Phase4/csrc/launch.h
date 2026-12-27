#pragma once
#include <ATen/ATen.h>

void launch_gn_silu_nchw(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                         int groups, float eps, at::Tensor& out);
void launch_gn_silu_nhwc(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                         int groups, float eps, int chunk_pixels, at::Tensor& out);
void launch_reverse(at::Tensor& x, const at::Tensor& eps, const at::Tensor& noise,
                    const at::Tensor& table, const at::Tensor& t, const at::Tensor& seed);
void launch_forward(const at::Tensor& x0, const at::Tensor& eps, const at::Tensor& t,
                    const at::Tensor& sqrt_ab, const at::Tensor& sqrt_1m_ab, at::Tensor& out);


import torch
import torch.nn.functional as F
import gn_silu_cuda


def reference(x, weight, bias, groups, eps=1e-5):
    return F.silu(
        F.group_norm(x, groups, weight, bias, eps)
    )


def test_case(shape, groups, dtype):
    B, C, H, W = shape

    x = torch.randn(shape, device="cuda", dtype=dtype)

    weight = (
        1.0 + 0.1 * torch.randn(C, device="cuda")
    ).float()

    bias = (
        0.1 * torch.randn(C, device="cuda")
    ).float()

    # Use identical affine parameter values in both implementations.
    # BF16 reference requires BF16 weight and bias.
    # Custom CUDA expects FP32 weight and bias.

    weight = weight.to(dtype).float()
    bias = bias.to(dtype).float()

    expected = reference(
        x,
        weight.to(dtype),
        bias.to(dtype),
        groups
    )

    actual = gn_silu_cuda.forward(
        x,
        weight,
        bias,
        groups,
        1e-5
    )

    torch.cuda.synchronize()

    error = (expected.float() - actual.float()).abs()

    # BF16 allows larger rounding differences than FP32.
    if dtype == torch.float32:
        atol, rtol = 1e-5, 1e-4
    else:
        atol, rtol = 0.03125, 0.02

    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol
    )

    print(
        f"PASS shape={shape} groups={groups} "
        f"dtype={dtype} "
        f"max={error.max().item():.8f} "
        f"mean={error.mean().item():.8f}"
    )


def benchmark(fn, warmup=30, repeats=200):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()

        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(repeats):
            fn()

        end.record()
        end.synchronize()

    return start.elapsed_time(end) * 1000 / repeats


def main():
    assert torch.cuda.is_available()

    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))

    cases = [
        ((16, 64, 32, 32), 32),
        ((16, 128, 16, 16), 32),
        ((16, 256, 8, 8), 32),
        ((2, 64, 7, 9), 16),
        ((2, 64, 7, 9), 1),
    ]

    print("\n========== CORRECTNESS ==========")

    for dtype in (torch.float32, torch.bfloat16):
        for shape, groups in cases:
            test_case(shape, groups, dtype)

    print("\n========== INITIAL BENCHMARK ==========")

    for dtype in (torch.float32, torch.bfloat16):

        B, C, H, W = 16, 64, 32, 32
        groups = 32

        x = torch.randn(
            B, C, H, W, device="cuda", dtype=dtype
        )

        weight = torch.ones(C, device="cuda")
        bias = torch.zeros(C, device="cuda")

        # Prepare matching PyTorch parameter dtypes
        # outside the timed function.
        pytorch_weight = weight.to(dtype)
        pytorch_bias = bias.to(dtype)

        def pytorch_fn():
            return reference(
                x,
                pytorch_weight,
                pytorch_bias,
                groups
            )

        def cuda_fn():
            return gn_silu_cuda.forward(
                x, weight, bias, groups, 1e-5
            )
        compiled_reference = torch.compile(
            reference,
            mode="reduce-overhead"
        )

        def compiled_fn():
            return compiled_reference(
                x,
                pytorch_weight,
                pytorch_bias,
                groups
            )

        pytorch_us = benchmark(pytorch_fn)
        cuda_us = benchmark(cuda_fn)
        compiled_us = benchmark(compiled_fn)

        print(f"PyTorch compiled: {compiled_us:.3f} us")
        print(f"CUDA vs compiled: {compiled_us / cuda_us:.3f}x")
        print(f"\nDtype: {dtype}")
        print(f"PyTorch eager: {pytorch_us:.3f} us")
        print(f"Custom CUDA:   {cuda_us:.3f} us")
        print(f"Speedup:       {pytorch_us / cuda_us:.3f}x")


if __name__ == "__main__":
    main()

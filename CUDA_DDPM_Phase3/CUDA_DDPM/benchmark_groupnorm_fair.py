
import statistics
import torch
import torch.nn.functional as F

import gn_silu_cuda


def reference(x, weight, bias, groups, eps=1e-5):
    return F.silu(
        F.group_norm(x, groups, weight, bias, eps)
    )


def capture_graph(fn):
    # Complete warmup before CUDA Graph capture.
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        with torch.inference_mode():
            for _ in range(30):
                fn()

    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.inference_mode():
        with torch.cuda.graph(graph):
            static_output = fn()

    graph.replay()
    torch.cuda.synchronize()

    # Keep the captured output alive.
    return graph, static_output


def benchmark_graph(graph, repeats=500, trials=7):
    results = []

    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        start.record()

        for _ in range(repeats):
            graph.replay()

        end.record()
        end.synchronize()

        us = start.elapsed_time(end) * 1000.0 / repeats
        results.append(us)

    return statistics.median(results)


def run_case(shape, groups, dtype):
    _, C, _, _ = shape

    x = torch.randn(shape, device="cuda", dtype=dtype)

    weight = 1.0 + 0.1 * torch.randn(C, device="cuda")
    bias = 0.1 * torch.randn(C, device="cuda")

    # Match values while respecting each operator's dtype contract.
    weight_cuda = weight.to(dtype).float()
    bias_cuda = bias.to(dtype).float()

    weight_pt = weight_cuda.to(dtype)
    bias_pt = bias_cuda.to(dtype)

    def eager_fn():
        return reference(x, weight_pt, bias_pt, groups)

    compiled_reference = torch.compile(
        reference,
        mode="default",
        fullgraph=True
    )

    def compiled_fn():
        return compiled_reference(
            x, weight_pt, bias_pt, groups
        )

    def cuda_fn():
        return gn_silu_cuda.forward(
            x, weight_cuda, bias_cuda, groups, 1e-5
        )

    functions = {
        "PyTorch eager": eager_fn,
        "TorchInductor": compiled_fn,
        "Custom CUDA": cuda_fn,
    }

    # Force compilation before measurements.
    with torch.inference_mode():
        expected = eager_fn()

        for name, fn in functions.items():
            actual = fn()

            atol = 1e-5 if dtype == torch.float32 else 0.03125
            rtol = 1e-4 if dtype == torch.float32 else 0.02

            torch.testing.assert_close(
                actual, expected, atol=atol, rtol=rtol
            )

    torch.cuda.synchronize()

    print(f"\nShape={shape}, groups={groups}, dtype={dtype}")

    results = {}

    for name, fn in functions.items():
        graph, output = capture_graph(fn)
        latency = benchmark_graph(graph)

        # Keep graph and output alive through benchmarking.
        results[name] = latency

        print(f"  {name:16s}: {latency:.3f} us")

    print(
        "  CUDA / Inductor speedup: "
        f"{results['TorchInductor'] / results['Custom CUDA']:.3f}x"
    )


def main():
    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    shapes = [
        ((16, 64, 32, 32), 32),
        ((16, 128, 16, 16), 32),
        ((16, 256, 8, 8), 32),
    ]

    for dtype in (torch.float32, torch.bfloat16):
        for shape, groups in shapes:
            run_case(shape, groups, dtype)


if __name__ == "__main__":
    main()

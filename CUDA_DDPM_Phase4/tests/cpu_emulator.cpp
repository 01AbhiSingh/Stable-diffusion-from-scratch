// Runs csrc/kernels.cuh on the CPU, so the kernel LOGIC can be tested without a GPU.
// It says nothing about speed.
//
// Every CUDA thread becomes a coroutine. All threads of a block run until each one
// reaches the same sync point, then all continue: the behaviour of __syncthreads().
// A block whose threads disagree about the next sync point aborts (on a GPU: a hang).
#include <ucontext.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

struct dim3 { unsigned x = 1, y = 1, z = 1; };
static dim3 blockIdx, gridDim, blockDim, threadIdx;

namespace emu {
constexpr int STACK = 64 * 1024, MAX_THREADS = 1024;
struct Fiber { ucontext_t ctx; bool done; int sync_id; };
static std::vector<Fiber> fibers(MAX_THREADS);
static std::vector<char> stacks(static_cast<size_t>(STACK) * MAX_THREADS);
static std::vector<char> dynamic_shared;
static ucontext_t scheduler;
static int current;
static const std::function<void()>* body;
static float exchange[MAX_THREADS];

static void entry() { (*body)(); fibers[current].done = true; }

static void yield(int id) {
    const int me = current;
    fibers[me].sync_id = id;
    swapcontext(&fibers[me].ctx, &scheduler);
}

static void launch(dim3 grid, int threads, size_t shared_bytes, const std::function<void()>& f) {
    gridDim = grid; blockDim = dim3{static_cast<unsigned>(threads)}; body = &f;
    dynamic_shared.assign(shared_bytes, 0x7f);
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x) {
        for (int i = 0; i < threads; ++i) {
            Fiber& fb = fibers[i];
            getcontext(&fb.ctx);
            fb.ctx.uc_stack.ss_sp = &stacks[static_cast<size_t>(STACK) * i];
            fb.ctx.uc_stack.ss_size = STACK;
            fb.ctx.uc_link = &scheduler;
            fb.done = false;
            makecontext(&fb.ctx, entry, 0);
        }
        for (;;) {
            int done = 0;
            for (int i = 0; i < threads; ++i) {
                current = i; threadIdx.x = i;
                fibers[i].sync_id = -1;
                swapcontext(&scheduler, &fibers[i].ctx);
                done += fibers[i].done;
            }
            if (done == threads) break;
            for (int i = 0; i < threads; ++i)
                if (fibers[i].done || fibers[i].sync_id != fibers[0].sync_id) {
                    std::fprintf(stderr, "threads diverged at a barrier\n"); std::abort();
                }
        }
    }
}

static float shuffle_xor(float v, int offset, int id) {
    exchange[threadIdx.x] = v;
    yield(id);
    const float r = exchange[threadIdx.x ^ offset];
    yield(id + 1);
    return r;
}
}  // namespace emu

#define __device__
#define __global__ static
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define DYNAMIC_SHARED(type, name) type* name = reinterpret_cast<type*>(emu::dynamic_shared.data())
#define __syncthreads() emu::yield(__LINE__ * 4)
#define __shfl_xor_sync(mask, v, offset) emu::shuffle_xor(v, offset, __LINE__ * 4 + 1)
static float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static void sincospif(float x, float* s, float* c) {
    *s = static_cast<float>(std::sin(M_PI * x)); *c = static_cast<float>(std::cos(M_PI * x));
}
#include "../csrc/kernels.cuh"

static unsigned ceil_div(int64_t a, int64_t b) { return static_cast<unsigned>((a + b - 1) / b); }

template <typename T>
static void gn(const void* x, const float* w, const float* b, void* out, int B, int C, int hw,
               int groups, float eps, int chunk) {
    const T* in = static_cast<const T*>(x); T* o = static_cast<T*>(out);
    const int cpg = C / groups;
    if (chunk == 0) {
        emu::launch({static_cast<unsigned>(B * groups)}, GN_THREADS, 0, [&] {
            gn_silu_nchw_kernel<T>(in, w, b, o, groups, cpg, hw, eps); });
        return;
    }
    const dim3 grid{ceil_div(hw, chunk), static_cast<unsigned>(B)};
    std::vector<float> stats(2ull * B * grid.x * groups, NAN);
    emu::launch(grid, C, 2 * C * sizeof(float), [&] {
        gn_nhwc_stats_kernel<T>(in, stats.data(), groups, cpg, hw, chunk); });
    emu::launch(grid, C, 0, [&] {
        gn_nhwc_apply_kernel<T>(in, stats.data(), w, b, o, groups, cpg, hw, chunk, eps); });
}

extern "C" {
void emu_gn(int is_bf16, const void* x, const float* w, const float* b, void* out, int B, int C,
            int hw, int groups, float eps, int chunk) {
    (is_bf16 ? gn<bf16> : gn<float>)(x, w, b, out, B, C, hw, groups, eps, chunk);
}
void emu_reverse(int is_bf16, float* x, const void* eps, const float* noise, const float* table,
                 const int64_t* t, const int64_t* seed, int B, int pixels) {
    const dim3 grid{ceil_div(pixels, 4 * REV_THREADS), static_cast<unsigned>(B)};
    emu::launch(grid, REV_THREADS, 0, [&] {
        if (is_bf16) ddpm_reverse_kernel<bf16>(x, static_cast<const bf16*>(eps), noise, table, t, seed, pixels);
        else ddpm_reverse_kernel<float>(x, static_cast<const float*>(eps), noise, table, t, seed, pixels); });
}
void emu_forward(const float* x0, const float* eps, const int64_t* t, const float* a, const float* b,
                 float* out, int B, int pixels) {
    emu::launch({ceil_div(pixels, FWD_THREADS), static_cast<unsigned>(B)}, FWD_THREADS, 0, [&] {
        ddpm_forward_kernel(x0, eps, t, a, b, out, pixels); });
}
void emu_philox(uint32_t* c, uint32_t k0, uint32_t k1) { philox4x32_10(c, k0, k1); }
void emu_bf16_round(const float* x, uint16_t* out, int n) {
    for (int i = 0; i < n; ++i) store(reinterpret_cast<bf16*>(out + i), x[i]);
}
}

// Phase 5 kernels on the Phase 4 CPU emulator. Tests logic, not speed.
#include "../../CUDA_DDPM_Phase4/tests/cpu_emulator.cpp"
#include "../csrc/fused_kernels.cuh"

struct NormArgs { const float *w, *b; int groups; float eps; int silu, chunk; };

template <typename T>
static void merge_t(const void* a, const float* bias, const void* r, const void* s, int B, int C1,
                    int C, int hw, void* x, const NormArgs* n, void* y) {
    const int chunk = n ? n->chunk : 32;
    const dim3 grid{ceil_div(hw, chunk), static_cast<unsigned>(B)};
    std::vector<float> stats(n ? 2ull * B * grid.x * n->groups : 0, NAN);
    emu::launch(grid, C, 2 * C * sizeof(float), [&] {
        merge_kernel<T>((const T*)a, bias, (const T*)r, (const T*)s, C1, (T*)x,
                        n ? stats.data() : nullptr, n ? n->groups : 1, n ? C / n->groups : C, hw, chunk); });
    if (n) emu::launch(grid, C, 0, [&] {
        apply_kernel<T>((const T*)x, nullptr, nullptr, stats.data(), n->w, n->b, (T*)y, n->groups,
                        C / n->groups, hw, chunk, n->eps, n->silu); });
}
template <typename T>
static void norm_t(const void* x, const float* table, const int64_t* t, int B, int C, int hw,
                   const NormArgs* n, void* y) {
    const dim3 grid{ceil_div(hw, n->chunk), static_cast<unsigned>(B)};
    std::vector<float> stats(2ull * B * grid.x * n->groups, NAN);
    emu::launch(grid, C, 2 * C * sizeof(float), [&] {
        stats_kernel<T>((const T*)x, table, t, stats.data(), n->groups, C / n->groups, hw, n->chunk); });
    emu::launch(grid, C, 0, [&] {
        apply_kernel<T>((const T*)x, table, t, stats.data(), n->w, n->b, (T*)y, n->groups,
                        C / n->groups, hw, n->chunk, n->eps, n->silu); });
}
template <typename T>
static void upsample_t(const void* a, const float* bias, const void* r, int B, int C, int H, int W, void* out) {
    emu::launch({ceil_div(H * W, 16), static_cast<unsigned>(B)}, C, 0, [&] {
        upsample_kernel<T>((const T*)a, bias, (const T*)r, (T*)out, H, W, 16); });
}
template <typename T>
static void attention_t(const void* qkv, const float* bias, int B, int N, int C, void* out) {
    emu::launch({static_cast<unsigned>(C / 8), static_cast<unsigned>(B)}, N, 2 * N * 8 * sizeof(float), [&] {
        attention_kernel<8, T>((const T*)qkv, bias, (T*)out, C); });
}
#define PICK(fn, ...) (is_bf16 ? fn<bf16> : fn<float>)(__VA_ARGS__)
extern "C" {
void p5_merge(int is_bf16, const void* a, const float* bias, const void* r, const void* s, int B, int C1,
              int C, int hw, void* x, const NormArgs* n, void* y) { PICK(merge_t, a, bias, r, s, B, C1, C, hw, x, n, y); }
void p5_norm(int is_bf16, const void* x, const float* table, const int64_t* t, int B, int C, int hw,
             const NormArgs* n, void* y) { PICK(norm_t, x, table, t, B, C, hw, n, y); }
void p5_upsample(int is_bf16, const void* a, const float* bias, const void* r, int B, int C, int H, int W,
                 void* out) { PICK(upsample_t, a, bias, r, B, C, H, W, out); }
void p5_attention(int is_bf16, const void* qkv, const float* bias, int B, int N, int C, void* out) {
    PICK(attention_t, qkv, bias, B, N, C, out); }
}

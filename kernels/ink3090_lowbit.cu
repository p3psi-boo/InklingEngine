#include "common.cuh"
#include <cooperative_groups.h>

namespace ink3090 {

struct Q4 {
    static constexpr int groups_per_scale = 1;
    const uint4* quant;
    const __half* scales;
};

struct Q3 {
    static constexpr int groups_per_scale = 2;
    const uint32_t* quant;
    const __half* scales;
    const float* expert_scales;
};

struct Q8 {
    const int8_t* quant;
    const float* scales;
};

struct Q8Out {
    int8_t* quant;
    float* scales;
};

struct Dot4 {
    uint4 code;

    __device__ __forceinline__ uint32_t word(int i) const {
        const uint32_t packed = i & 2 ? (i & 1 ? code.w : code.z) : (i & 1 ? code.y : code.x);
        const uint32_t x = (packed >> ((i & 4) ? 4 : 0)) & 0x0f0f0f0fu;
        return x | ((x & 0x08080808u) * 30u);
    }
};

struct Dot3 {
    uint32_t p0, p1, p2;

    __device__ __forceinline__ uint32_t word(int i) const {
        const uint32_t x = ((p0 >> i) & 0x01010101u) |
                           ((p1 >> i) & 0x01010101u) << 1 |
                           ((p2 >> i) & 0x01010101u) << 2;
        return x | ((x & 0x04040404u) * 62u);
    }
};

__device__ __forceinline__ Dot4 load(Q4 w, size_t row, int g, int groups) {
    return {__ldcs(w.quant + row * groups + g)};
}

__device__ __forceinline__ Dot3 load(Q3 w, size_t row, int g, int groups) {
    const uint32_t* p = w.quant + row * (3 * groups) + g;
    return {__ldcs(p), __ldcs(p + groups), __ldcs(p + 2 * groups)};
}

template<class Dot>
__device__ __forceinline__ void unpack_group(Dot q, int8_t* dst) {
    uint4* v = reinterpret_cast<uint4*>(dst);
    v[0] = make_uint4(q.word(0), q.word(1), q.word(2), q.word(3));
    v[1] = make_uint4(q.word(4), q.word(5), q.word(6), q.word(7));
}

__device__ __forceinline__ float weight_scale(Q4 w, size_t row, int g, int groups) {
    return __half2float(__ldcs(w.scales + row * groups + g));
}

__device__ __forceinline__ float weight_scale(Q3 w, size_t row, int g, int groups) {
    return __half2float(__ldcs(w.scales + row * (groups / 2) + g / 2));
}

__device__ __forceinline__ float expert_scale(Q3 w, int expert) {
    return w.expert_scales ? w.expert_scales[expert] : 1.0f;
}

template<class Weight>
__device__ __forceinline__ float dot_group(Weight w, size_t row, Q8 x, int g, int groups) {
    const auto q = load(w, row, g, groups);
    const uint4* xp = reinterpret_cast<const uint4*>(x.quant) + 2 * g;
    const uint4 a = xp[0], b = xp[1];
    int lo = __dp4a(int(q.word(0)), int(a.x), 0);
    int hi = __dp4a(int(q.word(4)), int(b.x), 0);
    lo = __dp4a(int(q.word(1)), int(a.y), lo);
    hi = __dp4a(int(q.word(5)), int(b.y), hi);
    lo = __dp4a(int(q.word(2)), int(a.z), lo);
    hi = __dp4a(int(q.word(6)), int(b.z), hi);
    lo = __dp4a(int(q.word(3)), int(a.w), lo);
    hi = __dp4a(int(q.word(7)), int(b.w), hi);
    return float(lo + hi) * x.scales[g];
}

template<int Lanes, class Weight>
__device__ __forceinline__ float row_dot(Weight w, size_t row, Q8 x, int groups) {
    const int lane = threadIdx.x % Lanes;
    float sum = 0.0f;
    if constexpr (Weight::groups_per_scale == 2) {
        for (int g = 2 * lane; g < groups; g += 2 * Lanes) {
            const float lo = dot_group(w, row, x, g, groups);
            const float hi = dot_group(w, row, x, g + 1, groups);
            sum = fmaf(lo + hi, weight_scale(w, row, g, groups), sum);
        }
    } else {
        for (int g = lane; g < groups; g += Lanes) {
            sum = fmaf(dot_group(w, row, x, g, groups), weight_scale(w, row, g, groups), sum);
        }
    }
    const unsigned mask = ((1u << Lanes) - 1) << ((threadIdx.x % 32) / Lanes * Lanes);
#pragma unroll
    for (int distance = Lanes / 2; distance != 0; distance /= 2) {
        sum += __shfl_xor_sync(mask, sum, distance, Lanes);
    }
    return sum;
}

__device__ __forceinline__ float situ(float gate, float up, float beta, float linear_beta) {
    return (beta * tanhf(gate / beta) / (1.0f + __expf(-gate))) * (linear_beta * tanhf(up / linear_beta));
}

__device__ __forceinline__ void store_q8(Q8Out output, size_t row, int groups, int g, float value) {
    const float scale = warp_max(fabsf(value)) * (1.0f / 127.0f);
    const int lane = threadIdx.x % 32;
    const size_t group = row * groups + g;
    output.quant[group * 32 + lane] = scale == 0 ? 0 : __float2int_rn(value / scale);
    if (lane == 0) output.scales[group] = scale;
}

constexpr int gate_tile = 64;
constexpr int down_tile = 8;
constexpr int selected = 8;

__device__ __forceinline__ void gate_tile_dot(Q3 w, Q8 x, int expert, int slot, int tile, int k, int f,
                                               Q8Out h, float beta, float linear_beta, float* tmp) {
    const int i = threadIdx.x / 4;
    const int n = tile * gate_tile + i;
    if (n < f) {
        const size_t row = size_t(expert) * (2 * f) + n;
        const float g = row_dot<4>(w, row, x, k / 32);
        const float u = row_dot<4>(w, row + f, x, k / 32);
        if (threadIdx.x % 4 == 0) {
            const float scale = expert_scale(w, expert);
            tmp[i] = situ(g * scale, u * scale, beta, linear_beta);
        }
    }
    __syncthreads();
    if (threadIdx.x < gate_tile && tile * gate_tile + threadIdx.x < f) {
        const int group = (tile * gate_tile + threadIdx.x) / 32;
        store_q8(h, slot, f / 32, group, tmp[threadIdx.x]);
    }
}

__device__ __forceinline__ void down_tile_dot(Q3 w, Q8 h, const int* sel, const float* routing, float* y, int tile,
                                               int f, int n, int k, float* tmp) {
    const int task = threadIdx.x / 4;
    const int slot = task / down_tile;
    const int i = task % down_tile;
    const int row = tile * down_tile + i;
    if (row < n && slot < k) {
        const int expert = sel[slot];
        const Q8 x = {h.quant + size_t(slot) * f, h.scales + size_t(slot) * (f / 32)};
        const float sum = row_dot<4>(w, size_t(expert) * n + row, x, f / 32);
        if (threadIdx.x % 4 == 0) tmp[task] = sum * (expert_scale(w, expert) * routing[slot]);
    }
    __syncthreads();
    if (threadIdx.x < down_tile && tile * down_tile + threadIdx.x < n) {
        float sum = 0;
#pragma unroll
        for (int s = 0; s < selected; ++s) if (s < k) sum += tmp[s * down_tile + threadIdx.x];
        y[tile * down_tile + threadIdx.x] = sum;
    }
}

template<class Weight>
__device__ __forceinline__ void dequant(Weight w, float* y, int k, int n) {
    const size_t group = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const int groups = k / 32;
    if (group >= size_t(n) * groups) return;
    const int i = threadIdx.x % 32;
    const unsigned word = load(w, group / groups, group % groups, groups).word(i / 4);
    const int q = int(int8_t(word >> (8 * (i % 4))));
    y[group * 32 + i] = float(q) * weight_scale(w, group / groups, group % groups, groups);
}

}

using namespace ink3090;

INK_EXTERN void __launch_bounds__(256, 2) ink_mv_q4_3090(Q4 w, Q8 x, float* y, int k, int n) {
    const int row = (blockDim.x / 16) * blockIdx.x + threadIdx.x / 16;
    if (row >= n) return;
    const float sum = row_dot<16>(w, row, x, k / 32);
    if (threadIdx.x % 16 == 0) y[row] = sum;
}

INK_EXTERN void __launch_bounds__(256, 2) ink_moe_gate_up_q3_3090(Q3 w, Q8 x, const int* sel, Q8Out h, int k, int f,
                                                                  float beta, float linear_beta) {
    __shared__ float tmp[gate_tile];
    gate_tile_dot(w, x, sel[blockIdx.y], blockIdx.y, blockIdx.x, k, f, h, beta, linear_beta, tmp);
}

INK_EXTERN void __launch_bounds__(256, 2) ink_moe_down_q3_3090(Q3 w, Q8 h, const int* sel, const float* routing,
                                                               float* y, int f, int n, int k) {
    __shared__ float tmp[selected * down_tile];
    down_tile_dot(w, h, sel, routing, y, blockIdx.x, f, n, k, tmp);
}

INK_EXTERN void __launch_bounds__(256, 2) ink_moe8_q3_3090(Q3 gate_up, Q3 down, Q8 x, const int* sel, const float* routing,
                                                           Q8Out h, float* y, int k, int f, int n, float beta, float linear_beta, int top_k) {
    __shared__ float tmp[gate_tile];
    const int tiles = (f + gate_tile - 1) / gate_tile;
    for (int i = blockIdx.x; i < top_k * tiles; i += gridDim.x) {
        const int slot = i / tiles;
        gate_tile_dot(gate_up, x, sel[slot], slot, i % tiles, k, f, h, beta, linear_beta, tmp);
        __syncthreads();
    }
    cooperative_groups::this_grid().sync();
    for (int i = blockIdx.x; i < (n + down_tile - 1) / down_tile; i += gridDim.x) {
        down_tile_dot(down, {h.quant, h.scales}, sel, routing, y, i, f, n, top_k, tmp);
        __syncthreads();
    }
}

INK_EXTERN void ink_dequant_q4_3090(Q4 w, float* y, int k, int n) {
    dequant(w, y, k, n);
}

INK_EXTERN void ink_dequant_q3_3090(Q3 w, float* y, int k, int n) {
    dequant(w, y, k, n);
}

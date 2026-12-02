// Batched Q8_0 matvec for short chains (T <= 8 tokens, speculative verify): every weight row is read once and dotted
// with the q8_1 activations of all T tokens (decode's ink_mv_q8q with a token dimension).

#include "common.cuh"

struct MVSegQB {
    const int8_t* qs;  // int8 [rows][K]
    const __half* d;   // [rows][K/32]
    const int8_t* xq;  // [T][K]
    const float* xd;   // [T][K/32]
    float* y;          // y[t * ldy + row]
    int n;
    int ldy;
};
struct MVQB4 {
    MVSegQB s[4];
    int nseg;
    int K;
    int T;
};

// Grid (ceil(rows / 8)), 256 threads: one warp per row.
INK_EXTERN void __launch_bounds__(256) ink_mv_q8q_b(MVQB4 a) {
    constexpr int TM = 8;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int seg = 0;
    while (seg < a.nseg && row >= a.s[seg].n) { row -= a.s[seg].n; ++seg; }
    if (seg >= a.nseg) return;
    const MVSegQB& s = a.s[seg];
    const int K = a.K, T = a.T, lane = threadIdx.x & 31;
    const int8_t* qs = s.qs + (size_t)row * K;
    const __half* d = s.d + (size_t)row * (K / 32);
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;
    for (int c = lane; c < K / 16; c += 32) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(qs) + c);
        const float wd = __half2float(d[c >> 1]);
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < T) {
                const int4 x = *reinterpret_cast<const int4*>(s.xq + (size_t)t * K + 16 * c);
                int is = __dp4a(q.x, x.x, 0);
                is = __dp4a(q.y, x.y, is);
                is = __dp4a(q.z, x.z, is);
                is = __dp4a(q.w, x.w, is);
                acc[t] = fmaf((float)is, wd * s.xd[(size_t)t * (K / 32) + (c >> 1)], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < T) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) s.y[(size_t)t * s.ldy + row] = v;
        }
    }
}

namespace mvb {
template <int TM>
__device__ __forceinline__ void mv_q8q_b_smem(const MVQB4& a) {
    __shared__ __align__(16) int8_t xs[2][TM][256];
    __shared__ float xds[2][TM][8];

    int tile = blockIdx.x, seg = 0;
    while (seg < a.nseg - 1 && tile >= (a.s[seg].n + 7) / 8) {
        tile -= (a.s[seg].n + 7) / 8;
        ++seg;
    }
    const MVSegQB& s = a.s[seg];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15;
    const int row = tile * 8 + (tid >> 4);
    const bool valid = row < s.n;
    const int K = a.K, T = a.T;
    const int8_t* qs = valid ? s.qs + (size_t)row * K : nullptr;
    const __half* d = valid ? s.d + (size_t)row * (K / 32) : nullptr;

    auto stage = [&](int buf, int k0) {
        const int n16 = T * 16;
        for (int idx = tid; idx < n16; idx += 128) {
            const int t = idx >> 4, c = idx & 15;
            reinterpret_cast<int4*>(xs[buf][t])[c] = *reinterpret_cast<const int4*>(s.xq + (size_t)t * K + k0 + 16 * c);
            if ((c & 1) == 0) xds[buf][t][c >> 1] = s.xd[(size_t)t * (K / 32) + (k0 >> 5) + (c >> 1)];
        }
    };

    stage(0, 0);
    int4 cur_q = valid ? __ldcs(reinterpret_cast<const int4*>(qs) + l16) : make_int4(0, 0, 0, 0);
    __half cur_d = valid ? __ldcs(d + (l16 >> 1)) : __float2half(0.0f);
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += 256) {
        const int4 q = cur_q;
        const float wd = __half2float(cur_d);
        const int next_k0 = k0 + 256;
        if (next_k0 < K) {
            cur_q = valid ? __ldcs(reinterpret_cast<const int4*>(qs + next_k0) + l16) : make_int4(0, 0, 0, 0);
            cur_d = valid ? __ldcs(d + (next_k0 >> 5) + (l16 >> 1)) : __float2half(0.0f);
            stage(buf ^ 1, next_k0);
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < T) {
                const int4 x = reinterpret_cast<const int4*>(xs[buf][t])[l16];
                int is = __dp4a(q.x, x.x, 0);
                is = __dp4a(q.y, x.y, is);
                is = __dp4a(q.z, x.z, is);
                is = __dp4a(q.w, x.w, is);
                acc[t] = fmaf((float)is, wd * xds[buf][t][l16 >> 1], acc[t]);
            }
        }
        if (next_k0 < K) {
            __syncthreads();
            buf ^= 1;
        }
    }
    if (!valid) return;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < T) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (l16 == 0) s.y[(size_t)t * s.ldy + row] = v;
        }
    }
}
}  // namespace mvb

INK_EXTERN void __launch_bounds__(128, 4) ink_mv_q8q_b9(MVQB4 a) { mvb::mv_q8q_b_smem<9>(a); }
INK_EXTERN void __launch_bounds__(128, 4) ink_mv_q8q_b17(MVQB4 a) { mvb::mv_q8q_b_smem<17>(a); }

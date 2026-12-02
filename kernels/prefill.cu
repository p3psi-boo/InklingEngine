// Prefill kernels (batches of T tokens). Included after decode.cu.
//
// ink_gemm_q8: Y[t][n] = sum_k X[t][k] W[n][k] for Q8_0 weights (SoA: int8 [N][K], half scale per 32) and q8_1
// activations (int8 [T][K], f32 scale per 32) on int8 tensor cores (mma.sync m16n8k32, sm_80+). Integer sums are
// formed per 32-wide scale block and scaled in f32, exactly the decode dp4a numerics up to summation order.
// Block tile 64 tokens x 64 rows, 4 warps (2 x 2) of 32 x 32; K staged 128 at a time in shared memory with a
// 144-byte row stride (fragment loads conflict-free), the next chunk prefetched into registers.
// Up to 4 segments (independent X / W / Y / N, shared K) in one launch; the grid's x walks the n-tiles of all.

struct GemmSeg {
    const int8_t* w;   // [N][K]
    const __half* wd;  // [N][K/32]
    const int8_t* x;   // [T][K]
    const float* xd;   // [T][K/32]
    float* y;          // [T][ldy]
    int n, ldy;
};
struct GemmArgs {
    GemmSeg s[4];
    int nseg, T, K;
};

namespace gq8 {
constexpr int BT = 64, BN = 64, KC = 128, RS = 144;  // RS: shared row stride (bytes)

// Turing (sm_75) fallback: int8 m8n8k16, the m16 tile as two row halves
__device__ __forceinline__ void mma_s8_m8n8k16(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    // a0/a1: rows g / g+8 at k 0..15, a2/a3: the same rows at k 16..31; b0 / b1: k 0..15 / 16..31
    mma_s8_m8n8k16(c[0], c[1], a[0], b[0]);
    mma_s8_m8n8k16(c[0], c[1], a[2], b[1]);
    mma_s8_m8n8k16(c[2], c[3], a[1], b[0]);
    mma_s8_m8n8k16(c[2], c[3], a[3], b[1]);
#endif
}
}  // namespace gq8

template<bool Q4, int M = 64, int BN_ = 64>
__device__ __forceinline__ void gemm_q8_tiles(const GemmArgs& A) {
    using namespace gq8;
    constexpr int MT = M == 16 ? 1 : 2, NT = BN_ == 32 ? 1 : M <= 32 ? 2 : 4;
    constexpr int XScales = (M + 31) / 32, WR = BN_ / 16, WS = BN_ / 32;
    __shared__ __align__(16) int8_t xs[M * RS];
    __shared__ __align__(16) int8_t ws[BN_ * RS];
    __shared__ float xds[M][KC / 32];
    __shared__ float wds[BN_][KC / 32];

    // segment of this n-tile
    int tile = blockIdx.x, seg = 0;
    while (seg < A.nseg - 1 && tile >= (A.s[seg].n + BN_ - 1) / BN_) { tile -= (A.s[seg].n + BN_ - 1) / BN_; ++seg; }
    const GemmSeg& S = A.s[seg];
    const int n0 = tile * BN_, t0 = blockIdx.y * M, K = A.K, T = A.T;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wm = M <= 32 ? 0 : warp >> 1, wn = M <= 32 ? warp : warp & 1;  // warp tile: tokens wm*32.., rows wn*32..

    uint4 rx[M / 16], rw[WR];
    float rxd[XScales], rwd[WS];
    ink3090::Dot4 rq4[WS];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < M / 16; ++j) {
            const int idx = tid + 128 * j, r = idx >> 3, c = idx & 7;
            rx[j] = t0 + r < T ? *reinterpret_cast<const uint4*>(S.x + size_t(t0 + r) * K + k0 + 16 * c) : uint4{};
        }
#pragma unroll
        for (int j = 0; j < XScales; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
            if (r < M) rxd[j] = t0 + r < T ? S.xd[size_t(t0 + r) * (K / 32) + k0 / 32 + c] : 0.0f;
        }
        if constexpr (Q4) {
#pragma unroll
            for (int j = 0; j < WS; ++j) {
                const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
                const size_t wi = size_t(n0 + r) * (K / 32) + k0 / 32 + c;
                rq4[j] = n0 + r < S.n ? ink3090::Dot4{__ldg(reinterpret_cast<const uint4*>(S.w) + wi)} : ink3090::Dot4{};
            }
        } else {
#pragma unroll
            for (int j = 0; j < WR; ++j) {
                const int idx = tid + 128 * j, r = idx >> 3, c = idx & 7;
                rw[j] = n0 + r < S.n ? __ldg(reinterpret_cast<const uint4*>(S.w + size_t(n0 + r) * K + k0 + 16 * c)) : uint4{};
            }
        }
#pragma unroll
        for (int j = 0; j < WS; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
            rwd[j] = n0 + r < S.n ? __half2float(S.wd[size_t(n0 + r) * (K / 32) + k0 / 32 + c]) : 0.0f;
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < M / 16; ++j) {
            const int idx = tid + 128 * j, r = idx >> 3, c = idx & 7;
            *reinterpret_cast<uint4*>(xs + r * RS + 16 * c) = rx[j];
        }
#pragma unroll
        for (int j = 0; j < XScales; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
            if (r < M) xds[r][c] = rxd[j];
        }
        if constexpr (Q4) {
#pragma unroll
            for (int j = 0; j < WS; ++j) {
                const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
                ink3090::unpack_group(rq4[j], ws + r * RS + 32 * c);
            }
        } else {
#pragma unroll
            for (int j = 0; j < WR; ++j) {
                const int idx = tid + 128 * j, r = idx >> 3, c = idx & 7;
                *reinterpret_cast<uint4*>(ws + r * RS + 16 * c) = rw[j];
            }
        }
#pragma unroll
        for (int j = 0; j < WS; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
            wds[r][c] = rwd[j];
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += KC) {
        __syncthreads();  // previous chunk consumed
        commit();
        __syncthreads();
        if (k0 + KC < K) fetch(k0 + KC);  // in flight during the MMAs
#pragma unroll
        for (int kb = 0; kb < KC / 32; ++kb) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = wm * 32 + mt * 16 + g;
                const int8_t* p = xs + r * RS + kb * 32 + 4 * tig;
                af[mt][0] = *reinterpret_cast<const uint32_t*>(p);
                af[mt][1] = *reinterpret_cast<const uint32_t*>(p + 8 * RS);
                af[mt][2] = *reinterpret_cast<const uint32_t*>(p + 16);
                af[mt][3] = *reinterpret_cast<const uint32_t*>(p + 8 * RS + 16);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int8_t* p = ws + (wn * (8 * NT) + nt * 8 + g) * RS + kb * 32 + 4 * tig;
                bf[nt][0] = *reinterpret_cast<const uint32_t*>(p);
                bf[nt][1] = *reinterpret_cast<const uint32_t*>(p + 16);
            }
            float sx[MT][2], sw[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                sx[mt][0] = xds[wm * 32 + mt * 16 + g][kb];
                sx[mt][1] = xds[wm * 32 + mt * 16 + g + 8][kb];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                sw[nt][0] = wds[wn * (8 * NT) + nt * 8 + 2 * tig][kb];
                sw[nt][1] = wds[wn * (8 * NT) + nt * 8 + 2 * tig + 1][kb];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (Q4 && M == 32 && t0 + mt * 16 >= T) continue;
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, af[mt], bf[nt]);
                    acc[mt][nt][0] = fmaf((float)c[0], sx[mt][0] * sw[nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf((float)c[1], sx[mt][0] * sw[nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf((float)c[2], sx[mt][1] * sw[nt][0], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf((float)c[3], sx[mt][1] * sw[nt][1], acc[mt][nt][3]);
                }
        }
    }
    // epilogue: C fragment rows g, g+8; cols 2 tig, 2 tig + 1
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = t0 + wm * 32 + mt * 16 + g + 8 * h;
                const int n = n0 + wn * (8 * NT) + nt * 8 + 2 * tig;
                if (t >= T) continue;
                float* y = S.y + (size_t)t * S.ldy;
                if (n < S.n) y[n] = acc[mt][nt][2 * h];
                if (n + 1 < S.n) y[n + 1] = acc[mt][nt][2 * h + 1];
            }
}


INK_EXTERN void __launch_bounds__(128, 2) ink_gemm_q8(GemmArgs a) {
    gemm_q8_tiles<false>(a);
}

INK_EXTERN void __launch_bounds__(128, 4) ink_gemm_q8_m16(GemmArgs a) {
    gemm_q8_tiles<false, 16>(a);
}

INK_EXTERN void __launch_bounds__(128, 6) ink_gemm_q8_m16n32(GemmArgs a) {
    gemm_q8_tiles<false, 16, 32>(a);
}

INK_EXTERN void __launch_bounds__(128, 2) ink_gemm_q4_3090(GemmArgs a) {
    gemm_q8_tiles<true>(a);
}

INK_EXTERN void __launch_bounds__(128, 2) ink_gemm_q4_3090_short(GemmArgs a) {
    gemm_q8_tiles<true, 32>(a);
}

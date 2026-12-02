// Prefill (batched) elementwise / small kernels and the grouped MoE GEMM. Included after prefill.cu.
// Layouts: per-token activations are [T][width]; short-conv states are [3][ch] holding x(-3), x(-2), x(-1).

// x[t] = rmsnorm(token_embd[tokens[t]]) * w   (Q8_0 AoS embedding), grid T
INK_EXTERN void ink_embed_b(const block_q8_0* __restrict__ emb, const int* __restrict__ tokens, const float* __restrict__ w,
                            float* __restrict__ out, int D, float eps) {
    const block_q8_0* row = emb + (size_t)tokens[blockIdx.x] * (D / 32);
    out += (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __half2float(row[i / 32].d) * row[i / 32].qs[i % 32];
        out[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = out[i] * inv * w[i];
}

INK_EXTERN void ink_embed_split(const int8_t* qs, const __half* ds, const int* tokens, const float* w,
                                float* out, int d, float eps) {
    const size_t token = tokens[blockIdx.x];
    qs += token * d;
    ds += token * (d / 32);
    out += size_t(blockIdx.x) * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = __half2float(ds[i / 32]) * qs[i];
        out[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = out[i] * inv * w[i];
}

// BF16 multi-segment matvec per token (grid.y = token): x advances by K, y by ldy.
INK_EXTERN void ink_mv_bf16b(MVB4 a, int ldy) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int seg = 0;
    while (seg < a.nseg && row >= a.s[seg].n) { row -= a.s[seg].n; ++seg; }
    if (seg >= a.nseg) return;
    const MVSegB& s = a.s[seg];
    const float* x = s.x + (size_t)blockIdx.y * a.K;
    float acc = 0.0f;
    if (s.sc) {
        const size_t offset = size_t(row) * a.K;
        const int8_t* q = reinterpret_cast<const int8_t*>(s.w) + offset;
        for (int i = threadIdx.x & 31; i < a.K / 2; i += 32) {
            const float d = __half2float(s.sc[(offset + 2 * i) / 32]);
            acc += (d * q[2 * i]) * x[2 * i] + (d * q[2 * i + 1]) * x[2 * i + 1];
        }
    } else if (s.f32w) {
        const float2* r = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(s.w) + (size_t)row * a.K);
        for (int i = threadIdx.x & 31; i < a.K / 2; i += 32) {
            const float2 w = r[i];
            acc += w.x * x[2 * i] + w.y * x[2 * i + 1];
        }
    } else {
        const __nv_bfloat162* r = reinterpret_cast<const __nv_bfloat162*>(s.w + (size_t)row * a.K);
        for (int i = threadIdx.x & 31; i < a.K / 2; i += 32) {
            const float2 w = __bfloat1622float2(r[i]);
            acc += w.x * x[2 * i] + w.y * x[2 * i + 1];
        }
    }
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s.y[(size_t)blockIdx.y * ldy + row] = acc;
}

// input x(t - m) of a causal short conv along tokens: from the chunk, or from the state for t - m < 0
__device__ __forceinline__ float conv_in(const float* __restrict__ x, const float* __restrict__ st, int t, int m, int c, int ch) {
    const int j = t - m;
    return j >= 0 ? x[(size_t)j * ch + c] : st[(3 + j) * ch + c];
}

__device__ __forceinline__ float conv_tree_in(const float* x, const float* st, const int* parent, int t, int m, int c, int ch) {
    for (int j = 0; j < m; ++j) t = t >= 0 ? parent[t] : t - 1;
    return t >= 0 ? x[(size_t)t * ch + c] : st[(3 + t) * ch + c];
}

// Attention prep for a chunk, grid (64, T), 128 threads (as ink_attn_prep2 per token, position step[1] + t):
//   0..23 q heads (clip, tau), 24..31 k heads (causal conv [+dyn] -> clip -> cache), 32..39 v heads (conv -> rms ->
//   cache), 40..63 r heads (clip, tau). The conv states are read only (ink_conv_state_b advances them afterwards).
// Parallel streams (rt != null): row t is one token of stream s = rt[2t] at position rt[2t + 1]; its conv states sit
// s * cs floats and its caches s * ks / s * vs bytes past the given pointers, and the conv reads only the state.
template <bool Tree>
__device__ __forceinline__ void attn_prep_batch(float* __restrict__ qrg, int qs, int roff, const float* __restrict__ kraw, const float* __restrict__ vraw,
                                const float* __restrict__ qclip, const float* __restrict__ rclip, const float* __restrict__ kconv,
                                const float* __restrict__ vconv, const float* __restrict__ kstate, const float* __restrict__ vstate,
                                const float* __restrict__ dyn, int dyns, int has_dyn, const int* __restrict__ step,
                                void* __restrict__ Kc, void* __restrict__ Vc, int kv_cap, int is_full, float qk_clip,
                                float rel_clip, float log_floor, float log_alpha, float eps, int kbits, int vbits, int kvfmt,
                                const int* __restrict__ rt, long long ks, long long vs, int cs, const int* parent, const int* depth) {
    const int task = blockIdx.x, tid = threadIdx.x, t = blockIdx.y;
    int pos = step[1] + (Tree ? depth[t] : t), tc = t;
    if (rt) {
        const int sq = rt[2 * t];
        pos = rt[2 * t + 1];
        tc = 0;
        kstate += (size_t)sq * cs;
        vstate += (size_t)sq * cs;
        Kc = (char*)Kc + sq * ks;
        Vc = (char*)Vc + sq * vs;
    }
    const float tau = is_full ? 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_floor)) : 1.0f;
    float* q = qrg + (size_t)t * qs;
    float* r = q + roff;
    if (task < 24) {
        const float y = q[task * 128 + tid] * qclip[task * 128 + tid];
        const float f = fminf(1.0f, qk_clip / (sqrtf(sum128(y * y)) + 1e-6f)) * tau;
        q[task * 128 + tid] = y * f;
    } else if (task < 40) {
        const bool isk = task < 32;
        const int h = isk ? task - 24 : task - 32, c = h * 128 + tid, ch = 1024;
        const float* x = isk ? kraw : vraw;
        const float* st = isk ? kstate : vstate;
        const float* wc = (isk ? kconv : vconv) + (size_t)c * 4;
        const float xv = x[(size_t)t * ch + c];
        const float* xc = x + (size_t)(t - tc) * ch;  // parallel streams: no earlier rows of the same sequence
        const float s2 = Tree ? conv_tree_in(x, st, parent, t, 1, c, ch) : conv_in(xc, st, tc, 1, c, ch);
        const float s1 = Tree ? conv_tree_in(x, st, parent, t, 2, c, ch) : conv_in(xc, st, tc, 2, c, ch);
        const float s0 = Tree ? conv_tree_in(x, st, parent, t, 3, c, ch) : conv_in(xc, st, tc, 3, c, ch);
        float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + xv * wc[3];
        float scale = rsqrtf(5.0f);
        if (has_dyn) {
            const float* td = dyn + (size_t)t * dyns + (isk ? 0 : 32) + h * 4;
            y += xv * td[0] + s2 * td[1] + s1 * td[2] + s0 * td[3];
            scale = rsqrtf(9.0f);
        }
        const float o = (xv + y) * scale;
        float f;
        if (isk) f = fminf(1.0f, qk_clip / (sqrtf(sum128(o * o)) + 1e-6f));
        else f = rsqrtf(sum128(o * o) / 128.0f + eps);
        kv_store(isk ? Kc : Vc, isk ? kv_kfmt(kvfmt) : kv_vfmt(kvfmt), kv_cap, (size_t)(Tree ? t : pos % kv_cap), h, tid, kv_fakequant(o * f, isk ? kbits : vbits));
    } else {
        const int h = task - 40;
        const float y = tid < 16 ? r[h * 16 + tid] * rclip[h * 16 + tid] : 0.0f;
        const float f = fminf(1.0f, rel_clip / (sqrtf(sum128(y * y)) + 1e-6f)) * tau;
        if (tid < 16) r[h * 16 + tid] = y * f;
    }
}

INK_EXTERN void ink_attn_prep_b(float* __restrict__ qrg, int qs, int roff, const float* __restrict__ kraw, const float* __restrict__ vraw,
                                const float* __restrict__ qclip, const float* __restrict__ rclip, const float* __restrict__ kconv,
                                const float* __restrict__ vconv, const float* __restrict__ kstate, const float* __restrict__ vstate,
                                const float* __restrict__ dyn, int dyns, int has_dyn, const int* __restrict__ step,
                                void* __restrict__ Kc, void* __restrict__ Vc, int kv_cap, int is_full, float qk_clip,
                                float rel_clip, float log_floor, float log_alpha, float eps, int kbits, int vbits, int kvfmt,
                                const int* __restrict__ rt, long long ks, long long vs, int cs) {
    attn_prep_batch<false>(qrg, qs, roff, kraw, vraw, qclip, rclip, kconv, vconv, kstate, vstate, dyn, dyns, has_dyn, step, Kc, Vc, kv_cap, is_full, qk_clip, rel_clip, log_floor, log_alpha, eps, kbits, vbits, kvfmt, rt, ks, vs, cs, nullptr, nullptr);
}

INK_EXTERN void ink_attn_prep_tree(float* __restrict__ qrg, int qs, int roff, const float* __restrict__ kraw, const float* __restrict__ vraw,
                                const float* __restrict__ qclip, const float* __restrict__ rclip, const float* __restrict__ kconv,
                                const float* __restrict__ vconv, const float* __restrict__ kstate, const float* __restrict__ vstate,
                                const float* __restrict__ dyn, int dyns, int has_dyn, const int* __restrict__ step,
                                void* __restrict__ Kc, void* __restrict__ Vc, int kv_cap, int is_full, float qk_clip,
                                float rel_clip, float log_floor, float log_alpha, float eps, int kbits, int vbits, int kvfmt,
                                const int* __restrict__ rt, long long ks, long long vs, int cs, const int* parent, const int* depth) {
    attn_prep_batch<true>(qrg, qs, roff, kraw, vraw, qclip, rclip, kconv, vconv, kstate, vstate, dyn, dyns, has_dyn, step, Kc, Vc, kv_cap, is_full, qk_clip, rel_clip, log_floor, log_alpha, eps, kbits, vbits, kvfmt, rt, ks, vs, cs, parent, depth);
}

// Causal post conv + residual over a chunk, grid (ch/256, T): o = (x + conv(x)) / sqrt(5); mode 0: resid = o,
// mode 1: resid += o. The state is read only. Parallel streams (rt != null): row t's state is s * cs floats in
// (s = rt[2t]) and the conv reads only the state.
INK_EXTERN void ink_conv_res_b(const float* __restrict__ xin, const float* __restrict__ w, const float* __restrict__ state,
                               float* __restrict__ resid, int mode, int ch, const int* __restrict__ rt, int cs) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const float xv = xin[(size_t)t * ch + c];
    const int tc = rt ? 0 : t;
    if (rt) state += (size_t)rt[2 * t] * cs;
    const float* xc = xin + (size_t)(t - tc) * ch;
    const float s2 = conv_in(xc, state, tc, 1, c, ch), s1 = conv_in(xc, state, tc, 2, c, ch), s0 = conv_in(xc, state, tc, 3, c, ch);
    const float* wc = w + (size_t)c * 4;
    const float o = (xv + s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + xv * wc[3]) * rsqrtf(5.0f);
    float* rr = resid + (size_t)t * ch + c;
    *rr = mode ? *rr + o : o;
}

INK_EXTERN void ink_conv_res_tree(const float* __restrict__ xin, const float* __restrict__ w, const float* __restrict__ state,
                                  float* __restrict__ resid, int mode, int ch, const int* __restrict__ parent) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const float xv = xin[(size_t)t * ch + c];
    const float s2 = conv_tree_in(xin, state, parent, t, 1, c, ch);
    const float s1 = conv_tree_in(xin, state, parent, t, 2, c, ch);
    const float s0 = conv_tree_in(xin, state, parent, t, 3, c, ch);
    const float4 wc = __ldg(reinterpret_cast<const float4*>(w + (size_t)c * 4));
    const float y = s0 * wc.x + s1 * wc.y + s2 * wc.z + xv * wc.w;
    const float o = (xv + y) * rsqrtf(5.0f);
    float* rr = resid + (size_t)t * ch + c;
    *rr = mode ? *rr + o : o;
}

INK_EXTERN void __launch_bounds__(64, 8) ink_conv_res_tree_b(
    const float* __restrict__ xin, const float* __restrict__ w, const float* __restrict__ state,
    float* __restrict__ resid, int mode, int ch, int T, const int* __restrict__ parent) {
    __shared__ int par[17];
    __shared__ float xv_s[17][64];
    const int tid = threadIdx.x;
    if (tid < T) par[tid] = parent[tid];
    __syncthreads();
    const int c = blockIdx.x * 64 + tid;
    if (c >= ch) return;
    const float4 wc = __ldg(reinterpret_cast<const float4*>(w + (size_t)c * 4));
    const float st0 = state[c], st1 = state[ch + c], st2 = state[2 * ch + c];
    for (int t = 0; t < T; ++t) xv_s[t][tid] = xin[(size_t)t * ch + c];
    auto at = [&](int idx) -> float {
        return idx >= 0 ? xv_s[idx][tid] : (idx == -1 ? st2 : idx == -2 ? st1 : st0);
    };
    const float inv_s5 = rsqrtf(5.0f);
    for (int t = 0; t < T; ++t) {
        const int p1 = par[t];
        const int p2 = p1 >= 0 ? par[p1] : p1 - 1;
        const int p3 = p2 >= 0 ? par[p2] : p2 - 1;
        const float v = xv_s[t][tid];
        const float y = at(p3) * wc.x + at(p2) * wc.y + at(p1) * wc.z + v * wc.w;
        const float o = (v + y) * inv_s5;
        float* rr = resid + (size_t)t * ch + c;
        *rr = mode ? *rr + o : o;
    }
}

// Advance a short-conv state past a chunk of T inputs: state <- x(T-3), x(T-2), x(T-1).
INK_EXTERN void ink_conv_state_b(const float* __restrict__ x, int T, float* __restrict__ state, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float n0 = conv_in(x, state, T, 3, c, ch), n1 = conv_in(x, state, T, 2, c, ch), n2 = conv_in(x, state, T, 1, c, ch);
    state[c] = n0;
    state[ch + c] = n1;
    state[2 * ch + c] = n2;
}

// Parallel streams: advance the conv state of each row's stream by its one input. Grid (ch / 256, T).
INK_EXTERN void ink_conv_state_m(const float* __restrict__ x, const int* __restrict__ rt, float* __restrict__ state, int cs, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    float* st = state + (size_t)rt[2 * t] * cs;
    const float a = st[ch + c], b = st[2 * ch + c];
    st[c] = a;
    st[ch + c] = b;
    st[2 * ch + c] = x[(size_t)t * ch + c];
}

// Router logits per token: grid (E, T), 192 threads (as ink_router4 without the top-k).
INK_EXTERN void __launch_bounds__(192, 2) ink_router_b(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ logits, int E) {
    constexpr int D = 2304, NT = 192, PT = D / 4 / NT;
    __shared__ float red[NT / 32][32];
    __shared__ float tot[1];
    const int e = blockIdx.x, t = blockIdx.y;
    const float4* row = reinterpret_cast<const float4*>(W + (size_t)e * D);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
    float4 wv[PT], xv[PT];
#pragma unroll
    for (int i = 0; i < PT; ++i) {
        wv[i] = __ldg(row + threadIdx.x + i * NT);
        xv[i] = x4[threadIdx.x + i * NT];
    }
    float acc[1] = {0.0f};
#pragma unroll
    for (int i = 0; i < PT; ++i) acc[0] += wv[i].x * xv[i].x + wv[i].y * xv[i].y + wv[i].z * xv[i].z + wv[i].w * xv[i].w;
    block_rs<1, NT / 32>(acc, red, tot);
    if (threadIdx.x == 0) logits[(size_t)t * E + e] = tot[0];
}

// Router logits for tree verify (T <= 17): grid (E, 1), 192 threads. Reads W[e] once for all T tokens.
INK_EXTERN void __launch_bounds__(192, 4) ink_router_tree(
    const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ logits, int E, int T) {
    constexpr int D = 2304, NT = 192, PT = D / 4 / NT;
    __shared__ float red[NT / 32][17];
    const int e = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float4* row = reinterpret_cast<const float4*>(W + (size_t)e * D);
    float4 wv[PT];
#pragma unroll
    for (int i = 0; i < PT; ++i) wv[i] = __ldg(row + tid + i * NT);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * D);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PT; ++i) {
            const float4 xv = x4[tid + i * NT];
            s = fmaf(wv[i].x, xv.x, fmaf(wv[i].y, xv.y, fmaf(wv[i].z, xv.z, fmaf(wv[i].w, xv.w, s))));
        }
        const float v = warp_sum(s);
        if (lane == 0) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < T) {
        logits[(size_t)tid * E + e] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid] + red[4][tid] + red[5][tid];
    }
}

// Fused top-k + routing for tree verify (T <= 17, E <= 128): 1 block of 576 threads (18 warps, warp t handles token t).
// Uses parallel 4-warp prefix sum across 128 experts and emits unified <=8-row tiles into tiles[0..ntiles[0]-1].
INK_EXTERN void __launch_bounds__(576, 1) ink_topk_route_tree(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ sel, float* __restrict__ wts,
    int* __restrict__ alist, int* __restrict__ inv, int4* __restrict__ tiles, int* __restrict__ ntiles,
    int E, int k, int T, float wscale, int split_small) {
    __shared__ int cnt[128], off[128], cur[128];
    __shared__ int w_off[4], w_tile[4];
    __shared__ int sel_s[17 * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 128) { cnt[tid] = 0; cur[tid] = 0; }
    __syncthreads();
    if (warp < T) {
        const float* lg_row = logits + (size_t)warp * E;
        float p[4], s[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ee = lane + 32 * i;
            const float lg = ee < E ? lg_row[ee] : 0.0f;
            p[i] = ee < E ? 1.0f / (1.0f + __expf(-lg)) : 0.0f;
            s[i] = ee < E ? p[i] + (bias ? bias[ee] : 0.0f) : -INFINITY;
        }
        float sum = 0.0f, mine = 0.0f;
#pragma unroll 1
        for (int rr = 0; rr < k; ++rr) {
            float bv = s[0];
            int bi = lane;
#pragma unroll
            for (int i = 1; i < 4; ++i)
                if (s[i] > bv) { bv = s[i]; bi = lane + 32 * i; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            const int tb = bi >> 5;
            const float pb = __shfl_sync(0xffffffffu, tb == 0 ? p[0] : tb == 1 ? p[1] : tb == 2 ? p[2] : p[3], bi & 31);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if ((bi & 31) == lane && tb == j) s[j] = -INFINITY;
            sum += pb;
            if (lane == rr) mine = pb;
            if (lane == 0) {
                const int a = warp * k + rr;
                sel[a] = bi;
                sel_s[a] = bi;
                atomicAdd(&cnt[bi], 1);
            }
        }
        if (lane < k) wts[warp * k + lane] = mine / (sum + 1e-20f) * wscale;
    }
    __syncthreads();
    if (split_small == 8) {
        if (tid < 128) {
            const int c = cnt[tid];
            const int tc = (c + 7) >> 3;
            int po = c, pt = tc;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int vo = __shfl_up_sync(0xffffffffu, po, d);
                const int vt = __shfl_up_sync(0xffffffffu, pt, d);
                if (lane >= d) { po += vo; pt += vt; }
            }
            if (lane == 31) { w_off[warp] = po; w_tile[warp] = pt; }
            off[tid] = po - c;
            cur[tid] = pt - tc;
        }
        __syncthreads();
        if (tid < 128) {
            int bo = 0, bt = 0;
#pragma unroll
            for (int w = 0; w < 3; ++w) if (w < warp) { bo += w_off[w]; bt += w_tile[w]; }
            const int o = off[tid] + bo;
            const int to = cur[tid] + bt;
            off[tid] = o;
            cur[tid] = 0;
            const int c = cnt[tid];
            for (int s = 0, idx = 0; s < c; s += 8, ++idx) {
                tiles[to + idx] = make_int4(tid, o + s, min(8, c - s), 0);
            }
            if (tid == 127) ntiles[0] = bt + w_tile[3];
        }
    } else {
        __shared__ int w_lg[4];
        if (tid < 128) {
            const int c = cnt[tid];
            const int is_sm = (c > 0 && c <= split_small) ? 1 : 0;
            const int is_lg = (c > split_small) ? 1 : 0;
            int po = c, ps = is_sm, pl = is_lg;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int vo = __shfl_up_sync(0xffffffffu, po, d);
                const int vs = __shfl_up_sync(0xffffffffu, ps, d);
                const int vl = __shfl_up_sync(0xffffffffu, pl, d);
                if (lane >= d) { po += vo; ps += vs; pl += vl; }
            }
            if (lane == 31) { w_off[warp] = po; w_tile[warp] = ps; w_lg[warp] = pl; }
            off[tid] = po - c;
            cur[tid] = (ps - is_sm) | ((pl - is_lg) << 16);
        }
        __syncthreads();
        if (tid < 128) {
            int bo = 0, bs = 0, bl = 0;
#pragma unroll
            for (int w = 0; w < 3; ++w) if (w < warp) { bo += w_off[w]; bs += w_tile[w]; bl += w_lg[w]; }
            const int o = off[tid] + bo;
            const int packed = cur[tid];
            const int ts = (packed & 0xffff) + bs;
            const int tl = (packed >> 16) + bl;
            off[tid] = o;
            cur[tid] = 0;
            const int c = cnt[tid];
            if (c > 0) {
                if (c <= split_small) tiles[ts] = make_int4(tid, o, c, 0);
                else tiles[128 + tl] = make_int4(tid, o, c, 0);
            }
            if (tid == 127) {
                ntiles[0] = bs + w_tile[3];
                ntiles[1] = bl + w_lg[3];
            }
        }
    }
    __syncthreads();
    const int A = T * k;
    if (tid < A) {
        const int e = sel_s[tid];
        const int pos = off[e] + atomicAdd(&cur[e], 1);
        alist[pos] = k == 8 ? tid >> 3 : tid / k;
        inv[tid] = pos;
    }
}

// Top-k routing per token (grid T, one warp): sigmoid probabilities, bias for selection, weights normalized * wscale.
INK_EXTERN void ink_topk_b(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ sel, float* __restrict__ wts,
                           int E, int k, float wscale) {
    const int lane = threadIdx.x, t = blockIdx.x;
    logits += (size_t)t * E;
    float p[4], s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ee = lane + 32 * i;
        const float lg = ee < E ? logits[ee] : 0.0f;
        p[i] = ee < E ? 1.0f / (1.0f + __expf(-lg)) : 0.0f;
        s[i] = ee < E ? p[i] + (bias ? bias[ee] : 0.0f) : -INFINITY;
    }
    float sum = 0.0f, mine = 0.0f;
    for (int rr = 0; rr < k; ++rr) {
        float bv = s[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 4; ++i)
            if (s[i] > bv) { bv = s[i]; bi = lane + 32 * i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int tb = bi >> 5;  // selects, not p[bi >> 5]: a runtime index puts p and s in local memory
        const float pb = __shfl_sync(0xffffffffu, tb == 0 ? p[0] : tb == 1 ? p[1] : tb == 2 ? p[2] : p[3], bi & 31);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if ((bi & 31) == lane && tb == j) s[j] = -INFINITY;
        sum += pb;
        if (lane == rr) mine = pb;
        if (lane == 0) sel[t * k + rr] = bi;
    }
    if (lane < k) wts[t * k + lane] = mine / (sum + 1e-20f) * wscale;
}

INK_EXTERN void ink_moe_route(const int* __restrict__ sel, int A, int k, int* __restrict__ alist, int* __restrict__ inv,
                              int4* __restrict__ tiles, int* __restrict__ ntiles) {
    __shared__ int cnt[128], off[128], cur[128];
    for (int e = threadIdx.x; e < 128; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) atomicAdd(&cnt[sel[a]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int e = 0; e < 128; ++e) {
            off[e] = o;
            for (int s = 0; s < cnt[e]; s += 64) tiles[nt++] = make_int4(e, o + s, min(64, cnt[e] - s), 0);
            o += cnt[e];
        }
        ntiles[0] = nt;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) {
        const int e = sel[a];
        const int p = off[e] + atomicAdd(&cur[e], 1);
        alist[p] = k == 8 ? a >> 3 : a / k;
        inv[a] = p;
    }
}

INK_EXTERN void ink_moe_route_tree(const int* __restrict__ sel, int A, int k, int* __restrict__ alist, int* __restrict__ inv,
                                   int4* __restrict__ tiles, int* __restrict__ ntiles, int split_small) {
    __shared__ int cnt[128], off[128], cur[128];
    for (int e = threadIdx.x; e < 128; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) atomicAdd(&cnt[sel[a]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, ns = 0, nl = 0;
#pragma unroll 1
        for (int e = 0; e < 128; ++e) {
            off[e] = o;
            const int c = cnt[e];
            if (c > 0) {
                if (c <= split_small) tiles[ns++] = make_int4(e, o, c, 0);
                else tiles[128 + nl++] = make_int4(e, o, c, 0);
            }
            o += c;
        }
        ntiles[0] = ns;
        ntiles[1] = nl;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < A; a += blockDim.x) {
        const int e = sel[a];
        const int p = off[e] + atomicAdd(&cur[e], 1);
        alist[p] = k == 8 ? a >> 3 : a / k;
        inv[a] = p;
    }
}

// Grouped expert GEMM on int8 tensor cores. Block = (n-tile, routing tile): 64 assignment rows of one expert x 64
// weight rows, K staged 128 at a time (same structure as ink_gemm_q8).
//   GATEUP: K = D, rows = 32 gate features f0.. and the 32 matching up features; X rows are tokens alist[p] of
//           xq [T][D]. Epilogue: h = SiTU(gate) * linear(up) (per-expert scale applied), quantized per 32 features
//           -> hq [A][F], hd [A][F/32] at the sorted position p.
//   DOWN:   K = F, rows n0.. of the expert's down matrix; X rows are hq[p]. Epilogue: y [A][D] at position p.
// FP4 weights are decoded to int8 (E2M1 x 2) in shared memory and multiplied per 16-value sub-block (m16n8k16) so
// each UE4M3 scale applies exactly; Q8 weights use m16n8k32 with their per-32 scale. Natively stored formats
// (fmt >= 2, codecs.cuh) are decoded per group of 32 straight into the int8 tile, with two scales per group and a
// group offset m (applied as -m * sum(x) with per-token activation sums).
#include "codecs.cuh"
namespace moeg {
constexpr int D = 2304, F = 1152, BT = 64, BN = 64, KC = 128, RS = 144;

__device__ __forceinline__ void mma_s8_k16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    // Turing: two int8 m8n8k16 (rows g and g+8)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a1), "r"(b0));
#endif
}
}  // namespace moeg

template <bool GATEUP, bool AD = false, bool Short = false, bool Q3 = false, bool M16 = false>
__device__ __forceinline__ void moe_gemm(const ExpW& W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                         const int* __restrict__ alist, const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                         int8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ y, float beta, float lb, int tile_index = -1) {
    using namespace moeg;
    constexpr int K = GATEUP ? D : F, M = M16 ? 16 : Short ? 32 : BT, MT = M16 ? 1 : 2, NT = (Short || M16) ? 2 : 4;
    constexpr int XS = (M + 31) / 32;
    __shared__ __align__(16) int8_t sm[(M + BN) * RS];  // xs | ws, reused as the f32 output tile by GATEUP
    __shared__ float xds[M][KC / 32];
    __shared__ float wsc[BN][KC / 16];  // weight scale per 16 (FP4, generic) or per 32 (Q8, first 4 used)
    __shared__ float wmin[BN][KC / 32]; // generic formats: group offset m
    __shared__ int xsum[M][KC / 32];   // generic formats: sum of the int8 activations per group
    __shared__ int rowsrc[M];
    int8_t* xs = sm;
    int8_t* ws = sm + M * RS;
    if (tile_index < 0) tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;  // expert group streamed in
    const bool fp4 = !AD && !Q3 && W.fmt == 1, gen = !AD && !Q3 && W.fmt >= 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wm = (Short || M16) ? 0 : warp >> 1, wn = (Short || M16) ? warp : warp & 1;
    if (tid < M) rowsrc[tid] = tid < cnt ? (GATEUP ? alist[p0 + tid] : p0 + tid) : -1;
    __syncthreads();
    // weight row of tile row r
    auto wrow = [&](int r) -> size_t {
        if (GATEUP) {
            const int f0 = blockIdx.x * 32;
            return (size_t)e * 2 * F + (r < 32 ? f0 + r : F + f0 + r - 32);
        }
        return (size_t)e * D + blockIdx.x * BN + r;
    };

    uint4 rx[M / 16], rw[4];
    float rxd[XS];
    uint32_t rws[2];
    int k0_commit = 0;
    cdc::Q4KRaw rq4[2];
    struct Q4KHalf { uint4 q; uint32_t dm, sm; };
    Q4KHalf rq4h[2];
    cdc::Q50Raw rq5[2];
    ink3090::Dot3 rq3[2];
    float d3[2];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < M / 16; ++i) {
            const int idx = tid + 128 * i, r = idx >> 3, c = idx & 7;
            const int src = rowsrc[r];
            rx[i] = src >= 0 ? *reinterpret_cast<const uint4*>(xq + (size_t)src * K + k0 + 16 * c) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < XS; ++i) {
            const int idx = tid + 128 * i, r = idx >> 2, c = idx & 3;
            if (r < M) {
                const int src = rowsrc[r];
                rxd[i] = src >= 0 ? xd[(size_t)src * (K / 32) + k0 / 32 + c] : 0.0f;
            }
        }
        if constexpr (Q3) {
            const ink3090::Q3 w = {reinterpret_cast<const uint32_t*>(W.qs), reinterpret_cast<const __half*>(W.sc), W.scale};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + 128 * j, r = idx >> 2, group = k0 / 32 + (idx & 3);
                const size_t row = wrow(r);
                const uint32_t* src = w.quant + row * (3 * K / 32) + group;
                rq3[j] = {__ldg(src), __ldg(src + K / 32), __ldg(src + 2 * K / 32)};
                d3[j] = __half2float(__ldg(w.scales + row * (K / 64) + group / 2));
            }
        } else if constexpr (AD) {
            constexpr int format = cdc::SPLIT + (GATEUP ? cdc::Q4_K : cdc::Q5_0);
            if constexpr (GATEUP && M16) {
                const int sb = k0 >> 8, l8_base = (k0 >> 5) & 4;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int idx = tid + 128 * j, r = idx >> 2, l8 = l8_base | (idx & 3);
                    const cdc::RowP p = cdc::rowp(format, W.qs, W.sc, wrow(r), K);
                    const uint4* q = reinterpret_cast<const uint4*>(p.q + sb * 128) + l8;
                    const uint8_t* s = p.d + sb * 20;
                    rq4h[j] = {__ldcs(q), __ldcs(reinterpret_cast<const uint32_t*>(s)),
                               __ldcs(reinterpret_cast<const uint32_t*>(s + 4) + (l8 >> 1))};
                }
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int idx = tid + 128 * j, r = idx >> 2, group = k0 / 32 + (idx & 3);
                    const cdc::RowP p = cdc::rowp(format, W.qs, W.sc, wrow(r), K);
                    if constexpr (GATEUP) rq4[j] = cdc::q4k_load(p, group);
                    else rq5[j] = cdc::q50_load(p, group);
                }
            }
        } else if (fp4) {
            // 64 rows x 64 qs bytes = 256 uint4 (2 per thread); 64 rows x 8 scale bytes (one uint2 per thread < 64)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + 128 * i, r = idx >> 2, c = idx & 3;
                rw[i] = __ldg(reinterpret_cast<const uint4*>(W.qs + wrow(r) * (K / 2) + k0 / 2) + c);
            }
            if (tid < BN) {
                const uint2 s = __ldg(reinterpret_cast<const uint2*>(W.sc + wrow(tid) * (K / 16) + k0 / 16));
                rws[0] = s.x;
                rws[1] = s.y;
            }
        } else if (!gen) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + 128 * i, r = idx >> 3, c = idx & 7;
                rw[i] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(W.qs) + wrow(r) * K + k0) + c);
            }
            if (tid < BN) {
                const uint2 s = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(W.sc) + wrow(tid) * (K / 32) + k0 / 32));
                rws[0] = s.x;
                rws[1] = s.y;
            }
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int i = 0; i < M / 16; ++i) {
            const int idx = tid + 128 * i, r = idx >> 3, c = idx & 7;
            *reinterpret_cast<uint4*>(xs + r * RS + 16 * c) = rx[i];
        }
#pragma unroll
        for (int i = 0; i < XS; ++i) {
            const int idx = tid + 128 * i, r = idx >> 2, c = idx & 3;
            if (r < M) xds[r][c] = rxd[i];
        }
        if constexpr (Q3) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + 128 * j, r = idx >> 2, c = idx & 3;
                ink3090::unpack_group(rq3[j], ws + r * RS + c * 32);
                wsc[r][c] = d3[j];
            }
        } else if (gen || AD) {
            if constexpr (AD && GATEUP && M16) {
                constexpr uint32_t nib = 0x0f0f0f0fu;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = tid + 128 * i, r = idx >> 2, q4 = idx & 3;
                    const int c_even = (q4 & 2), c_odd = c_even + 1, half16 = q4 & 1;
                    const uint4 q = rq4h[i].q;
                    *reinterpret_cast<int4*>(ws + r * RS + 32 * c_even + 16 * half16) =
                        make_int4((int)(q.x & nib), (int)(q.y & nib), (int)(q.z & nib), (int)(q.w & nib));
                    *reinterpret_cast<int4*>(ws + r * RS + 32 * c_odd + 16 * half16) =
                        make_int4((int)((q.x >> 4) & nib), (int)((q.y >> 4) & nib), (int)((q.z >> 4) & nib), (int)((q.w >> 4) & nib));
                    if (half16 == 0) {
                        const float d_sb = cdc::h2f(rq4h[i].dm & 0xffff), m_sb = cdc::h2f(rq4h[i].dm >> 16);
                        wsc[r][c_even] = d_sb * (float)(rq4h[i].sm & 0xff);
                        wmin[r][c_even] = m_sb * (float)((rq4h[i].sm >> 8) & 0xff);
                        wsc[r][c_odd] = d_sb * (float)((rq4h[i].sm >> 16) & 0xff);
                        wmin[r][c_odd] = m_sb * (float)(rq4h[i].sm >> 24);
                    }
                }
            } else {
                const int kg = (int)(k0_commit / 32);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = tid + 128 * i, r = idx >> 2, c = idx & 3;
                    cdc::G32 q;
                    if constexpr (!AD) q = cdc::g32x(W.fmt, cdc::rowp(W.fmt, W.qs, W.sc, wrow(r), K), kg + c);
                    else if constexpr (GATEUP) q = cdc::q4k_decode(rq4[i], c);
                    else q = cdc::q50_decode(rq5[i]);
                    int4* dst = reinterpret_cast<int4*>(ws + r * RS + 32 * c);
                    dst[0] = make_int4(q.q[0], q.q[1], q.q[2], q.q[3]);
                    dst[1] = make_int4(q.q[4], q.q[5], q.q[6], q.q[7]);
                    if constexpr (AD) {
                        wsc[r][c] = q.s0;
                        if constexpr (GATEUP) wmin[r][c] = q.m;
                    } else {
                        wsc[r][2 * c] = q.s0;
                        wsc[r][2 * c + 1] = q.s1;
                        wmin[r][c] = q.m;
                    }
                }
            }
            if constexpr (!AD || GATEUP) {
#pragma unroll
                for (int i = 0; i < M / 16; ++i) {
                    const int idx = tid + 128 * i, r = idx >> 3, c = idx & 7;
                    int sum = __dp4a((int)rx[i].x, 0x01010101, 0);
                    sum = __dp4a((int)rx[i].y, 0x01010101, sum);
                    sum = __dp4a((int)rx[i].z, 0x01010101, sum);
                    sum = __dp4a((int)rx[i].w, 0x01010101, sum);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    if ((c & 1) == 0) xsum[r][c >> 1] = sum;
                }
            }
        } else if (fp4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + 128 * i, r = idx >> 2, c = idx & 3;
                // 16 bytes = two 16-value sub-blocks; byte b of a sub-block holds elements b (low) and b + 8 (high)
                const int2 g0 = e2m1x2_gather(rw[i].x), g1 = e2m1x2_gather(rw[i].y);
                const int2 g2 = e2m1x2_gather(rw[i].z), g3 = e2m1x2_gather(rw[i].w);
                int4* dst = reinterpret_cast<int4*>(ws + r * RS + 32 * c);
                dst[0] = make_int4(g0.x, g1.x, g0.y, g1.y);
                dst[1] = make_int4(g2.x, g3.x, g2.y, g3.y);
            }
            if (tid < BN) {
#pragma unroll
                for (int b = 0; b < 8; ++b) wsc[tid][b] = ue4m3_fast((rws[b >> 2] >> (8 * (b & 3))) & 0xff);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + 128 * i, r = idx >> 3, c = idx & 7;
                *reinterpret_cast<uint4*>(ws + r * RS + 16 * c) = rw[i];
            }
            if (tid < BN) {
                const __half2 h01 = *reinterpret_cast<const __half2*>(&rws[0]), h23 = *reinterpret_cast<const __half2*>(&rws[1]);
                wsc[tid][0] = __low2float(h01);
                wsc[tid][1] = __high2float(h01);
                wsc[tid][2] = __low2float(h23);
                wsc[tid][3] = __high2float(h23);
            }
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
        k0_commit = k0;
        __syncthreads();
        commit();
        __syncthreads();
        if (k0 + KC < K) fetch(k0 + KC);
#pragma unroll
        for (int kb = 0; kb < KC / 32; ++kb) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int8_t* p = xs + (wm * 32 + mt * 16 + g) * RS + kb * 32 + 4 * tig;
                af[mt][0] = *reinterpret_cast<const uint32_t*>(p);
                af[mt][1] = *reinterpret_cast<const uint32_t*>(p + 8 * RS);
                af[mt][2] = *reinterpret_cast<const uint32_t*>(p + 16);
                af[mt][3] = *reinterpret_cast<const uint32_t*>(p + 8 * RS + 16);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int8_t* p = ws + (wn * (NT * 8) + nt * 8 + g) * RS + kb * 32 + 4 * tig;
                bf[nt][0] = *reinterpret_cast<const uint32_t*>(p);
                bf[nt][1] = *reinterpret_cast<const uint32_t*>(p + 16);
            }
            float sx[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                sx[mt][0] = xds[wm * 32 + mt * 16 + g][kb];
                sx[mt][1] = xds[wm * 32 + mt * 16 + g + 8][kb];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = wn * (NT * 8) + nt * 8 + 2 * tig;
                if constexpr (AD) {
                    const float w0 = wsc[n][kb], w1 = wsc[n + 1][kb];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (Short && !M16 && mt * 16 >= cnt) continue;
                        int c0[4] = {0, 0, 0, 0};
                        if constexpr (GATEUP && !M16) {
                            int c1[4] = {0, 0, 0, 0};
                            mma_s8_k16(c0, af[mt][0], af[mt][1], bf[nt][0]);
                            mma_s8_k16(c1, af[mt][2], af[mt][3], bf[nt][1]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float w = (j & 1) ? w1 : w0;
                                const float m = wmin[n + (j & 1)][kb];
                                const float sum = (float)xsum[wm * 32 + mt * 16 + g + 8 * (j >> 1)][kb];
                                acc[mt][nt][j] = fmaf(sx[mt][j >> 1], fmaf((float)c0[j], w, fmaf((float)c1[j], w, -m * sum)), acc[mt][nt][j]);
                            }
                        } else {
                            gq8::mma_s8(c0, af[mt], bf[nt]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float w = (j & 1) ? w1 : w0;
                                if constexpr (GATEUP) {
                                    const float m = wmin[n + (j & 1)][kb];
                                    const float sum = (float)xsum[wm * 32 + mt * 16 + g + 8 * (j >> 1)][kb];
                                    acc[mt][nt][j] = fmaf(sx[mt][j >> 1], fmaf((float)c0[j], w, -m * sum), acc[mt][nt][j]);
                                } else {
                                    acc[mt][nt][j] = fmaf(sx[mt][j >> 1], (float)c0[j] * w, acc[mt][nt][j]);
                                }
                            }
                        }
                    }
                } else if (gen) {
                    const float w00 = wsc[n][2 * kb], w01 = wsc[n][2 * kb + 1], w10 = wsc[n + 1][2 * kb], w11 = wsc[n + 1][2 * kb + 1];
                    const float m0 = wmin[n][kb], m1 = wmin[n + 1][kb];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (Short && !M16 && mt * 16 >= cnt) continue;
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        mma_s8_k16(c0, af[mt][0], af[mt][1], bf[nt][0]);
                        mma_s8_k16(c1, af[mt][2], af[mt][3], bf[nt][1]);
                        const float xs0 = (float)xsum[wm * 32 + mt * 16 + g][kb], xs1 = (float)xsum[wm * 32 + mt * 16 + g + 8][kb];
                        acc[mt][nt][0] = fmaf(sx[mt][0], fmaf((float)c0[0], w00, fmaf((float)c1[0], w01, -m0 * xs0)), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sx[mt][0], fmaf((float)c0[1], w10, fmaf((float)c1[1], w11, -m1 * xs0)), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sx[mt][1], fmaf((float)c0[2], w00, fmaf((float)c1[2], w01, -m0 * xs1)), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sx[mt][1], fmaf((float)c0[3], w10, fmaf((float)c1[3], w11, -m1 * xs1)), acc[mt][nt][3]);
                    }
                } else if (fp4) {
                    const float w00 = wsc[n][2 * kb], w01 = wsc[n][2 * kb + 1], w10 = wsc[n + 1][2 * kb], w11 = wsc[n + 1][2 * kb + 1];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        // A fragment of m16n8k32 = the two k16 halves: regs (0,1) and (2,3)
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        mma_s8_k16(c0, af[mt][0], af[mt][1], bf[nt][0]);
                        mma_s8_k16(c1, af[mt][2], af[mt][3], bf[nt][1]);
                        acc[mt][nt][0] = fmaf(sx[mt][0], fmaf((float)c0[0], w00, (float)c1[0] * w01), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(sx[mt][0], fmaf((float)c0[1], w10, (float)c1[1] * w11), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(sx[mt][1], fmaf((float)c0[2], w00, (float)c1[2] * w01), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(sx[mt][1], fmaf((float)c0[3], w10, (float)c1[3] * w11), acc[mt][nt][3]);
                    }
                } else {
                    const float w0 = wsc[n][kb], w1 = wsc[n + 1][kb];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (Short && !M16 && mt * 16 >= cnt) continue;
                        int c[4] = {0, 0, 0, 0};
                        gq8::mma_s8(c, af[mt], bf[nt]);
                        acc[mt][nt][0] = fmaf((float)c[0], sx[mt][0] * w0, acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf((float)c[1], sx[mt][0] * w1, acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf((float)c[2], sx[mt][1] * w0, acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf((float)c[3], sx[mt][1] * w1, acc[mt][nt][3]);
                    }
                }
            }
        }
    }

    if (!GATEUP) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * 32 + mt * 16 + g + 8 * h;
                    if (r >= cnt) continue;
                    const int n = blockIdx.x * BN + wn * (NT * 8) + nt * 8 + 2 * tig;
                    float* yy = y + (size_t)(p0 + r) * D + n;
                    yy[0] = acc[mt][nt][2 * h];
                    yy[1] = acc[mt][nt][2 * h + 1];
                }
        return;
    }
    // GATEUP epilogue: output tile through shared memory (M x 64 f32 over xs | ws), then one warp per row
    __syncthreads();
    float* ct = reinterpret_cast<float*>(sm);  // [M][65]
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 32 + mt * 16 + g + 8 * h, n = wn * (NT * 8) + nt * 8 + 2 * tig;
                ct[r * 65 + n] = acc[mt][nt][2 * h];
                ct[r * 65 + n + 1] = acc[mt][nt][2 * h + 1];
            }
    __syncthreads();
    const float sc = W.scale ? W.scale[e] : 1.0f;
    for (int r = warp; r < cnt; r += 4) {
        const float gt = ct[r * 65 + lane] * sc, up = ct[r * 65 + 32 + lane] * sc;
        const float a = beta * tanhf(gt / beta) * (1.0f / (1.0f + __expf(-gt)));
        const float v = a * (lb * tanhf(up / lb));
        warp_quant32(v, hq + (size_t)(p0 + r) * F + blockIdx.x * 32, hd + (size_t)(p0 + r) * (F / 32) + blockIdx.x);
    }
}

namespace moeg {
struct Q4KHalf {
    uint4 q;
    uint32_t dm, sm;
};

__device__ __forceinline__ Q4KHalf q4k_load_half(cdc::RowP p, int sb, int l8) {
    const uint4* q = reinterpret_cast<const uint4*>(p.q + sb * 128) + l8;
    const uint8_t* s = p.d + sb * 20;
    return {__ldcs(q), __ldcs(reinterpret_cast<const uint32_t*>(s)),
            __ldcs(reinterpret_cast<const uint32_t*>(s + 4) + (l8 >> 1))};
}

__device__ __forceinline__ int dp4a_sum4(int4 a) {
    int s = __dp4a(a.x, 0x01010101, 0);
    s = __dp4a(a.y, 0x01010101, s);
    s = __dp4a(a.z, 0x01010101, s);
    return __dp4a(a.w, 0x01010101, s);
}

template <int TM, bool CHUNKED>
__device__ __forceinline__ void moe_gate_up_tree_ad_dp4a(
    const ExpW& W, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd,
    float beta, float lb) {
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    constexpr int XCOLS = CHUNKED ? 256 : D;
    constexpr int XGRPS = XCOLS / 32;
    __shared__ __align__(16) int8_t xs[TM][XCOLS];
    __shared__ float xds[TM][XGRPS];
    __shared__ int16_t xsum16[TM][XCOLS / 16];
    __shared__ float hv[TM][32];
    __shared__ int rowsrc[TM];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 3, l8 = lane & 7;
    if (tid < cnt) rowsrc[tid] = alist[p0 + tid];
    __syncthreads();

    if constexpr (!CHUNKED) {
        const int ng = cnt * (D / 32);
        for (int idx = tid; idx < ng; idx += 256) {
            const int r = idx / (D / 32), u = idx - r * (D / 32);
            const int src = rowsrc[r];
            const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)src * D) + 2 * u;
            const int4 a = xp[0], b = xp[1];
            const int us = u ^ ((u >> 2) & 1);
            reinterpret_cast<int4*>(xs[r])[2 * us] = a;
            reinterpret_cast<int4*>(xs[r])[2 * us + 1] = b;
            xsum16[r][2 * u] = (int16_t)dp4a_sum4(a);
            xsum16[r][2 * u + 1] = (int16_t)dp4a_sum4(b);
            xds[r][u] = xd[(size_t)src * (D / 32) + u];
        }
        __syncthreads();
    }

    const int is_up = sg & 1, half16 = l8 & 1, swz = (l8 >> 2) & 1;
    const float sc = W.scale ? W.scale[e] : 1.0f;
    constexpr uint32_t nib = 0x0f0f0f0fu;

    if constexpr (!CHUNKED) {
#pragma unroll 1
        for (int fp = 0; fp < 2; ++fp) {
            const int fl = 16 * fp + 2 * warp + (sg >> 1);
            const size_t wrow = (size_t)e * 2 * F + (size_t)is_up * F + blockIdx.x * 32 + fl;
            const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q4_K, W.qs, W.sc, wrow, D);
            Q4KHalf cur = q4k_load_half(rp, 0, l8);
            float acc[TM];
#pragma unroll
            for (int r = 0; r < TM; ++r) acc[r] = 0.0f;
#pragma unroll 1
            for (int sb = 0; sb < D / 256; ++sb) {
                const Q4KHalf w = cur;
                if (sb + 1 < D / 256) cur = q4k_load_half(rp, sb + 1, l8);
                const float d_sb = cdc::h2f(w.dm & 0xffff), m_sb = cdc::h2f(w.dm >> 16);
                const float d0 = d_sb * (float)(w.sm & 0xff), m0 = m_sb * (float)((w.sm >> 8) & 0xff);
                const float d1 = d_sb * (float)((w.sm >> 16) & 0xff), m1 = m_sb * (float)(w.sm >> 24);
                const int g0 = sb * 8 + (l8 & ~1), g1 = g0 + 1;
                const int gs0 = g0 ^ swz, gs1 = g1 ^ swz;
                {
                    const int q0 = (int)(w.q.x & nib), q1 = (int)(w.q.y & nib), q2 = (int)(w.q.z & nib), q3 = (int)(w.q.w & nib);
#pragma unroll
                    for (int r = 0; r < TM; ++r) {
                        if (r < cnt) {
                            const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs0 + half16];
                            int dot = __dp4a(q0, a.x, 0);
                            dot = __dp4a(q1, a.y, dot);
                            dot = __dp4a(q2, a.z, dot);
                            dot = __dp4a(q3, a.w, dot);
                            acc[r] = fmaf(xds[r][g0], fmaf((float)dot, d0, -m0 * (float)xsum16[r][2 * g0 + half16]), acc[r]);
                        }
                    }
                }
                {
                    const int q0 = (int)((w.q.x >> 4) & nib), q1 = (int)((w.q.y >> 4) & nib), q2 = (int)((w.q.z >> 4) & nib), q3 = (int)((w.q.w >> 4) & nib);
#pragma unroll
                    for (int r = 0; r < TM; ++r) {
                        if (r < cnt) {
                            const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs1 + half16];
                            int dot = __dp4a(q0, a.x, 0);
                            dot = __dp4a(q1, a.y, dot);
                            dot = __dp4a(q2, a.z, dot);
                            dot = __dp4a(q3, a.w, dot);
                            acc[r] = fmaf(xds[r][g1], fmaf((float)dot, d1, -m1 * (float)xsum16[r][2 * g1 + half16]), acc[r]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    float v = acc[r];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    const float up = __shfl_sync(0xffffffffu, v, lane | 8) * sc;
                    if ((lane & 15) == 0) {
                        const float gt = v * sc;
                        const float a = beta * tanhf(gt / beta) * (1.0f / (1.0f + __expf(-gt)));
                        hv[r][fl] = a * (lb * tanhf(up / lb));
                    }
                }
            }
        }
    } else {
        const int fl0 = 2 * warp + (sg >> 1);
        const cdc::RowP rp0 = cdc::rowp(cdc::SPLIT + cdc::Q4_K, W.qs, W.sc, (size_t)e * 2 * F + (size_t)is_up * F + blockIdx.x * 32 + fl0, D);
        const cdc::RowP rp1 = cdc::rowp(cdc::SPLIT + cdc::Q4_K, W.qs, W.sc, (size_t)e * 2 * F + (size_t)is_up * F + blockIdx.x * 32 + fl0 + 16, D);
        float acc0[TM], acc1[TM];
#pragma unroll
        for (int r = 0; r < TM; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll 1
        for (int sb = 0; sb < D / 256; ++sb) {
            if (tid < cnt * 8) {
                const int r = tid >> 3, g = tid & 7, u = sb * 8 + g;
                const int src = rowsrc[r];
                const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)src * D + sb * 256) + 2 * g;
                const int4 a = xp[0], b = xp[1];
                const int gs = g ^ ((g >> 2) & 1);
                reinterpret_cast<int4*>(xs[r])[2 * gs] = a;
                reinterpret_cast<int4*>(xs[r])[2 * gs + 1] = b;
                xsum16[r][2 * g] = (int16_t)dp4a_sum4(a);
                xsum16[r][2 * g + 1] = (int16_t)dp4a_sum4(b);
                xds[r][g] = xd[(size_t)src * (D / 32) + u];
            }
            const Q4KHalf w0 = q4k_load_half(rp0, sb, l8);
            const Q4KHalf w1 = q4k_load_half(rp1, sb, l8);
            __syncthreads();
            const int g0 = l8 & ~1, g1 = g0 + 1, gs0 = g0 ^ swz, gs1 = g1 ^ swz;
            auto run_half = [&](const Q4KHalf& w, float (&acc)[TM]) {
                const float d_sb = cdc::h2f(w.dm & 0xffff), m_sb = cdc::h2f(w.dm >> 16);
                const float d0 = d_sb * (float)(w.sm & 0xff), m0 = m_sb * (float)((w.sm >> 8) & 0xff);
                const float d1 = d_sb * (float)((w.sm >> 16) & 0xff), m1 = m_sb * (float)(w.sm >> 24);
                const int q0 = (int)(w.q.x & nib), q1 = (int)(w.q.y & nib), q2 = (int)(w.q.z & nib), q3 = (int)(w.q.w & nib);
                const int q4 = (int)((w.q.x >> 4) & nib), q5 = (int)((w.q.y >> 4) & nib), q6 = (int)((w.q.z >> 4) & nib), q7 = (int)((w.q.w >> 4) & nib);
#pragma unroll
                for (int r = 0; r < TM; ++r) {
                    if (r < cnt) {
                        const int4 a0 = reinterpret_cast<const int4*>(xs[r])[2 * gs0 + half16];
                        int dot0 = __dp4a(q0, a0.x, 0);
                        dot0 = __dp4a(q1, a0.y, dot0);
                        dot0 = __dp4a(q2, a0.z, dot0);
                        dot0 = __dp4a(q3, a0.w, dot0);
                        acc[r] = fmaf(xds[r][g0], fmaf((float)dot0, d0, -m0 * (float)xsum16[r][2 * g0 + half16]), acc[r]);
                        const int4 a1 = reinterpret_cast<const int4*>(xs[r])[2 * gs1 + half16];
                        int dot1 = __dp4a(q4, a1.x, 0);
                        dot1 = __dp4a(q5, a1.y, dot1);
                        dot1 = __dp4a(q6, a1.z, dot1);
                        dot1 = __dp4a(q7, a1.w, dot1);
                        acc[r] = fmaf(xds[r][g1], fmaf((float)dot1, d1, -m1 * (float)xsum16[r][2 * g1 + half16]), acc[r]);
                    }
                }
            };
            run_half(w0, acc0);
            run_half(w1, acc1);
            if (sb + 1 < D / 256) __syncthreads();
        }
        auto emit = [&](const float (&acc)[TM], int fl) {
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    float v = acc[r];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    const float up = __shfl_sync(0xffffffffu, v, lane | 8) * sc;
                    if ((lane & 15) == 0) {
                        const float gt = v * sc;
                        const float a = beta * tanhf(gt / beta) * (1.0f / (1.0f + __expf(-gt)));
                        hv[r][fl] = a * (lb * tanhf(up / lb));
                    }
                }
            }
        };
        emit(acc0, fl0);
        emit(acc1, fl0 + 16);
    }
    __syncthreads();
    for (int r = warp; r < cnt; r += 8) {
        warp_quant32(hv[r][lane], hq + (size_t)(p0 + r) * F + blockIdx.x * 32, hd + (size_t)(p0 + r) * (F / 32) + blockIdx.x);
    }
}

template <int TM>
__device__ __forceinline__ void moe_down_tree_ad_dp4a(
    const ExpW& W, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    __shared__ __align__(16) int8_t hs[TM][F];
    __shared__ float hds[TM][F / 32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 2, l4 = lane & 3;
    const int n = blockIdx.x * 64 + warp * 8 + sg;
    const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q5_0, W.qs, W.sc, (size_t)e * D + n, F);

    cdc::Q50Raw cur = cdc::q50_load(rp, l4);
    const int ng = cnt * (F / 32);
    for (int idx = tid; idx < ng; idx += 256) {
        const int r = idx / (F / 32), u = idx - r * (F / 32);
        const int4* hp = reinterpret_cast<const int4*>(hq + (size_t)(p0 + r) * F) + 2 * u;
        reinterpret_cast<int4*>(hs[r])[2 * u] = hp[0];
        reinterpret_cast<int4*>(hs[r])[2 * u + 1] = hp[1];
        hds[r][u] = hd[(size_t)(p0 + r) * (F / 32) + u];
    }
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = 0.0f;

#pragma unroll 1
    for (int mb = 0; mb < F / 128; ++mb) {
        const int u = mb * 4 + l4;
        const cdc::Q50Raw w = cur;
        if (mb + 1 < F / 128) cur = cdc::q50_load(rp, u + 4);
        const cdc::G32 q = cdc::q50_decode(w);
        const float wd = q.s0;
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            if (r < cnt) {
                const int4 a = reinterpret_cast<const int4*>(hs[r])[2 * u];
                const int4 b = reinterpret_cast<const int4*>(hs[r])[2 * u + 1];
                int dot = __dp4a(q.q[0], a.x, 0);
                dot = __dp4a(q.q[1], a.y, dot);
                dot = __dp4a(q.q[2], a.z, dot);
                dot = __dp4a(q.q[3], a.w, dot);
                dot = __dp4a(q.q[4], b.x, dot);
                dot = __dp4a(q.q[5], b.y, dot);
                dot = __dp4a(q.q[6], b.z, dot);
                dot = __dp4a(q.q[7], b.w, dot);
                acc[r] = fmaf((float)dot, wd * hds[r][u], acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < TM; ++r) {
        if (r < cnt) {
            float v = acc[r];
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (l4 == 0) y[(size_t)(p0 + r) * D + n] = v;
        }
    }
}
}  // namespace moeg

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_gate_up_g(ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                                    const int* __restrict__ alist, const int4* __restrict__ tiles,
                                                                    const int* __restrict__ ntiles, int8_t* __restrict__ hq,
                                                                    float* __restrict__ hd, float beta, float lb) {
    moe_gemm<true>(w, xq, xd, alist, tiles, ntiles, hq, hd, nullptr, beta, lb);
}
extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_down_g(ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
                                                                 const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                                 float* __restrict__ y) {
    moe_gemm<false>(w, hq, hd, nullptr, tiles, ntiles, nullptr, nullptr, y, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_gate_up_g_ad(ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                                    const int* __restrict__ alist, const int4* __restrict__ tiles,
                                                                    const int* __restrict__ ntiles, int8_t* __restrict__ hq,
                                                                    float* __restrict__ hd, float beta, float lb) {
    moe_gemm<true, true>(w, xq, xd, alist, tiles, ntiles, hq, hd, nullptr, beta, lb);
}
extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_down_g_ad(ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
                                                                 const int4* __restrict__ tiles, const int* __restrict__ ntiles,
                                                                 float* __restrict__ y) {
    moe_gemm<false, true>(w, hq, hd, nullptr, tiles, ntiles, nullptr, nullptr, y, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_gate_up_tree(
    ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd, float beta, float lb) {
    moe_gemm<true, false, true>(w, xq, xd, alist, tiles, ntiles, hq, hd, nullptr, beta, lb);
}

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_gate_up_tree_ad(
    ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd, float beta, float lb) {
    moe_gemm<true, true, true>(w, xq, xd, alist, tiles, ntiles, hq, hd, nullptr, beta, lb);
}

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_down_tree(
    ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    moe_gemm<false, false, true>(w, hq, hd, nullptr, tiles, ntiles, nullptr, nullptr, y, 0, 0);
}

extern "C" __global__ void __launch_bounds__(128, 2) ink_moe_down_tree_ad(
    ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    moe_gemm<false, true, true>(w, hq, hd, nullptr, tiles, ntiles, nullptr, nullptr, y, 0, 0);
}

extern "C" __global__ void __launch_bounds__(512, 2) ink_moe_gate_up_tree_ad_s(
    ExpW W, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd, float beta, float lb) {
    using namespace moeg;
    constexpr int TM = 4;
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    __shared__ __align__(16) int8_t xs[TM][D];
    __shared__ float xds[TM][D / 32];
    __shared__ int16_t xsum16[TM][D / 16];
    __shared__ int rowsrc[TM];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 3, l8 = lane & 7;
    if (tid < cnt) rowsrc[tid] = alist[p0 + tid];
    const int fl = 2 * warp + (sg >> 1), is_up = sg & 1;
    const size_t wrow = (size_t)e * 2 * F + (size_t)is_up * F + blockIdx.x * 32 + fl;
    const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q4_K, W.qs, W.sc, wrow, D);

    Q4KHalf rbuf[3];
    rbuf[0] = q4k_load_half(rp, 0, l8);
    rbuf[1] = q4k_load_half(rp, 1, l8);
    rbuf[2] = q4k_load_half(rp, 2, l8);
    __syncthreads();

    const int ng = cnt * (D / 32);
    if (tid < ng) {
        const int r = tid / (D / 32), u = tid - r * (D / 32);
        const int src = rowsrc[r];
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)src * D) + 2 * u;
        const int4 a = xp[0], b = xp[1];
        const int us = u ^ ((u >> 2) & 1);
        reinterpret_cast<int4*>(xs[r])[2 * us] = a;
        reinterpret_cast<int4*>(xs[r])[2 * us + 1] = b;
        xsum16[r][2 * u] = (int16_t)dp4a_sum4(a);
        xsum16[r][2 * u + 1] = (int16_t)dp4a_sum4(b);
        xds[r][u] = xd[(size_t)src * (D / 32) + u];
    }
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = 0.0f;

    const int half16 = l8 & 1, swz = (l8 >> 2) & 1;
    constexpr uint32_t nib = 0x0f0f0f0fu;
#pragma unroll
    for (int sb = 0; sb < D / 256; ++sb) {
        const Q4KHalf w = rbuf[sb % 3];
        if (sb + 3 < D / 256) rbuf[sb % 3] = q4k_load_half(rp, sb + 3, l8);
        const float d_sb = cdc::h2f(w.dm & 0xffff), m_sb = cdc::h2f(w.dm >> 16);
        const float d0 = d_sb * (float)(w.sm & 0xff), m0 = m_sb * (float)((w.sm >> 8) & 0xff);
        const float d1 = d_sb * (float)((w.sm >> 16) & 0xff), m1 = m_sb * (float)(w.sm >> 24);
        const int g0 = sb * 8 + (l8 & ~1), g1 = g0 + 1;
        const int gs0 = g0 ^ swz, gs1 = g1 ^ swz;
        {
            const int q0 = (int)(w.q.x & nib), q1 = (int)(w.q.y & nib), q2 = (int)(w.q.z & nib), q3 = (int)(w.q.w & nib);
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs0 + half16];
                    int dot = __dp4a(q0, a.x, 0);
                    dot = __dp4a(q1, a.y, dot);
                    dot = __dp4a(q2, a.z, dot);
                    dot = __dp4a(q3, a.w, dot);
                    acc[r] = fmaf(xds[r][g0], fmaf((float)dot, d0, -m0 * (float)xsum16[r][2 * g0 + half16]), acc[r]);
                }
            }
        }
        {
            const int q0 = (int)((w.q.x >> 4) & nib), q1 = (int)((w.q.y >> 4) & nib), q2 = (int)((w.q.z >> 4) & nib), q3 = (int)((w.q.w >> 4) & nib);
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs1 + half16];
                    int dot = __dp4a(q0, a.x, 0);
                    dot = __dp4a(q1, a.y, dot);
                    dot = __dp4a(q2, a.z, dot);
                    dot = __dp4a(q3, a.w, dot);
                    acc[r] = fmaf(xds[r][g1], fmaf((float)dot, d1, -m1 * (float)xsum16[r][2 * g1 + half16]), acc[r]);
                }
            }
        }
    }

    __syncthreads();
    float (*hv)[32] = reinterpret_cast<float (*)[32]>(xs);
    const float sc = W.scale ? W.scale[e] : 1.0f;
#pragma unroll
    for (int r = 0; r < TM; ++r) {
        if (r < cnt) {
            float v = acc[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float up = __shfl_sync(0xffffffffu, v, lane | 8) * sc;
            if ((lane & 15) == 0) {
                const float gt = v * sc;
                const float a = beta * tanhf(gt / beta) * (1.0f / (1.0f + __expf(-gt)));
                hv[r][fl] = a * (lb * tanhf(up / lb));
            }
        }
    }
    __syncthreads();
    if (warp < cnt) {
        warp_quant32(hv[warp][lane], hq + (size_t)(p0 + warp) * F + blockIdx.x * 32, hd + (size_t)(p0 + warp) * (F / 32) + blockIdx.x);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) ink_moe_gate_up_tree_ad_l(
    ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd, float beta, float lb) {
    moeg::moe_gate_up_tree_ad_dp4a<17, true>(w, xq, xd, alist, tiles + 128, ntiles + 1, hq, hd, beta, lb);
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_down_tree_ad_s(
    ExpW W, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    using namespace moeg;
    constexpr int TM = 4;
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    __shared__ __align__(16) int8_t hs[TM][F];
    __shared__ float hds[TM][F / 32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 2, l4 = lane & 3;
    const int n = blockIdx.x * 64 + warp * 8 + sg;
    const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q5_0, W.qs, W.sc, (size_t)e * D + n, F);

    cdc::Q50Raw rbuf[3];
    rbuf[0] = cdc::q50_load(rp, l4);
    rbuf[1] = cdc::q50_load(rp, 4 + l4);
    rbuf[2] = cdc::q50_load(rp, 8 + l4);

    const int ng = cnt * (F / 32);
    if (tid < ng) {
        const int r = tid / (F / 32), u = tid - r * (F / 32);
        const int4* hp = reinterpret_cast<const int4*>(hq + (size_t)(p0 + r) * F) + 2 * u;
        reinterpret_cast<int4*>(hs[r])[2 * u] = hp[0];
        reinterpret_cast<int4*>(hs[r])[2 * u + 1] = hp[1];
        hds[r][u] = hd[(size_t)(p0 + r) * (F / 32) + u];
    }
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = 0.0f;

#pragma unroll
    for (int mb = 0; mb < F / 128; ++mb) {
        const int u = mb * 4 + l4;
        const cdc::Q50Raw w = rbuf[mb % 3];
        if (mb + 3 < F / 128) rbuf[mb % 3] = cdc::q50_load(rp, u + 12);
        const cdc::G32 q = cdc::q50_decode(w);
        const float wd = q.s0;
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            if (r < cnt) {
                const int4 a = reinterpret_cast<const int4*>(hs[r])[2 * u];
                const int4 b = reinterpret_cast<const int4*>(hs[r])[2 * u + 1];
                int dot = __dp4a(q.q[0], a.x, 0);
                dot = __dp4a(q.q[1], a.y, dot);
                dot = __dp4a(q.q[2], a.z, dot);
                dot = __dp4a(q.q[3], a.w, dot);
                dot = __dp4a(q.q[4], b.x, dot);
                dot = __dp4a(q.q[5], b.y, dot);
                dot = __dp4a(q.q[6], b.z, dot);
                dot = __dp4a(q.q[7], b.w, dot);
                acc[r] = fmaf((float)dot, wd * hds[r][u], acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < TM; ++r) {
        if (r < cnt) {
            float v = acc[r];
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (l4 == 0) y[(size_t)(p0 + r) * D + n] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) ink_moe_down_tree_ad_l(
    ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    moeg::moe_down_tree_ad_dp4a<17>(w, hq, hd, tiles + 128, ntiles + 1, y);
}

extern "C" __global__ void __launch_bounds__(128, 4) ink_moe_gate_up_tree_ad_m16(
    ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd, float beta, float lb) {
    moe_gemm<true, true, true, false, true>(w, xq, xd, alist, tiles + 128, ntiles + 1, hq, hd, nullptr, beta, lb);
}

extern "C" __global__ void __launch_bounds__(128, 4) ink_moe_down_tree_ad_m16(
    ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    moe_gemm<false, true, true, false, true>(w, hq, hd, nullptr, tiles + 128, ntiles + 1, nullptr, nullptr, y, 0, 0);
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_gate_up_tree_ad_u(
    ExpW W, const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ alist,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, int8_t* __restrict__ hq, float* __restrict__ hd,
    float beta, float lb) {
    using namespace moeg;
    constexpr int TM = 8;
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    __shared__ __align__(16) int8_t xs[TM][D];
    __shared__ float xds[TM][D / 32];
    __shared__ int16_t xsum16[TM][D / 16];
    __shared__ int rowsrc[TM];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 3, l8 = lane & 7;
    if (tid < cnt) rowsrc[tid] = alist[p0 + tid];
    const int fl = 2 * warp + (sg >> 1), is_up = sg & 1;
    const size_t wrow = (size_t)e * 2 * F + (size_t)is_up * F + blockIdx.x * 16 + fl;
    const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q4_K, W.qs, W.sc, wrow, D);

    Q4KHalf rbuf[3];
    rbuf[0] = q4k_load_half(rp, 0, l8);
    rbuf[1] = q4k_load_half(rp, 1, l8);
    rbuf[2] = q4k_load_half(rp, 2, l8);
    __syncthreads();

    const int ng = cnt * (D / 32);
    for (int idx = tid; idx < ng; idx += 256) {
        const int r = idx / (D / 32), u = idx - r * (D / 32);
        const int src = rowsrc[r];
        const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)src * D) + 2 * u;
        const int4 a = xp[0], b = xp[1];
        const int us = u ^ ((u >> 2) & 1);
        reinterpret_cast<int4*>(xs[r])[2 * us] = a;
        reinterpret_cast<int4*>(xs[r])[2 * us + 1] = b;
        xsum16[r][2 * u] = (int16_t)dp4a_sum4(a);
        xsum16[r][2 * u + 1] = (int16_t)dp4a_sum4(b);
        xds[r][u] = xd[(size_t)src * (D / 32) + u];
    }
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = 0.0f;

    const int half16 = l8 & 1, swz = (l8 >> 2) & 1;
    constexpr uint32_t nib = 0x0f0f0f0fu;
#pragma unroll
    for (int sb = 0; sb < D / 256; ++sb) {
        const Q4KHalf w = rbuf[sb % 3];
        if (sb + 3 < D / 256) rbuf[sb % 3] = q4k_load_half(rp, sb + 3, l8);
        const float d_sb = cdc::h2f(w.dm & 0xffff), m_sb = cdc::h2f(w.dm >> 16);
        const float d0 = d_sb * (float)(w.sm & 0xff), m0 = m_sb * (float)((w.sm >> 8) & 0xff);
        const float d1 = d_sb * (float)((w.sm >> 16) & 0xff), m1 = m_sb * (float)(w.sm >> 24);
        const int g0 = sb * 8 + (l8 & ~1), g1 = g0 + 1;
        const int gs0 = g0 ^ swz, gs1 = g1 ^ swz;
        {
            const int q0 = (int)(w.q.x & nib), q1 = (int)(w.q.y & nib), q2 = (int)(w.q.z & nib), q3 = (int)(w.q.w & nib);
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs0 + half16];
                    int dot = __dp4a(q0, a.x, 0);
                    dot = __dp4a(q1, a.y, dot);
                    dot = __dp4a(q2, a.z, dot);
                    dot = __dp4a(q3, a.w, dot);
                    acc[r] = fmaf(xds[r][g0], fmaf((float)dot, d0, -m0 * (float)xsum16[r][2 * g0 + half16]), acc[r]);
                }
            }
        }
        {
            const int q0 = (int)((w.q.x >> 4) & nib), q1 = (int)((w.q.y >> 4) & nib), q2 = (int)((w.q.z >> 4) & nib), q3 = (int)((w.q.w >> 4) & nib);
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                if (r < cnt) {
                    const int4 a = reinterpret_cast<const int4*>(xs[r])[2 * gs1 + half16];
                    int dot = __dp4a(q0, a.x, 0);
                    dot = __dp4a(q1, a.y, dot);
                    dot = __dp4a(q2, a.z, dot);
                    dot = __dp4a(q3, a.w, dot);
                    acc[r] = fmaf(xds[r][g1], fmaf((float)dot, d1, -m1 * (float)xsum16[r][2 * g1 + half16]), acc[r]);
                }
            }
        }
    }

    __syncthreads();
    float (*hv)[16] = reinterpret_cast<float (*)[16]>(xs);
    const float sc = W.scale ? W.scale[e] : 1.0f;
#pragma unroll
    for (int r = 0; r < TM; ++r) {
        if (r < cnt) {
            float v = acc[r];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float up = __shfl_sync(0xffffffffu, v, lane | 8) * sc;
            if ((lane & 15) == 0) {
                const float gt = v * sc;
                const float a = beta * tanhf(gt / beta) * (1.0f / (1.0f + __expf(-gt)));
                hv[r][fl] = a * (lb * tanhf(up / lb));
            }
        }
    }
    __syncthreads();
    if (warp < cnt) {
        const float v = hv[warp][lane & 15];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        if (lane < 16) hq[(size_t)(p0 + warp) * F + blockIdx.x * 16 + lane] = amax == 0.0f ? 0 : (int8_t)__float2int_rn(v / d);
        if (lane == 0) hd[(size_t)(p0 + warp) * (F / 16) + blockIdx.x] = d;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) ink_moe_down_tree_ad_u(
    ExpW W, const int8_t* __restrict__ hq, const float* __restrict__ hd,
    const int4* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ y) {
    using namespace moeg;
    constexpr int TM = 8;
    const int tile_index = blockIdx.y;
    if (tile_index >= ntiles[0]) return;
    const int4 tl = tiles[tile_index];
    const int e = tl.x, p0 = tl.y, cnt = tl.z;
    if (W.erange && (e < (W.erange & 0xffff) || e >= (W.erange >> 16))) return;

    __shared__ __align__(16) int8_t hs[TM][F];
    __shared__ float hds[TM][F / 16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sg = lane >> 2, l4 = lane & 3;
    const int n = blockIdx.x * 64 + warp * 8 + sg;
    const cdc::RowP rp = cdc::rowp(cdc::SPLIT + cdc::Q5_0, W.qs, W.sc, (size_t)e * D + n, F);

    cdc::Q50Raw rbuf[3];
    rbuf[0] = cdc::q50_load(rp, l4);
    rbuf[1] = cdc::q50_load(rp, 4 + l4);
    rbuf[2] = cdc::q50_load(rp, 8 + l4);

    const int n16 = cnt * (F / 16);
    for (int idx = tid; idx < n16; idx += 256) {
        const int r = idx / (F / 16), c = idx - r * (F / 16);
        reinterpret_cast<int4*>(hs[r])[c] = reinterpret_cast<const int4*>(hq + (size_t)(p0 + r) * F)[c];
        hds[r][c] = hd[(size_t)(p0 + r) * (F / 16) + c];
    }
    __syncthreads();

    float acc[TM];
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r] = 0.0f;

#pragma unroll
    for (int mb = 0; mb < F / 128; ++mb) {
        const int u = mb * 4 + l4;
        const cdc::Q50Raw w = rbuf[mb % 3];
        if (mb + 3 < F / 128) rbuf[mb % 3] = cdc::q50_load(rp, u + 12);
        const cdc::G32 q = cdc::q50_decode(w);
        const float wd = q.s0;
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            if (r < cnt) {
                const int4 a = reinterpret_cast<const int4*>(hs[r])[2 * u];
                const int4 b = reinterpret_cast<const int4*>(hs[r])[2 * u + 1];
                int lo = __dp4a(q.q[0], a.x, 0);
                lo = __dp4a(q.q[1], a.y, lo);
                lo = __dp4a(q.q[2], a.z, lo);
                lo = __dp4a(q.q[3], a.w, lo);
                int hi = __dp4a(q.q[4], b.x, 0);
                hi = __dp4a(q.q[5], b.y, hi);
                hi = __dp4a(q.q[6], b.z, hi);
                hi = __dp4a(q.q[7], b.w, hi);
                acc[r] = fmaf((float)lo, wd * hds[r][2 * u], fmaf((float)hi, wd * hds[r][2 * u + 1], acc[r]));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < TM; ++r) {
        if (r < cnt) {
            float v = acc[r];
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (l4 == 0) y[(size_t)(p0 + r) * D + n] = v;
        }
    }
}

INK_EXTERN void __launch_bounds__(128, 2) ink_moe_gate_up_g_q3_3090(ExpW w, ink3090::Q8 x, const int* alist,
    const int4* tiles, const int* ntiles, ink3090::Q8Out h, float beta, float lb) {
    moe_gemm<true, false, false, true>(w, x.quant, x.scales, alist, tiles, ntiles, h.quant, h.scales, nullptr, beta, lb);
}

INK_EXTERN void __launch_bounds__(128, 2) ink_moe_down_g_q3_3090(ExpW w, ink3090::Q8 h, const int4* tiles,
    const int* ntiles, float* y) {
    moe_gemm<false, false, false, true>(w, h.quant, h.scales, nullptr, tiles, ntiles, nullptr, nullptr, y, 0, 0);
}

INK_EXTERN void __launch_bounds__(128, 2) ink_moe_gate_up_tree_q3_3090(ExpW w, ink3090::Q8 x, const int* alist,
    const int4* tiles, const int* ntiles, ink3090::Q8Out h, float beta, float lb) {
    const int count = *ntiles;
    for (int tile = blockIdx.y; tile < count; tile += gridDim.y) {
        moe_gemm<true, false, true, true>(w, x.quant, x.scales, alist, tiles, ntiles, h.quant, h.scales, nullptr, beta, lb, tile);
        __syncthreads();
    }
}

INK_EXTERN void __launch_bounds__(128, 2) ink_moe_down_tree_q3_3090(ExpW w, ink3090::Q8 h, const int4* tiles,
    const int* ntiles, float* y) {
    const int count = *ntiles;
    for (int tile = blockIdx.y; tile < count; tile += gridDim.y) {
        moe_gemm<false, false, true, true>(w, h.quant, h.scales, nullptr, tiles, ntiles, nullptr, nullptr, y, 0, 0, tile);
        __syncthreads();
    }
}

INK_EXTERN void ink_moe_combine(const float* __restrict__ y, const int* __restrict__ inv, const int* __restrict__ sel,
                                const float* __restrict__ wts, const float* __restrict__ escale, float* __restrict__ ysum, int D, int top_k) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (n >= D) return;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= top_k) break;
        const int a = top_k * t + k;
        s = fmaf(wts[a] * (escale ? escale[sel[a]] : 1.0f), y[(size_t)inv[a] * D + n], s);
    }
    ysum[(size_t)t * D + n] = s;
}

INK_EXTERN void __launch_bounds__(64, 8) ink_moe_combine_conv_tree(
    const float* __restrict__ ya, const int* __restrict__ inv, const int* __restrict__ sel,
    const float* __restrict__ wts, const float* __restrict__ escale,
    const float* __restrict__ cw, const float* __restrict__ state,
    float* __restrict__ resid, float* __restrict__ staged,
    const int* __restrict__ parent, int D, int top_k, int T) {
    __shared__ int par[17];
    __shared__ int inv_s[17 * 8];
    __shared__ float ew_s[17 * 8];
    __shared__ float yv_s[17][64];
    const int tid = threadIdx.x;
    if (tid < T) par[tid] = parent[tid];
    const int A = T * top_k;
    for (int a = tid; a < A; a += 64) {
        inv_s[a] = inv[a];
        ew_s[a] = wts[a] * (escale ? escale[sel[a]] : 1.0f);
    }
    __syncthreads();
    const int c = blockIdx.x * 64 + tid;
    if (c >= D) return;
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= top_k) break;
            const int a = t * top_k + k;
            s = fmaf(ew_s[a], ya[(size_t)inv_s[a] * D + c], s);
        }
        yv_s[t][tid] = s;
        if (staged) staged[(size_t)t * D + c] = s;
    }
    const float4 wc = __ldg(reinterpret_cast<const float4*>(cw + (size_t)c * 4));
    const float st0 = state[c], st1 = state[D + c], st2 = state[2 * D + c];
    auto at = [&](int idx) -> float {
        return idx >= 0 ? yv_s[idx][tid] : (idx == -1 ? st2 : idx == -2 ? st1 : st0);
    };
    const float inv_s5 = rsqrtf(5.0f);
    for (int t = 0; t < T; ++t) {
        const int p1 = par[t];
        const int p2 = p1 >= 0 ? par[p1] : p1 - 1;
        const int p3 = p2 >= 0 ? par[p2] : p2 - 1;
        const float v = yv_s[t][tid];
        const float y = at(p3) * wc.x + at(p2) * wc.y + at(p1) * wc.z + v * wc.w;
        resid[(size_t)t * D + c] += (v + y) * inv_s5;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Small SIMT GEMM for the low-rank / small-N prefill matmuls (loop controls, router):
//   Y[t][n] = (acc ? Y[t][n] : 0) + rs[t] * sum_k X[t][k] W[n][k]     (rs optional, W f32 (wt 0) or f16 (wt 1))
// Tile 64 x 64, K step 16, 256 threads of 4 x 4 outputs. K % (16 * gridDim.z) == 0.
// Split K (gridDim.z = S > 1): raw partials go to part[z][T][N]; ink_sgemm_reduce sums them in a fixed order.
INK_EXTERN void __launch_bounds__(256, 2) ink_sgemm(const float* __restrict__ X, int ldx, const void* __restrict__ Wv, int ldw, int wt,
                                                 float* __restrict__ Y, int ldy, const float* __restrict__ rs, int acc, int T, int N, int K,
                                                 float* __restrict__ part, const __half* __restrict__ wsc) {
    __shared__ float xs[16][68], ws[16][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int t0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float c[4][4] = {};
    // loader: row lr = tid / 4 (0..63), k quad lq = tid % 4
    const int lr = tid >> 2, lq = (tid & 3) * 4;
    const int kspan = K / gridDim.z, kbeg = blockIdx.z * kspan;
    for (int k0 = kbeg; k0 < kbeg + kspan; k0 += 16) {
        float4 xv = make_float4(0, 0, 0, 0), wv = make_float4(0, 0, 0, 0);
        if (t0 + lr < T) xv = *reinterpret_cast<const float4*>(X + (size_t)(t0 + lr) * ldx + k0 + lq);
        if (n0 + lr < N) {
            if (wsc) {
                const size_t wi = size_t(n0 + lr) * ldw + k0 + lq;
                const float2 a = __half22float2(split_q8_half2(Wv, wsc, wi));
                const float2 b = __half22float2(split_q8_half2(Wv, wsc, wi + 2));
                wv = make_float4(a.x, a.y, b.x, b.y);
            } else if (wt == 0) {
                wv = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(Wv) + (size_t)(n0 + lr) * ldw + k0 + lq));
            } else {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(Wv) + (size_t)(n0 + lr) * ldw + k0 + lq));
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                wv = make_float4(a.x, a.y, b.x, b.y);
            }
        }
        __syncthreads();
        xs[lq][lr] = xv.x; xs[lq + 1][lr] = xv.y; xs[lq + 2][lr] = xv.z; xs[lq + 3][lr] = xv.w;
        ws[lq][lr] = wv.x; ws[lq + 1][lr] = wv.y; ws[lq + 2][lr] = wv.z; ws[lq + 3][lr] = wv.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) c[i][j] = fmaf(av[i], bv[j], c[i][j]);
        }
    }
    if (gridDim.z > 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = t0 + ty * 4 + i;
            if (t >= T) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + tx * 4 + j;
                if (n < N) part[((size_t)blockIdx.z * T + t) * N + n] = c[i][j];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty * 4 + i;
        if (t >= T) continue;
        const float s = rs ? rs[t] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx * 4 + j;
            if (n >= N) continue;
            float* y = Y + (size_t)t * ldy + n;
            *y = (acc ? *y : 0.0f) + s * c[i][j];
        }
    }
}

// inv[t] = rsqrt(mean(X[t]^2) + eps), one block per row
INK_EXTERN void ink_rowrms(const float* __restrict__ X, int ld, int n, float* __restrict__ inv, float eps) {
    const float* x = X + (size_t)blockIdx.x * ld;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    ss = block_sum(ss);
    if (threadIdx.x == 0) inv[blockIdx.x] = rsqrtf(ss / n + eps);
}

// loop control output: out = (1 - tanh(fa)) c + tanh(ga) m, elementwise over n values
INK_EXTERN void ink_ctrl_combine(const float* __restrict__ ga, const float* __restrict__ fa, const float* __restrict__ c,
                                 const float* __restrict__ m, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (1.0f - tanhf(fa[i])) * c[i] + tanhf(ga[i]) * m[i];
}

// Y[t][n] = (acc ? Y : 0) + rs[t] * sum_z part[z][t][n], grid (ceil(T*N/256))
INK_EXTERN void ink_sgemm_reduce(const float* __restrict__ part, int S, float* __restrict__ Y, int ldy, const float* __restrict__ rs,
                                 int acc, int T, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int t = i / N, n = i - t * N;
    float v = 0.0f;
    for (int z = 0; z < S; ++z) v += part[(size_t)z * T * N + i];
    float* y = Y + (size_t)t * ldy + n;
    *y = (acc ? *y : 0.0f) + (rs ? rs[t] : 1.0f) * v;
}

INK_EXTERN void ink_tree_conv_commit(const float* __restrict__ kn, const float* __restrict__ vn,
    const float* __restrict__ an, const float* __restrict__ fn, float* __restrict__ state,
    const int* __restrict__ path) {
    const int len = path[0];
    if (!len) return;
    const int group = blockIdx.y, ch = group < 2 ? 1024 : 2304;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float* x = group == 0 ? kn : group == 1 ? vn : group == 2 ? an : fn;
    float* st = state + (group < 2 ? group * 3072 : 6144 + (group - 2) * 6912);
    float values[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int row = len - 3 + j;
        values[j] = row < 0 ? st[(3 + row) * ch + c] : x[(size_t)path[1 + row] * ch + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) st[j * ch + c] = values[j];
}

INK_EXTERN void ink_tree_kv_commit(const void* __restrict__ tk, const void* __restrict__ tv,
    void* __restrict__ kc, void* __restrict__ vc, int cap, int tcap, int fmt,
    const int* __restrict__ step, const int* __restrict__ path) {
    const int t = blockIdx.y, hv = blockIdx.x, b = threadIdx.x;
    if (t >= path[0]) return;
    const int row = (step[1] + t) % cap, src = path[1 + t];
    const int h = hv & 7, f = hv < 8 ? kv_kfmt(fmt) : kv_vfmt(fmt);
    const KvPlanes dst = kv_planes(hv < 8 ? kc : vc, f, cap, h);
    const KvPlanes tmp = kv_planes(hv < 8 ? tk : tv, f, tcap, h);
    const int qb = f == 0 ? 256 : f == 3 ? 128 : 64;
    const int hb = f == 1 ? 32 : f == 4 ? 16 : 0;
    if (b < qb / 4) reinterpret_cast<uint32_t*>(dst.q)[row * (qb / 4) + b] =
        reinterpret_cast<const uint32_t*>(tmp.q)[src * (qb / 4) + b];
    if (b < hb / 4) reinterpret_cast<uint32_t*>(dst.hi)[row * (hb / 4) + b] =
        reinterpret_cast<const uint32_t*>(tmp.hi)[src * (hb / 4) + b];
    if (f != 0 && b < 4) dst.sc[row * 4 + b] = tmp.sc[src * 4 + b];
}

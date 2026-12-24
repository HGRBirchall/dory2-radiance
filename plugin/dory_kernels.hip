/* dory_kernels -- the ops Dory 2.0 (arch dory2) needs beyond radiance's own. bf16 activations,
 * f32 arithmetic, one rounding at each output. gfx1201, wave32. */
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_plugin.h"

typedef unsigned short u16;
#define FI __device__ __forceinline__
FI float up(u16 h) { return __uint_as_float((unsigned)h << 16); }
FI u16 dn(float f) {               /* nearest even */
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
FI float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
FI float sigm(float x) { return 1.f / (1.f + expf(-x)); }
FI float wsum(float v) {           /* sum over the 32 lanes of a wave */
    v += __shfl_xor(v, 1); v += __shfl_xor(v, 2); v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 8); v += __shfl_xor(v, 16);
    return v;
}
#define WG 256
/* Sum of one partial a thread over the 256-thread group. */
FI float gsum(float v, float* sh) {
    const int w = threadIdx.x >> 5;
    v = wsum(v);
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < WG / 32; ++i) s += sh[i];
    return s;
}

/* y = rms(x) * gain + shift [+ inj * mix]; shift, inj/mix optional */
__global__ __launch_bounds__(WG) void k_pre(const u16* x, long long ldx, const float* gain, const float* shift,
        const u16* add, long long lda, const u16* inj, long long ldi, const float* mix,
        u16* y, long long ldy, int n, float eps) {
    __shared__ float sh[WG / 32];
    const long long r = blockIdx.x;
    x += r * ldx; y += r * ldy;
    if (add) add += r * lda;
    if (inj) inj += r * ldi;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += WG) { float v = up(x[i]); if (add) v = up(dn(v + up(add[i]))); ss += v * v; }
    const float k = 1.f / sqrtf(gsum(ss, sh) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += WG) {
        float v = up(x[i]);
        if (add) v = up(dn(v + up(add[i])));
        v = v * k * gain[i];
        if (shift) v += shift[i];
        if (inj) v += up(inj[i]) * mix[i];
        y[i] = dn(v);
    }
}
/* op 0: y = x * w;  1: y = a + x * w;  2: y = a + x;  3: y = relu(x)^2;
 * op 4: y = a + sigmoid(u + b) * w * (x - a) */
__global__ __launch_bounds__(WG) void k_elem(int op, const u16* a, long long lda, const u16* x, long long ldx,
        const u16* u, long long ldu, const float* w, const float* b, u16* y, long long ldy, int n, int span) {
    const int per = (n + span - 1) / span, c0 = (blockIdx.x % per) * span;
    const long long r = blockIdx.x / per;
    n = min(n, c0 + span);
    if (a) a += r * lda;
    if (u) u += r * ldu;
    x += r * ldx; y += r * ldy;
    for (int i = c0 + threadIdx.x; i < n; i += WG) {
        float v = up(x[i]);
        if (op == 0) v *= w[i];
        else if (op == 1) v = up(a[i]) + v * w[i];
        else if (op == 2) v = up(a[i]) + v;
        else if (op == 3) { v = v > 0.f ? v * v : 0.f; }
        else { const float s = up(a[i]); v = s + sigm(up(u[i]) + b[i]) * w[i] * (v - s); }
        y[i] = dn(v);
    }
}
/* y = rmsnorm_g(silu(z) * o) * w over groups of g columns */
__global__ __launch_bounds__(128) void k_gate(const u16* z, long long ldz, const u16* o, long long ldo,
        const float* w, u16* y, long long ldy, int g, int ng, float eps) {
    __shared__ float sh[4];
    const long long r = blockIdx.x / ng;
    const int c = (blockIdx.x % ng) * g;
    z += r * ldz + c; o += r * ldo + c; y += r * ldy + c; w += c;
    float ss = 0;
    for (int i = threadIdx.x; i < g; i += 128) { const float zv = up(z[i]); const float v = zv * sigm(zv) * up(o[i]); ss += v * v; }
    ss = wsum(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float k = 1.f / sqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / (float)g + eps);
    for (int i = threadIdx.x; i < g; i += 128) { const float zv = up(z[i]); y[i] = dn(zv * sigm(zv) * up(o[i]) * k * w[i]); }
}

/* The gated DeltaProduct with HV value heads of 32 sharing HK key heads of 64, m Householder
 * steps a token. Row layout [v: m,HV,32 | k: m,HK,64 | q: HK,64]; ab [a: HV | b: m,HV]. One wave a
 * (sequence, head): lane e holds S[e][0..63] in registers. Sequential in the token, so decode and
 * prefill share the code.
 *
 * Without a scratch slot (prefill, or a deployment that does not speculate) the state after the last
 * row goes to column 0. Verifying (num_accepted given and the row has a scratch slot, column 3), it
 * is ref_gdp's anchor form: column 0 holds the state before the last step's rows and the scratch one
 * record a row (decay exponent; per step k^, v, beta); this step replays the accepted records onto
 * column 0, commits that, then runs its own rows and records them. A zeroed record replays as the
 * identity, which is what the first decode after a prefill finds. */
#define GDP_M 3
#define GDP_REC (1 + GDP_M * (64 + 32 + 1))          /* 292 */
#define GDP_TMAX (2048 / GDP_REC)                    /* 7 rows a verify */
struct GdpArg {
    const u16 *c, *ab; long long ldc, ldab;
    const float *alog, *dtb; float* st; long long s_slot, s_head;
    const int *idx; long long ldidx; const int *cu, *acc, *init;
    u16* o; long long ldo; int HV, HK, nslot, form; float scale, eps;
};
/* S <- S * f, then one Householder step with the unit key k: S += beta (v - S k) k^T, lane e's row */
FI void gdp_step(float* S, const float* k, float v, float beta, float f) {
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 64; ++d) dot += S[d] * k[d];
    const float dl = beta * (v - dot * f);
#pragma unroll
    for (int d = 0; d < 64; ++d) S[d] = S[d] * f + dl * k[d];
}
__global__ __launch_bounds__(32) void k_gdp(GdpArg A) {
    const int s = blockIdx.x / A.HV, h = blockIdx.x % A.HV, e = threadIdx.x, hk = h / (A.HV / A.HK);
    const int slot = A.idx[s * A.ldidx], fs = A.form ? A.idx[s * A.ldidx + 3] : slot;
    const int t0 = A.cu[s], t1 = A.cu[s + 1];
    if (t1 <= t0) return;
    if (slot < 0 || fs < 0 || slot >= A.nslot || fs >= A.nslot || (A.form && t1 - t0 > GDP_TMAX)) {
        for (int t = t0; t < t1; ++t) A.o[t * A.ldo + h * 32 + e] = 0;
        return;
    }
    float S[64];
    float* p = A.st + slot * A.s_slot + h * A.s_head + e * 64;
    float* rec = A.st + fs * A.s_slot + h * A.s_head;
    const bool warm = !A.init || A.init[s] != 0;
#pragma unroll
    for (int d = 0; d < 64; ++d) S[d] = warm ? p[d] : 0.f;
    if (A.form) {
        int na = warm ? A.acc[s] : 0;
        if (na > GDP_TMAX) na = GDP_TMAX;
        for (int i = 0; i < na; ++i) {
            const float* r = rec + i * GDP_REC;
            float f = expf(r[0]);
            for (int j = 0; j < GDP_M; ++j) {
                const float* q = r + 1 + j * 97;
                float k[64];
#pragma unroll
                for (int d = 0; d < 64; ++d) k[d] = q[d];
                gdp_step(S, k, q[64 + e], q[96], f);
                f = 1.f;
            }
        }
#pragma unroll
        for (int d = 0; d < 64; ++d) p[d] = S[d];
        __syncthreads();                             /* every lane has read the records */
    }
    const float ea = expf(A.alog[h]), db = A.dtb[h];
    const int VD = A.HV * 32, KD = A.HK * 64;
    for (int t = t0; t < t1; ++t) {
        const u16* row = A.c + t * A.ldc;
        const u16* ab = A.ab + t * A.ldab;
        float* r = rec + (t - t0) * GDP_REC;
        const float g = -ea * softplus(up(ab[h]) + db);
        if (A.form && e == 0) r[0] = g;
        float f = expf(g);
        for (int j = 0; j < GDP_M; ++j) {
            const u16* kp = row + GDP_M * VD + j * KD + hk * 64;
            float k[64], ss = 0.f;
#pragma unroll
            for (int d = 0; d < 64; ++d) { k[d] = up(kp[d]); ss += k[d] * k[d]; }
            const float rn = 1.f / sqrtf(ss + A.eps);
#pragma unroll
            for (int d = 0; d < 64; ++d) k[d] *= rn;
            const float bt = sigm(up(ab[A.HV + j * A.HV + h])), v = up(row[j * VD + h * 32 + e]);
            if (A.form) {
                float* q = r + 1 + j * 97;
                q[2 * e] = up(kp[2 * e]) * rn; q[2 * e + 1] = up(kp[2 * e + 1]) * rn;
                q[64 + e] = v;
                if (e == 0) q[96] = bt;
            }
            gdp_step(S, k, v, bt, f);
            f = 1.f;
        }
        const u16* qp = row + GDP_M * (VD + KD) + hk * 64;
        float ss = 0.f, acc = 0.f;
#pragma unroll
        for (int d = 0; d < 64; ++d) { const float q = up(qp[d]); ss += q * q; acc += S[d] * q; }
        A.o[t * A.ldo + h * 32 + e] = dn(acc * A.scale / sqrtf(ss + A.eps));
    }
    if (!A.form)
#pragma unroll
        for (int d = 0; d < 64; ++d) p[d] = S[d];
}

/* ------------------------------------------------------------------ self-drafting
 * One row a sequence. Round 0 reads the state at the committed end from a cache slot; every round
 * leaves the state after its row in a scratch, which the next one reads. */
__global__ __launch_bounds__(32) void k_gdp1(const u16* c, long long ldc, const u16* ab, const float* alog, const float* dtb, long long ldab,
        const float* st, long long s_slot, long long s_head, const int* idx, long long ldidx, const int* na, float* scr,
        u16* o, long long ldo, int HV, int HK, int nslot, float scale, float eps) {
    const int s = blockIdx.x / HV, h = blockIdx.x % HV, e = threadIdx.x, hk = h / (HV / HK);
    float* q = scr + (long long)(s * HV + h) * 2048 + e * 64;
    float S[64];
    if (st) {
        const int slot = idx[s * ldidx], fs = ldidx >= 4 ? idx[s * ldidx + 3] : -1;
        const bool ok = slot >= 0 && slot < nslot;
        const float* p = st + (ok ? slot : 0) * s_slot + h * s_head + e * 64;
#pragma unroll
        for (int d = 0; d < 64; ++d) S[d] = ok ? p[d] : 0.f;
        if (ok && fs >= 0 && fs < nslot) {
            const float* rec = st + fs * s_slot + h * s_head;
            const int n = min(na[s], GDP_TMAX);
            for (int i = 0; i < n; ++i) {
                const float* r = rec + i * GDP_REC;
                float f = expf(r[0]);
                for (int j = 0; j < GDP_M; ++j) {
                    const float* w = r + 1 + j * 97;
                    float k[64];
#pragma unroll
                    for (int d = 0; d < 64; ++d) k[d] = w[d];
                    gdp_step(S, k, w[64 + e], w[96], f);
                    f = 1.f;
                }
            }
        }
    } else {
#pragma unroll
        for (int d = 0; d < 64; ++d) S[d] = q[d];
    }
    const int VD = HV * 32, KD = HK * 64;
    const u16 *row = c + s * ldc, *a = ab + s * ldab;
    float f = expf(-expf(alog[h]) * softplus(up(a[h]) + dtb[h]));
    for (int j = 0; j < GDP_M; ++j) {
        const u16* kp = row + GDP_M * VD + j * KD + hk * 64;
        float k[64], ss = 0.f;
#pragma unroll
        for (int d = 0; d < 64; ++d) { k[d] = up(kp[d]); ss += k[d] * k[d]; }
        const float rn = 1.f / sqrtf(ss + eps);
#pragma unroll
        for (int d = 0; d < 64; ++d) k[d] *= rn;
        gdp_step(S, k, up(row[j * VD + h * 32 + e]), sigm(up(a[HV + j * HV + h])), f);
        f = 1.f;
    }
    const u16* qp = row + GDP_M * (VD + KD) + hk * 64;
    float ss = 0.f, acc = 0.f;
#pragma unroll
    for (int d = 0; d < 64; ++d) { const float v = up(qp[d]); ss += v * v; acc += S[d] * v; q[d] = S[d]; }
    o[s * ldo + h * 32 + e] = dn(acc * scale / sqrtf(ss + eps));
}
/* silu of a width-4 causal convolution's one row; the cache's window ends at entry na + 1. */
__global__ __launch_bounds__(WG) void k_conv1(const u16* x, long long ldx, const u16* w, long long ldw, const u16* cs, long long s_slot,
        long long s_ch, int nslot, int nent, const int* idx, const int* na, u16* scr, u16* y, long long ldy, int n) {
    const int per = (n + 1023) / 1024, s = blockIdx.x / per, c0 = (blockIdx.x % per) * 1024, end = min(n, c0 + 1024);
    const int slot = cs ? idx[s] : 0, off = cs ? min(max(na[s], 1) - 1, nent - 3) : 0;
    const bool ok = slot >= 0 && slot < nslot;
    x += s * ldx; y += s * ldy; scr += (long long)s * n * 3;
    for (int i = c0 + threadIdx.x; i < end; i += WG) {
        u16 h[4];
        const u16* p = cs ? cs + (ok ? slot : 0) * s_slot + i * s_ch + off : scr + i * 3;
        for (int j = 0; j < 3; ++j) h[j] = cs && !ok ? 0 : p[j];
        h[3] = x[i];
        float v = 0.f;
        for (int j = 0; j < 4; ++j) v += up(h[j]) * up(w[i * ldw + j]);
        y[i] = dn(v * sigm(v));
        for (int j = 0; j < 3; ++j) scr[i * 3 + j] = h[j + 1];
    }
}
/* What the query needs of the trunk step, by recurrent slot: where its rows began, whether they were
 * recorded for replay; and its accepted counts for the context pass, by row. */
__global__ void k_note(int n, int form, const int* ctx, const int* idx, long long ldidx, const int* acc, int* base, int* kind, int* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (acc) keep[i] = acc[i];
    const int s = idx[i * ldidx];
    if (s >= 0) { base[s] = ctx[i]; kind[s] = form; }
}
struct RoundArg {
    const int *tok, *prop; long long ldp; const int *ctx, *idx; long long ldidx; const int *base, *kind, *sT, *uT, *sD, *uD;
    int *otok, *ona, *ocu, *osT, *ouT, *osD, *ouD; int S, block, r;
};
__global__ void k_round(RoundArg A) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s > A.S) return;
    A.ocu[s] = s;
    if (s == A.S) return;
    const int row = s * A.block + A.r, sl = A.idx[s * A.ldidx];
    A.otok[s] = A.r ? A.prop[s * A.ldp + A.r - 1] : A.tok[row];
    A.ona[s] = sl >= 0 && A.kind[sl] ? A.ctx[s] - A.base[sl] : 1;
    A.osT[s] = A.sT[row]; A.osD[s] = A.sD[row];
    A.ouT[s] = A.uT[s] - A.block + A.r + 1; A.ouD[s] = A.uD[s] - A.block + A.r + 1;
}
__global__ void k_put(const int* idx, long long ldi, int* prop, long long ldp, int S, int r) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < S) prop[s * ldp + r] = idx[s * ldi];
}
/* The eight largest of a row, best first (the lower id wins a tie). */
__global__ __launch_bounds__(WG) void k_top8(const float* x, long long ldx, int n, int* idx, long long ldi, float* val, long long ldv) {
    __shared__ float sv[WG / 32]; __shared__ int si[WG / 32];
    const long long r = blockIdx.x;
    x += r * ldx; idx += r * ldi; val += r * ldv;
    float v[8]; int id[8];
    for (int j = 0; j < 8; ++j) { v[j] = -INFINITY; id[j] = -1; }
    for (int i = threadIdx.x; i < n; i += WG) {
        float a = x[i]; int b = i;
        if (!(a > v[7])) continue;
        for (int j = 0; j < 8; ++j)
            if (a > v[j] || (a == v[j] && id[j] >= 0 && b < id[j])) { const float tv = v[j]; const int ti = id[j]; v[j] = a; id[j] = b; a = tv; b = ti; }
    }
    int at = 0;
    for (int k = 0; k < 8; ++k) {
        float bv = at < 8 ? v[at] : -INFINITY; int bi = at < 8 ? id[at] : -1;
        for (int m = 1; m < 32; m <<= 1) {
            const float ov = __shfl_xor(bv, m); const int oi = __shfl_xor(bi, m);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
        __syncthreads();
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < WG / 32; ++w)
            if (si[w] >= 0 && (bi < 0 || sv[w] > bv || (sv[w] == bv && si[w] < bi))) { bv = sv[w]; bi = si[w]; }
        if (at < 8 && id[at] == bi) ++at;
        if (threadIdx.x == 0) { idx[k] = bi; val[k] = bv; }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ fused forms for a few rows
 * The bytes of the ops they stand for, up to the order of a sum: the norm, the loop adapter and the
 * rotated int8 quantiser (had_quant_act_i8g: a 128-wide Hadamard, a scale a group) in two launches,
 * and the quantiser in the producer's launch for the MLP and the mixer. */
/* One thread a column of a group of G: rotates v, writes the code and, from one lane, the scale. */
FI void had_quant(float v, int G, float* sh, float* mx, signed char* q, float* s) {
    const int t = threadIdx.x, w = (t >> 5) & 3, base = t & ~127, l = t & 31;
    for (int h = 1; h < 32; h <<= 1) { const float o = __shfl_xor(v, h); v = (l & h) ? o - v : v + o; }
    sh[t] = v;
    __syncthreads();
    v = 0.f;
    for (int k = 0; k < 4; ++k) { const float o = sh[base + k * 32 + l]; v += (__popc(k & w) & 1) ? -o : o; }
    float m = fabsf(v);
    for (int h = 1; h < 32; h <<= 1) m = fmaxf(m, __shfl_xor(m, h));
    if (l == 0) mx[t >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int k = 0; k < G / 32; ++k) m = fmaxf(m, mx[k]);
    const float sc = m > 0.f ? m * (1.f / 127.f) : 1.f;
    q[t] = (signed char)(int)rintf(fminf(fmaxf(v * (1.f / sc), -127.f), 127.f));
    if (t == 0) *s = sc;
}
/* d = (down @ rms(x) * gain + shift) * adapt, eight outputs a block; the norm's factor to kn. */
#define DOWN_N 8
__global__ __launch_bounds__(WG) void k_down(const u16* x, long long ldx, const float* gain, const float* shift, const u16* W, long long ldw,
        const float* ad, u16* d, long long ldd, float* kn, int n, int rank, float eps) {
    __shared__ float sh[WG / 32];
    __shared__ float so[WG / 32][DOWN_N];
    const int per = rank / DOWN_N, b = blockIdx.x % per;
    const long long r = blockIdx.x / per;
    x += r * ldx; W += (long long)b * DOWN_N * ldw;
    float ss = 0.f, acc[DOWN_N];
    for (int i = threadIdx.x; i < n; i += WG) { const float v = up(x[i]); ss += v * v; }
    const float k = 1.f / sqrtf(gsum(ss, sh) / (float)n + eps);
    if (b == 0 && threadIdx.x == 0) kn[r] = k;
#pragma unroll
    for (int o = 0; o < DOWN_N; ++o) acc[o] = 0.f;
    for (int i = 2 * threadIdx.x; i < n; i += 2 * WG) {
        const float y0 = up(dn(up(x[i]) * k * gain[i] + shift[i])), y1 = up(dn(up(x[i + 1]) * k * gain[i + 1] + shift[i + 1]));
#pragma unroll
        for (int o = 0; o < DOWN_N; ++o) {
            const unsigned w = *(const unsigned*)(W + o * ldw + i);
            acc[o] += __uint_as_float(w << 16) * y0 + __uint_as_float(w & 0xffff0000u) * y1;
        }
    }
#pragma unroll
    for (int o = 0; o < DOWN_N; ++o) { acc[o] = wsum(acc[o]); if ((threadIdx.x & 31) == 0) so[threadIdx.x >> 5][o] = acc[o]; }
    __syncthreads();
    if (threadIdx.x < DOWN_N) {
        float v = 0.f;
        for (int w = 0; w < WG / 32; ++w) v += so[w][threadIdx.x];
        const int o = b * DOWN_N + threadIdx.x;
        d[r * ldd + o] = dn(up(dn(v)) * ad[o]);
    }
}
/* y = rms(x) * gain [+ shift + up @ d], and its rotated int8 codes; one group a block. */
__global__ __launch_bounds__(256) void k_upq(const u16* x, long long ldx, const float* gain, const float* shift, const u16* W, long long ldw,
        const u16* d, long long ldd, const float* kn, u16* y, long long ldy, signed char* q, long long ldq, float* s, long long lds,
        int n, int rank, int G, float eps) {
    __shared__ float sh[256];
    __shared__ float mx[8];
    const int per = n / G, g = blockIdx.x % per, i = g * G + threadIdx.x;
    const long long r = blockIdx.x / per;
    x += r * ldx;
    float k, v;
    if (kn) k = kn[r];
    else {
        float ss = 0.f;
        for (int j = threadIdx.x; j < n; j += G) { const float a = up(x[j]); ss += a * a; }
        ss = wsum(ss);
        if ((threadIdx.x & 31) == 0) mx[threadIdx.x >> 5] = ss;
        __syncthreads();
        ss = 0.f;
        for (int w = 0; w < G / 32; ++w) ss += mx[w];
        k = 1.f / sqrtf(ss / (float)n + eps);
        __syncthreads();
    }
    v = up(x[i]) * k * gain[i];
    if (W) {
        const uint4 *wp = (const uint4*)(W + i * ldw), *dp = (const uint4*)(d + r * ldd);
        float a = 0.f;
        for (int c = 0; c < rank / 8; ++c) {
            const uint4 p = wp[c], e = dp[c];
#define PAIR(m) a += __uint_as_float(p.m << 16) * __uint_as_float(e.m << 16) + __uint_as_float(p.m & 0xffff0000u) * __uint_as_float(e.m & 0xffff0000u)
            PAIR(x); PAIR(y); PAIR(z); PAIR(w);
#undef PAIR
        }
        v = up(dn(v + shift[i])) + up(dn(a));
    }
    const u16 h = dn(v);
    y[r * ldy + i] = h;
    had_quant(up(h), G, sh, mx, q + r * ldq + g * G, s + r * lds + g);
}
__global__ __launch_bounds__(256) void k_reluq(const u16* x, long long ldx, signed char* q, long long ldq, float* s, long long lds, int n, int G) {
    __shared__ float sh[256];
    __shared__ float mx[8];
    const int per = n / G, g = blockIdx.x % per;
    const long long r = blockIdx.x / per;
    float v = up(x[r * ldx + g * G + threadIdx.x]);
    v = v > 0.f ? up(dn(v * v)) : 0.f;
    had_quant(v, G, sh, mx, q + r * ldq + g * G, s + r * lds + g);
}
/* The mixer's gate: a norm over ng columns, quantised in groups of G; one norm group a block. */
__global__ void k_gateq(const u16* z, long long ldz, const u16* o, long long ldo, const float* w, signed char* q, long long ldq, float* s, long long lds,
        int n, int ng, int G, float eps) {
    __shared__ float sh[256];
    __shared__ float mx[8];
    const int per = n / G, g = blockIdx.x % per, i = g * G + threadIdx.x, c0 = i / ng * ng;
    const long long r = blockIdx.x / per;
    z += r * ldz; o += r * ldo;
    /* a 256-wide code group may straddle two norm groups: each half sums its own */
    float ss = 0.f;
    for (int j = c0 + (threadIdx.x & 127); j < c0 + ng; j += 128) { const float zv = up(z[j]), v = zv * sigm(zv) * up(o[j]); ss += v * v; }
    ss = wsum(ss);
    if ((threadIdx.x & 31) == 0) mx[threadIdx.x >> 5] = ss;
    __syncthreads();
    const int hb = (threadIdx.x >> 7) * 4;
    ss = mx[hb] + mx[hb + 1] + mx[hb + 2] + mx[hb + 3];
    __syncthreads();
    const float zv = up(z[i]);
    had_quant(up(dn(zv * sigm(zv) * up(o[i]) / sqrtf(ss / (float)ng + eps) * w[i])), G, sh, mx, q + r * ldq + g * G, s + r * lds + g);
}

/* ------------------------------------------------------------------ host side */
namespace {
template <class T> T* ptr(const RadArgs* a, int i) { return i < a->n_t ? (T*)a->t[i].data : nullptr; }
long long ld(const RadArgs* a, int i) { return a->t[i].rank >= 2 ? a->t[i].stride[0] : 0; }
long long I(const RadArgs* a, const char* k, long long d = 0) { return rad_args_geti_or(a, k, d); }
bool bf(const RadArgs* a, int i) { return a->t[i].dtype == RAD_BF16; }
#define DONE return hipPeekAtLastError() == hipSuccess ? RAD_OK : RAD_E_INVAL
/* The row of a [rows, n] f32 table the op's `row` names. */
const float* tabrow(const RadArgs* a, int i, long long n) {
    const float* p = ptr<const float>(a, i);
    return p ? p + I(a, "row") * n : nullptr;
}
int l_pre(const RadArgs* a, RadStream s) {   /* x, gain, shift?, add?, inj?, mix? -> y */
    if (a->n_t < 7 || !a->t[0].data || !a->t[1].data || !a->t[6].data) return RAD_E_INVAL;
    if (!bf(a, 0) || !bf(a, 6) || a->t[1].dtype != RAD_F32) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n");
    if (M < 1) return RAD_E_SHAPE;
    k_pre<<<dim3(M), dim3(WG), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), tabrow(a, 1, n), tabrow(a, 2, n),
        ptr<const u16>(a, 3), a->t[3].data ? ld(a, 3) : 0, ptr<const u16>(a, 4), a->t[4].data ? ld(a, 4) : 0,
        tabrow(a, 5, n), ptr<u16>(a, 6), ld(a, 6), (int)n, (float)rad_args_getf_or(a, "eps", 1e-5));
    DONE;
}
int l_elem(const RadArgs* a, RadStream s) {  /* a?, x, u?, w?, b? -> y */
    if (a->n_t < 6 || !a->t[1].data || !a->t[5].data) return RAD_E_INVAL;
    if (!bf(a, 1) || !bf(a, 5)) return RAD_E_DTYPE;
    const long long M = a->t[1].shape[0], n = I(a, "n"), op = I(a, "kind");
    if (M < 1) return RAD_E_SHAPE;
    if (((op == 0 || op == 1 || op == 4) && !a->t[3].data) || ((op == 1 || op == 2 || op == 4) && !a->t[0].data) ||
        (op == 4 && (!a->t[2].data || !a->t[4].data))) return RAD_E_INVAL;
    const int span = M <= 32 ? 512 : (int)n;
    k_elem<<<dim3(M * ((n + span - 1) / span)), dim3(WG), 0, (hipStream_t)s>>>((int)op, ptr<const u16>(a, 0), a->t[0].data ? ld(a, 0) : 0,
        ptr<const u16>(a, 1), ld(a, 1), ptr<const u16>(a, 2), a->t[2].data ? ld(a, 2) : 0, tabrow(a, 3, n),
        ptr<const float>(a, 4), ptr<u16>(a, 5), ld(a, 5), (int)n, span);
    DONE;
}
int l_gate(const RadArgs* a, RadStream s) {  /* z, o, w -> y */
    if (a->n_t < 4) return RAD_E_INVAL;
    for (int i = 0; i < 4; ++i) if (!a->t[i].data) return RAD_E_INVAL;
    if (a->t[2].dtype != RAD_F32) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n"), g = I(a, "group");
    if (M < 1 || g < 1 || n % g) return RAD_E_SHAPE;
    k_gate<<<dim3(M * (n / g)), dim3(128), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), ptr<const u16>(a, 1),
        ld(a, 1), ptr<const float>(a, 2), ptr<u16>(a, 3), ld(a, 3), (int)g, (int)(n / g), (float)rad_args_getf_or(a, "eps", 1e-5));
    DONE;
}
int l_gdp(const RadArgs* a, RadStream s) {   /* c, ab, alog, dtb, state, idx, cu, acc?, init? -> o */
    if (a->n_t < 10) return RAD_E_INVAL;
    for (int i : { 0, 1, 2, 3, 4, 5, 6, 9 }) if (!a->t[i].data) return RAD_E_INVAL;
    const RadTensor &st = a->t[4], &cu = a->t[6], &ix = a->t[5];
    GdpArg A{};
    A.HV = (int)I(a, "heads"); A.HK = (int)I(a, "key_heads");
    if (I(a, "householder") != GDP_M) return RAD_E_SHAPE;
    if (!bf(a, 0) || !bf(a, 1) || !bf(a, 9) || a->t[2].dtype != RAD_F32 || a->t[3].dtype != RAD_F32 || st.dtype != RAD_F32) return RAD_E_DTYPE;
    if (st.rank != 4 || st.shape[1] != A.HV || st.shape[2] != 32 || st.shape[3] != 64 || st.stride[2] != 64 || st.stride[3] != 1 ||
        cu.shape[0] < 2 || ix.rank != 2 || A.HV % A.HK) return RAD_E_SHAPE;
    A.c = ptr<const u16>(a, 0); A.ldc = ld(a, 0); A.ab = ptr<const u16>(a, 1); A.ldab = ld(a, 1);
    A.alog = ptr<const float>(a, 2); A.dtb = ptr<const float>(a, 3);
    A.st = ptr<float>(a, 4); A.s_slot = st.stride[0]; A.s_head = st.stride[1];
    A.idx = ptr<const int>(a, 5); A.ldidx = ix.stride[0]; A.cu = ptr<const int>(a, 6);
    A.acc = ptr<const int>(a, 7); A.init = ptr<const int>(a, 8);
    A.o = ptr<u16>(a, 9); A.ldo = ld(a, 9); A.scale = 0.125f; A.eps = 1e-6f;
    A.nslot = (int)st.shape[0]; A.form = A.acc && ix.shape[1] >= 4;
    k_gdp<<<dim3((cu.shape[0] - 1) * A.HV), dim3(32), 0, (hipStream_t)s>>>(A);
    DONE;
}
int l_gdp1(const RadArgs* a, RadStream s) {  /* c, ab, alog, dtb, state?, idx, na, scratch, -> o */
    if (a->n_t < 9) return RAD_E_INVAL;
    for (int i : { 0, 1, 2, 3, 5, 6, 7, 8 }) if (!a->t[i].data) return RAD_E_INVAL;
    const RadTensor &st = a->t[4], &ix = a->t[5];
    const int HV = (int)I(a, "heads"), HK = (int)I(a, "key_heads");
    const long long S = a->t[0].shape[0];
    if (st.data && (st.dtype != RAD_F32 || st.rank != 4 || st.shape[1] != HV || st.shape[2] != 32 || st.shape[3] != 64 || st.stride[2] != 64 || st.stride[3] != 1)) return RAD_E_SHAPE;
    if (S < 1 || ix.rank != 2 || I(a, "householder") != GDP_M || a->t[7].shape[0] < S * HV * 2048) return RAD_E_SHAPE;
    k_gdp1<<<dim3(S * HV), dim3(32), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), ptr<const u16>(a, 1), ptr<const float>(a, 2), ptr<const float>(a, 3), ld(a, 1),
        ptr<const float>(a, 4), st.data ? st.stride[0] : 0, st.data ? st.stride[1] : 0, ptr<const int>(a, 5), ix.stride[0], ptr<const int>(a, 6), ptr<float>(a, 7),
        ptr<u16>(a, 8), ld(a, 8), HV, HK, st.data ? (int)st.shape[0] : 0, 0.125f, 1e-6f);
    DONE;
}
int l_conv1(const RadArgs* a, RadStream s) { /* x, w, cache?, idx, na, scratch -> y */
    if (a->n_t < 7) return RAD_E_INVAL;
    for (int i : { 0, 1, 3, 4, 5, 6 }) if (!a->t[i].data) return RAD_E_INVAL;
    const RadTensor& cs = a->t[2];
    const long long S = a->t[0].shape[0], n = I(a, "n");
    if (I(a, "width") != 4 || S < 1 || a->t[5].shape[0] < S * n * 3) return RAD_E_SHAPE;
    long long ss = 0, sc = 0, ns = 0, ne = 0;
    if (cs.data) {
        const int k = cs.rank;
        if (k < 3 || cs.dtype != RAD_BF16 || cs.shape[k - 2] != n || cs.shape[k - 1] < 3 || cs.stride[k - 1] != 1) return RAD_E_SHAPE;
        ss = cs.stride[k - 3]; sc = cs.stride[k - 2]; ns = cs.shape[k - 3]; ne = cs.shape[k - 1];
    }
    k_conv1<<<dim3(S * ((n + 1023) / 1024)), dim3(WG), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), ptr<const u16>(a, 1), ld(a, 1), ptr<const u16>(a, 2), ss, sc, (int)ns, (int)ne,
        ptr<const int>(a, 3), ptr<const int>(a, 4), ptr<u16>(a, 5), ptr<u16>(a, 6), ld(a, 6), (int)n);
    DONE;
}
int l_note(const RadArgs* a, RadStream s) {  /* ctx, idx, acc?, -> base, kind, keep */
    if (a->n_t < 6) return RAD_E_INVAL;
    for (int i : { 0, 1, 3, 4, 5 }) if (!a->t[i].data) return RAD_E_INVAL;
    const int n = (int)a->t[0].shape[0];
    k_note<<<dim3((n + 31) / 32), dim3(32), 0, (hipStream_t)s>>>(n, (int)I(a, "form"), ptr<const int>(a, 0), ptr<const int>(a, 1), ld(a, 1), ptr<const int>(a, 2), ptr<int>(a, 3), ptr<int>(a, 4), ptr<int>(a, 5));
    DONE;
}
int l_round(const RadArgs* a, RadStream s) {
    if (a->n_t < 17) return RAD_E_INVAL;
    for (int i = 0; i < 17; ++i) if (!a->t[i].data) return RAD_E_INVAL;
    RoundArg A{};
    auto p = [&](int i) { return ptr<int>(a, i); };
    A.S = (int)a->t[2].shape[0]; A.block = (int)(a->t[0].shape[0] / A.S); A.r = (int)I(a, "round");
    A.tok = p(0); A.prop = p(1); A.ldp = ld(a, 1); A.ctx = p(2); A.idx = p(3); A.ldidx = ld(a, 3); A.base = p(4); A.kind = p(5);
    A.sT = p(6); A.uT = p(7); A.sD = p(8); A.uD = p(9);
    A.otok = p(10); A.ona = p(11); A.ocu = p(12); A.osT = p(13); A.ouT = p(14); A.osD = p(15); A.ouD = p(16);
    if (A.r >= A.block) return RAD_E_SHAPE;
    k_round<<<dim3((A.S + 32) / 32), dim3(32), 0, (hipStream_t)s>>>(A);
    DONE;
}
int l_put(const RadArgs* a, RadStream s) {
    if (a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const int S = (int)a->t[0].shape[0];
    k_put<<<dim3((S + 31) / 32), dim3(32), 0, (hipStream_t)s>>>(ptr<const int>(a, 0), ld(a, 0), ptr<int>(a, 1), ld(a, 1), S, (int)I(a, "round"));
    DONE;
}
int l_top8(const RadArgs* a, RadStream s) {
    if (a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    if (a->t[0].dtype != RAD_F32) return RAD_E_DTYPE;
    k_top8<<<dim3(a->t[0].shape[0]), dim3(WG), 0, (hipStream_t)s>>>(ptr<const float>(a, 0), ld(a, 0), (int)I(a, "n"), ptr<int>(a, 1), ld(a, 1), ptr<float>(a, 2), ld(a, 2));
    DONE;
}
bool okg(long long n, long long G) { return (G == 128 || G == 256) && n % G == 0; }
int l_down(const RadArgs* a, RadStream s) {  /* x, gain, shift, down, adapt -> d, kn */
    if (a->n_t < 7) return RAD_E_INVAL;
    for (int i = 0; i < 7; ++i) if (!a->t[i].data) return RAD_E_INVAL;
    if (!bf(a, 0) || !bf(a, 3) || !bf(a, 5)) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n"), k = I(a, "rank");
    if (M < 1 || n % 512 || k % DOWN_N || a->t[3].shape[0] != k || a->t[3].shape[1] != n) return RAD_E_SHAPE;
    k_down<<<dim3(M * (k / DOWN_N)), dim3(WG), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), tabrow(a, 1, n), tabrow(a, 2, n), ptr<const u16>(a, 3), ld(a, 3),
        tabrow(a, 4, k), ptr<u16>(a, 5), ld(a, 5), ptr<float>(a, 6), (int)n, (int)k, (float)rad_args_getf_or(a, "eps", 1e-5));
    DONE;
}
int l_upq(const RadArgs* a, RadStream s) {   /* x, gain, shift?, up?, d?, kn? -> y, q, s */
    if (a->n_t < 9) return RAD_E_INVAL;
    for (int i : { 0, 1, 6, 7, 8 }) if (!a->t[i].data) return RAD_E_INVAL;
    const bool c = a->t[3].data;
    if (c && (!a->t[2].data || !a->t[4].data || !a->t[5].data)) return RAD_E_INVAL;
    if (!bf(a, 0) || (c && (!bf(a, 3) || !bf(a, 4))) || a->t[7].dtype != RAD_I8 || a->t[8].dtype != RAD_F32) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n"), k = I(a, "rank"), G = I(a, "group");
    if (M < 1 || !okg(n, G) || k % 8 || (c && (a->t[3].shape[0] != n || a->t[3].shape[1] != k))) return RAD_E_SHAPE;
    k_upq<<<dim3(M * (n / G)), dim3(G), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), tabrow(a, 1, n), c ? tabrow(a, 2, n) : nullptr, ptr<const u16>(a, 3), c ? ld(a, 3) : 0,
        ptr<const u16>(a, 4), c ? ld(a, 4) : 0, c ? ptr<const float>(a, 5) : nullptr, ptr<u16>(a, 6), ld(a, 6), ptr<signed char>(a, 7), ld(a, 7), ptr<float>(a, 8), ld(a, 8),
        (int)n, (int)k, (int)G, (float)rad_args_getf_or(a, "eps", 1e-5));
    DONE;
}
int l_reluq(const RadArgs* a, RadStream s) { /* u -> q, s */
    if (a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    if (!bf(a, 0) || a->t[1].dtype != RAD_I8 || a->t[2].dtype != RAD_F32) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n"), G = I(a, "group");
    if (M < 1 || !okg(n, G)) return RAD_E_SHAPE;
    k_reluq<<<dim3(M * (n / G)), dim3(G), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), ptr<signed char>(a, 1), ld(a, 1), ptr<float>(a, 2), ld(a, 2), (int)n, (int)G);
    DONE;
}
int l_gateq(const RadArgs* a, RadStream s) { /* z, o, w -> q, s */
    if (a->n_t < 5) return RAD_E_INVAL;
    for (int i = 0; i < 5; ++i) if (!a->t[i].data) return RAD_E_INVAL;
    if (!bf(a, 0) || !bf(a, 1) || a->t[2].dtype != RAD_F32 || a->t[3].dtype != RAD_I8 || a->t[4].dtype != RAD_F32) return RAD_E_DTYPE;
    const long long M = a->t[0].shape[0], n = I(a, "n"), ng = I(a, "ngroup"), G = I(a, "group");
    if (M < 1 || !okg(n, G) || ng % 128 || n % ng) return RAD_E_SHAPE;
    k_gateq<<<dim3(M * (n / G)), dim3(G), 0, (hipStream_t)s>>>(ptr<const u16>(a, 0), ld(a, 0), ptr<const u16>(a, 1), ld(a, 1), ptr<const float>(a, 2),
        ptr<signed char>(a, 3), ld(a, 3), ptr<float>(a, 4), ld(a, 4), (int)n, (int)ng, (int)G, (float)rad_args_getf_or(a, "eps", 1e-5));
    DONE;
}
#define PI(k) { k, RAD_P_INT, 1, 0 }
#define PF(k) { k, RAD_P_F64, 1, 0 }
#define PS(k) { k, RAD_P_STR, 1, 0 }
const RadParamSpec p_pre[] = { PI("M"), PI("n"), PI("row"), PF("eps"), PS("dtype") };
const RadParamSpec p_elem[] = { PI("M"), PI("n"), PI("row"), PI("kind"), PS("dtype") };
const RadParamSpec p_gate[] = { PI("M"), PI("n"), PI("group"), PF("eps"), PS("dtype") };
const RadParamSpec p_gdp[] = { PI("M"), PI("heads"), PI("key_heads"), PI("householder"), PS("dtype") };
const RadOperandSpec o_pre[] = { { "x", RAD_OPD_IN, 0 }, { "gain", RAD_OPD_WEIGHT, 0 }, { "shift", RAD_OPD_WEIGHT, 1 },
    { "add", RAD_OPD_IN, 1 }, { "inj", RAD_OPD_IN, 1 }, { "mix", RAD_OPD_WEIGHT, 1 }, { "y", RAD_OPD_OUT, 0 } };
const RadOperandSpec o_elem[] = { { "a", RAD_OPD_IN, 1 }, { "x", RAD_OPD_IN, 0 }, { "u", RAD_OPD_IN, 1 },
    { "w", RAD_OPD_WEIGHT, 1 }, { "b", RAD_OPD_WEIGHT, 1 }, { "y", RAD_OPD_OUT, 0 } };
const RadOperandSpec o_gate[] = { { "z", RAD_OPD_IN, 0 }, { "o", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 } };
const RadOperandSpec o_gdp[] = { { "c", RAD_OPD_IN, 0 }, { "ab", RAD_OPD_IN, 0 }, { "a_log", RAD_OPD_WEIGHT, 0 }, { "dt_bias", RAD_OPD_WEIGHT, 0 },
    { "state", RAD_OPD_INOUT, 0 }, { "state_idx", RAD_OPD_IN, 0 }, { "cu", RAD_OPD_IN, 0 }, { "num_accepted", RAD_OPD_IN, 1 },
    { "has_init", RAD_OPD_IN, 1 }, { "o", RAD_OPD_OUT, 0 } };
const RadParamSpec p_conv1[] = { PI("M"), PI("n"), PI("width"), PS("dtype") };
const RadParamSpec p_note[] = { PI("M"), PI("form") };
const RadParamSpec p_round[] = { PI("M"), PI("round") };
const RadParamSpec p_top8[] = { PI("M"), PI("n") };
#define OI(k) { k, RAD_OPD_IN, 0 }
#define OO(k) { k, RAD_OPD_OUT, 0 }
const RadOperandSpec o_gdp1[] = { OI("c"), OI("ab"), { "a_log", RAD_OPD_WEIGHT, 0 }, { "dt_bias", RAD_OPD_WEIGHT, 0 }, { "state", RAD_OPD_IN, 1 },
    OI("state_idx"), OI("n_replay"), { "scratch", RAD_OPD_INOUT, 0 }, OO("o") };
const RadOperandSpec o_conv1[] = { OI("x"), { "w", RAD_OPD_WEIGHT, 0 }, { "cache", RAD_OPD_IN, 1 }, OI("state_idx"), OI("n_accepted"), { "scratch", RAD_OPD_INOUT, 0 }, OO("y") };
const RadOperandSpec o_note[] = { OI("ctx"), OI("state_idx"), { "n_accepted", RAD_OPD_IN, 1 }, { "base", RAD_OPD_INOUT, 0 }, { "kind", RAD_OPD_INOUT, 0 }, { "keep", RAD_OPD_INOUT, 0 } };
const RadOperandSpec o_round[] = { OI("tok"), OI("prop"), OI("ctx"), OI("state_idx"), OI("base"), OI("kind"), OI("slot_t"), OI("used_t"), OI("slot_d"), OI("used_d"),
    OO("tok1"), OO("na"), OO("cu"), OO("slot_t1"), OO("used_t1"), OO("slot_d1"), OO("used_d1") };
const RadOperandSpec o_put[] = { OI("idx"), { "prop", RAD_OPD_INOUT, 0 } };
const RadOperandSpec o_top8[] = { OI("x"), OO("idx"), OO("val") };
#define OW(k) { k, RAD_OPD_WEIGHT, 0 }
#define OQ(k) { k, RAD_OPD_WEIGHT, 1 }
const RadParamSpec p_few[] = { PI("M"), PI("n"), PI("rank"), PI("row"), PI("group"), PF("eps"), PS("dtype") };
const RadParamSpec p_reluq[] = { PI("M"), PI("n"), PI("group"), PS("dtype") };
const RadParamSpec p_gateq[] = { PI("M"), PI("n"), PI("ngroup"), PI("group"), PF("eps"), PS("dtype") };
const RadOperandSpec o_down[] = { OI("x"), OW("gain"), OW("shift"), OW("down"), OW("adapt"), OO("d"), OO("kn") };
const RadOperandSpec o_upq[] = { OI("x"), OW("gain"), OQ("shift"), OQ("up"), { "d", RAD_OPD_IN, 1 }, { "kn", RAD_OPD_IN, 1 }, OO("y"), OO("q"), OO("s") };
const RadOperandSpec o_reluq[] = { OI("u"), OO("q"), OO("s") };
const RadOperandSpec o_gateq[] = { OI("z"), OI("o"), OW("w"), OO("q"), OO("s") };
const RadOpSchema schemas[] = {
    { "dory_pre", p_pre, 5, o_pre, 7, "y = rms(x [+ add]) * gain[row] + shift[row] + inj * mix[row]" },
    { "dory_elem", p_elem, 5, o_elem, 6, "kind 0 x*w, 1 a+x*w, 2 a+x, 3 relu(x)^2, 4 a+sigmoid(u+b)*w*(x-a); w = w[row]" },
    { "dory_gate", p_gate, 5, o_gate, 4, "grouped rmsnorm of silu(z)*o, times w" },
    { "dory_gdp", p_gdp, 5, o_gdp, 10, "gated DeltaProduct with grouped key heads" },
    { "dory_gdp1", p_gdp, 5, o_gdp1, 9, "dory_gdp, one row a sequence, the state after it in a scratch" },
    { "dory_conv1", p_conv1, 4, o_conv1, 7, "silu(causal conv), one row a sequence, the window after it in a scratch" },
    { "dory_note", p_note, 2, o_note, 6, "a trunk step's start and accepted counts, by recurrent slot" },
    { "dory_round", p_round, 2, o_round, 17, "a draft round's tokens, slots, lengths and replay counts" },
    { "dory_put", p_round, 2, o_put, 2, "prop[:, round] = idx[:, 0]" },
    { "dory_top8", p_top8, 2, o_top8, 3, "the eight largest of a row, best first" },
    { "dory_down", p_few, 7, o_down, 7, "dory_pre, the adapter's down projection and its scale" },
    { "dory_upq", p_few, 7, o_upq, 9, "dory_pre plus the adapter's up projection, and had_quant_act_i8g" },
    { "dory_reluq", p_reluq, 4, o_reluq, 3, "relu(x)^2 and had_quant_act_i8g" },
    { "dory_gateq", p_gateq, 6, o_gateq, 5, "dory_gate and had_quant_act_i8g" },
};
RadKernelInfo row(const char* name, const char* op, RadLaunchFn f) {
    RadKernelInfo k{};
    k.name = name; k.op = op; k.family = "dory"; k.computes = op; k.shape = "any"; k.dtypes = "bf16";
    k.domain = RAD_DOMAIN_DEVICE; k.priority = 50; k.launch = f;
    return k;
}
}  // namespace
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo i = { RAD_PLUGIN_KERNEL, "dory_kernels", "0.1", "Dory 2.0's own ops", "gfx1201" };
    return &i;
}
extern "C" int rad_kernel_schema_count(void) { return 14; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < 14 ? &schemas[i] : nullptr; }
extern "C" int rad_kernel_count(void) { return 14; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static const RadKernelInfo k[14] = { row("dory_pre_bf16", "dory_pre", l_pre), row("dory_elem_bf16", "dory_elem", l_elem),
                                        row("dory_gate_bf16", "dory_gate", l_gate), row("dory_gdp_bf16", "dory_gdp", l_gdp),
        row("dory_gdp1_bf16", "dory_gdp1", l_gdp1), row("dory_conv1_bf16", "dory_conv1", l_conv1), row("dory_note_i32", "dory_note", l_note),
        row("dory_round_i32", "dory_round", l_round), row("dory_put_i32", "dory_put", l_put), row("dory_top8_f32", "dory_top8", l_top8),
        row("dory_down_bf16", "dory_down", l_down), row("dory_upq_bf16", "dory_upq", l_upq), row("dory_reluq_bf16", "dory_reluq", l_reluq), row("dory_gateq_bf16", "dory_gateq", l_gateq) };
    return i >= 0 && i < 14 ? &k[i] : nullptr;
}

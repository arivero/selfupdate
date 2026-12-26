/* The loops of quick.h on an NVIDIA card. Each of them does in one go what block.c asks for in several. */
#include "quick.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CREW = 128 };                    /* threads that share one row */
typedef unsigned short Short;           /* bfloat16: the upper half of a 32-bit float */

static void check(int e, const char *what) { if (e) { fprintf(stderr, "%s: error %d of CUDA or cuBLAS\n", what, e); exit(1); } }

static __device__ __forceinline__ float get(const float *p) { return *p; }
static __device__ __forceinline__ float get(const Short *p) { return __uint_as_float((unsigned)*p << 16); }
static __device__ __forceinline__ void put(float *p, float v) { *p = v; }
static __device__ __forceinline__ void put(Short *p, float v)           /* to the nearest; from the middle to the even one. What is no number stays none */
{
    const unsigned u = __float_as_uint(v);
    *p = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (u + 0x7fffu + (u >> 16 & 1)) >> 16;
}
/* starts kernel<T> with T as the arrays are */
#define START(kernel, blocks, threads, ...) do { \
    if (brief) { typedef Short T; kernel<T><<<blocks, threads>>>(__VA_ARGS__); } \
    else { typedef float T; kernel<T><<<blocks, threads>>>(__VA_ARGS__); } } while (0)

/* the sum over a crew: first in groups of 32, where partners swap what they have, then over the groups */
static __device__ __forceinline__ float sum_up(float q, float *pool)
{
    for (int k = 1; k < 32; k *= 2) q += __shfl_xor_sync(0xffffffffu, q, k);
    if (!(threadIdx.x & 31)) pool[threadIdx.x / 32] = q;
    __syncthreads();
    q = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) q += pool[i];
    __syncthreads();
    return q;
}
static __device__ __forceinline__ float highest(float q, float *pool)
{
    for (int k = 1; k < 32; k *= 2) q = fmaxf(q, __shfl_xor_sync(0xffffffffu, q, k));
    if (!(threadIdx.x & 31)) pool[threadIdx.x / 32] = q;
    __syncthreads();
    q = pool[0];
    for (unsigned i = 1; i < blockDim.x / 32; i++) q = fmaxf(q, pool[i]);
    __syncthreads();
    return q;
}
#define ALONG(j, n) for (long j = threadIdx.x; j < (n); j += blockDim.x)

int q_ready(int way, long d) { (void)way; return d == 64 || d == 128 || d == 256; }

/* ---------------------------------------------------------------- matrix products */
void q_product(int way, int ta, int tb, long m, long n, long k, float alpha, const Some *A, long lda, long sa, const Some *B, long ldb, long sb,
               float beta, Some *C, long ldc, long sc, int full, long many)
{
    static cublasHandle_t h;
    static int now = -1;
    if (!h) check(cublasCreate(&h), "cuBLAS");
    if (now != way) check(cublasSetMathMode(h, way == TF32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH), "math mode"), now = way;
    const cublasOperation_t a = ta ? CUBLAS_OP_T : CUBLAS_OP_N, b = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cudaDataType in = way == BRIEF ? CUDA_R_16BF : CUDA_R_32F, out = way == BRIEF && !full ? CUDA_R_16BF : CUDA_R_32F;
    if (many == 1) check(cublasGemmEx(h, b, a, n, m, k, &alpha, B, in, ldb, A, in, lda, &beta, C, out, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "matrix product");
    else check(cublasGemmStridedBatchedEx(h, b, a, n, m, k, &alpha, B, in, ldb, sb, A, in, lda, sa, &beta, C, out, ldc, sc, many, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT), "matrix products");
}

/* ---------------------------------------------------------------- into the attention and out of it
 * Each head of a row has 32 threads, a group that can add up without shared memory. Every thread takes P pairs of numbers, one from each half of the head's
 * d = 64 P, for these are the pairs that a rotation mixes. All of them stay in its registers from the first loop to the last. */
enum { SIDE = 4 };                      /* so many heads for a block of threads */
static __device__ __forceinline__ float over_lanes(float q)
{
    for (int k = 1; k < 32; k *= 2) q += __shfl_xor_sync(0xffffffffu, q, k);
    return q;
}
#define PAIR(i) _Pragma("unroll") for (int i = 0; i < P; i++)
template <class T, int P> __global__ void enter_k(T *to, const Seat *seat, unsigned cells, long skip, const T *more, long ldm, const float *w, const float *cs, unsigned many, float eps)
{
    enum { HALF = 32 * P, D = 2 * HALF };
    const unsigned cell = blockIdx.x * SIDE + threadIdx.y, r = cell / many, h = cell - r * many, j = threadIdx.x;
    if (cell >= cells) return;
    const Seat s = seat[r];
    const T *known = (const T *)s.known + skip + h * D + j;
    float a[P], b[P], q = 0;
    more += r * ldm + h * D + j, to += (((size_t)s.base * many + h * s.high) + s.place) * D + j;
    if (w) w += j;
    if (cs) cs += (size_t)s.place * D + j;
    PAIR(i) {
        a[i] = get(known + 32 * i) + get(more + 32 * i), b[i] = get(known + HALF + 32 * i) + get(more + HALF + 32 * i);
        q += a[i] * a[i] + b[i] * b[i];
    }
    q = w ? 1 / sqrtf(over_lanes(q) / D + eps) : 1;
    PAIR(i) {
        float x = a[i] * q, y = b[i] * q;
        if (w) x *= w[32 * i], y *= w[HALF + 32 * i];
        if (cs) {
            const float c = cs[32 * i], e = cs[HALF + 32 * i], z = x;
            x = z * c - y * e, y = y * c + z * e;
        }
        put(to + 32 * i, x), put(to + HALF + 32 * i, y);
    }
}
template <class T, int P> __global__ void enter_back_k(T *dq, long ld, const T *from, const Seat *seat, unsigned cells, long skip, const T *more, long ldm,
                                                       const float *w, const float *cs, unsigned many, float eps)
{
    enum { HALF = 32 * P, D = 2 * HALF };
    const unsigned cell = blockIdx.x * SIDE + threadIdx.y, r = cell / many, h = cell - r * many, j = threadIdx.x;
    if (cell >= cells) return;
    const Seat s = seat[r];
    const T *known = (const T *)s.known + skip + h * D + j;
    float x[P], y[P], a[P], b[P], q = 0, p = 0;
    more += r * ldm + h * D + j, dq += r * ld + h * D + j, from += (((size_t)s.base * many + h * s.high) + s.place) * D + j;
    if (w) w += j;
    if (cs) cs += (size_t)s.place * D + j;
    PAIR(i) {                                           /* the gradient, turned back; and what the norm's gradient needs */
        x[i] = get(from + 32 * i), y[i] = get(from + HALF + 32 * i);
        if (cs) {
            const float c = cs[32 * i], e = cs[HALF + 32 * i], z = x[i];
            x[i] = z * c + y[i] * e, y[i] = y[i] * c - z * e;
        }
        if (!w) continue;
        x[i] *= w[32 * i], y[i] *= w[HALF + 32 * i];
        a[i] = get(known + 32 * i) + get(more + 32 * i), b[i] = get(known + HALF + 32 * i) + get(more + HALF + 32 * i);
        q += a[i] * a[i] + b[i] * b[i], p += x[i] * a[i] + y[i] * b[i];
    }
    if (w) q = 1 / sqrtf(over_lanes(q) / D + eps), p = over_lanes(p) * q * q * q / D;
    PAIR(i) {
        if (w) x[i] = x[i] * q - a[i] * p, y[i] = y[i] * q - b[i] * p;
        put(dq + 32 * i, x[i]), put(dq + HALF + 32 * i, y[i]);
    }
}
#define HEADS(kernel, P, ...) do { const dim3 crew(32, SIDE); \
    if (brief) { typedef Short T; kernel<T, P><<<(rows * many + SIDE - 1) / SIDE, crew>>>(__VA_ARGS__); } \
    else { typedef float T; kernel<T, P><<<(rows * many + SIDE - 1) / SIDE, crew>>>(__VA_ARGS__); } } while (0)
#define FOR_ITS_SIZE(kernel, ...) do { if (d == 64) HEADS(kernel, 1, __VA_ARGS__); else if (d == 128) HEADS(kernel, 2, __VA_ARGS__); else HEADS(kernel, 4, __VA_ARGS__); } while (0)
void q_enter(Some *to, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs, long many, long d, float eps, int brief)
{
    FOR_ITS_SIZE(enter_k, (T *)to, seat, rows * many, skip, (const T *)more, ldm, w, cs, many, eps);
}
void q_enter_back(Some *dq, long ld, const Some *from, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs,
                  long many, long d, float eps, int brief)
{
    FOR_ITS_SIZE(enter_back_k, (T *)dq, ld, (const T *)from, seat, rows * many, skip, (const T *)more, ldm, w, cs, many, eps);
}
template <class T> __global__ void rows_k(T *to, long ld, const float *x, long n)
{
    to += blockIdx.x * ld;
    for (long j = threadIdx.x; j < n; j += blockDim.x) put(to + j, x[j]);
}
void q_rows(Some *to, long ld, const float *x, long rows, long n, int brief)
{
    if (brief) rows_k<Short><<<rows, 256>>>((Short *)to, ld, x, n);
    else rows_k<float><<<rows, 256>>>((float *)to, ld, x, n);
}
template <class T> __global__ void gather_k(T *a, long ld, const Seat *seat, long H)
{
    const T *from = (const T *)seat[blockIdx.x].known;
    a += blockIdx.x * ld;
    ALONG(j, H) a[j] = from[j];
}
void q_gather(Some *a, long ld, const Seat *seat, long rows, long H, int brief) { START(gather_k, rows, CREW, (T *)a, ld, seat, H); }

/* scores to weights: softmax over the row's own past */
template <class T> __global__ void choose2_k(T *p, const float *S, const unsigned *len, long high, long heads)
{
    __shared__ float pool[CREW / 32];
    const long r = blockIdx.x % high, text = blockIdx.x / high / heads, n = r < len[text] ? r + 1 : 0;
    float top = -INFINITY, sum = 0;
    S += (size_t)blockIdx.x * high, p += (size_t)blockIdx.x * high;
    ALONG(j, n) top = fmaxf(top, S[j]);
    top = highest(top, pool);
    ALONG(j, n) sum += expf(S[j] - top);
    sum = 1 / sum_up(sum, pool);
    ALONG(j, high) put(p + j, j < n ? expf(S[j] - top) * sum : 0);
}
void q_choose(Some *p, const float *S, const unsigned *len, long texts, long T_, long heads, int brief)
{
    START(choose2_k, texts * heads * T_, CREW, (T *)p, S, len, T_, heads);
}
template <class T> __global__ void choose2_back_k(T *dp, const T *dS, const T *p, const unsigned *len, long high, long heads)
{
    __shared__ float pool[CREW / 32];
    const long r = blockIdx.x % high, text = blockIdx.x / high / heads, n = r < len[text] ? r + 1 : 0;
    float mean = 0;
    dS += (size_t)blockIdx.x * high, p += (size_t)blockIdx.x * high, dp += (size_t)blockIdx.x * high;
    ALONG(j, n) mean += get(p + j) * get(dS + j);
    mean = sum_up(mean, pool);
    ALONG(j, high) put(dp + j, j < n ? get(p + j) * (get(dS + j) - mean) : 0);
}
void q_choose_back(Some *dp, const Some *dS, const Some *p, const unsigned *len, long texts, long T_, long heads, int brief)
{
    START(choose2_back_k, texts * heads * T_, CREW, (T *)dp, (const T *)dS, (const T *)p, len, T_, heads);
}
/* Many small products of one size in one call. The heads of a group lie one under the other, for they look at the same keys. */
#define SPOT(p, i) ((void *)((char *)(p) + (size_t)(i) * (brief ? 2 : 4)))
double q_similar(void) { return 0.75; }
long q_even(long rows) { return (rows + 7) / 8 * 8; }
void q_attend(int way, const Pack *pack, long packs, const unsigned *len, float *S, Some *p, const Some *Q, const Some *K, const Some *V, Some *Z, long heads, long groups,
              long d, float scale)
{
    const int brief = way == BRIEF;
    for (const Pack *k = pack; k < pack + packs; k++) {
        const long high = k->high, all = heads / groups * high, many = k->texts * groups;
        q_product(way, 0, 1, all, high, d, scale, SPOT(Q, k->base * heads * d), d, all * d, SPOT(K, k->base * groups * d), d, high * d, 0, S + k->offset, high, all * high, 1, many);
        q_choose(SPOT(p, k->offset), S + k->offset, len + k->first, k->texts, high, heads, brief);
        q_product(way, 0, 0, all, d, high, 1, SPOT(p, k->offset), high, all * high, SPOT(V, k->base * groups * d), d, high * d, 0, SPOT(Z, k->base * heads * d), d, all * d, 0, many);
    }
}
void q_attend_back(int way, const Pack *pack, long packs, const unsigned *len, float *S, const Some *p, Some *dp, const Some *Q, Some *K, Some *V, Some *Z, long heads,
                   long groups, long d, float scale)
{
    const int brief = way == BRIEF;
    for (const Pack *k = pack; k < pack + packs; k++) {
        const long high = k->high, all = heads / groups * high, many = k->texts * groups;
        const void *w = SPOT(p, k->offset), *q = SPOT(Q, k->base * heads * d);
        void *dS = S + k->offset, *dw = SPOT(dp, k->offset), *key = SPOT(K, k->base * groups * d), *v = SPOT(V, k->base * groups * d), *z = SPOT(Z, k->base * heads * d);
        q_product(way, 0, 1, all, high, d, 1, z, d, all * d, v, d, high * d, 0, dS, high, all * high, 0, many);
        q_product(way, 1, 0, high, d, all, 1, w, high, all * high, z, d, all * d, 0, v, d, high * d, 0, many);
        q_choose_back(dw, dS, w, len + k->first, k->texts, high, heads, brief);
        q_product(way, 0, 0, all, d, high, scale, dw, high, all * high, key, d, high * d, 0, z, d, all * d, 0, many);
        q_product(way, 1, 0, high, d, all, scale, dw, high, all * high, q, d, all * d, 0, key, d, high * d, 0, many);
    }
}
template <class T> __global__ void carry_k(T *rows, long ld, T *cells, const Seat *seat, long heads, long d, int back)
{
    const Seat s = seat[blockIdx.x];
    rows += blockIdx.x * ld;
    ALONG(j, heads * d) {
        const long h = j / d;
        T *c = cells + ((size_t)s.base * heads + h * s.high + s.place) * d + (j - h * d);
        if (back) *c = rows[j];
        else rows[j] = *c;
    }
}
void q_carry(Some *rows_, long ld, Some *cells, const Seat *seat, long rows, long heads, long d, int back, int brief)
{
    START(carry_k, rows, CREW, (T *)rows_, ld, (T *)cells, seat, heads, d, back);
}

/* ---------------------------------------------------------------- between the large products */
template <class T> __global__ void middle_k(float *mid, T *b, long ldb, float *lack, float *s, const T *o, long ldo, const Seat *seat, const float *w, long H, float branch, float eps)
{
    __shared__ float pool[CREW / 32];
    const size_t r = blockIdx.x;
    const float *x = seat[r].x, *y = seat[r].y;
    float q = 0;
    mid += r * H, lack += r * H, o += r * ldo, b += r * ldb;
    ALONG(j, H) {
        const float v = x[j] + branch * get(o + j);
        mid[j] = v, lack[j] = v - y[j], q += v * v;
    }
    q = 1 / sqrtf(sum_up(q, pool) / H + eps);
    if (!threadIdx.x) s[r] = q;
    ALONG(j, H) put(b + j, w[j] * (x[j] + branch * get(o + j)) * q);
}
void q_middle(float *mid, Some *b, long ldb, float *lack, float *s, const Some *o, long ldo, const Seat *seat, const float *w, long rows, long H, float branch, float eps, int brief)
{
    START(middle_k, rows, CREW, mid, (T *)b, ldb, lack, s, (const T *)o, ldo, seat, w, H, branch, eps);
}
template <class T> __global__ void middle_back_k(T *dmid, long ld, const T *db, long ldb, const float *mid, const float *lack, const float *s, const float *c, const float *w, long H, float branch)
{
    __shared__ float pool[CREW / 32];
    const size_t r = blockIdx.x;
    const float k = 2 * c[r] / H, e = s[r];
    float q = 0;
    dmid += r * ld, db += r * ldb, mid += r * H, lack += r * H;
    ALONG(j, H) q += w[j] * get(db + j) * mid[j];
    q = sum_up(q, pool) * e * e * e / H;
    ALONG(j, H) put(dmid + j, branch * (k * lack[j] + w[j] * get(db + j) * e - mid[j] * q));
}
void q_middle_back(Some *dmid, long ld, const Some *db, long ldb, const float *mid, const float *lack, const float *s, const float *c, const float *w, long rows, long H,
                   float branch, int brief)
{
    START(middle_back_k, rows, CREW, (T *)dmid, ld, (const T *)db, ldb, mid, lack, s, c, w, H, branch);
}
template <class T> __global__ void silu2_k(T *m, long ldm, const T *gu, long ld, long M)
{
    m += blockIdx.x * ldm, gu += blockIdx.x * ld;
#pragma unroll 2
    ALONG(j, M) {
        const float g = get(gu + j), u = get(gu + M + j);      /* both come before the long division */
        put(m + j, g / (1 + expf(-g)) * u);
    }
}
void q_silu(Some *m, long ldm, const Some *gu, long ld, long rows, long M, int brief) { START(silu2_k, rows, 2 * CREW, (T *)m, ldm, (const T *)gu, ld, M); }
template <class T> __global__ void silu2_back_k(T *gu, long ld, const T *dm, long ldm, long M)             /* g and u become their own gradients */
{
    gu += blockIdx.x * ld, dm += blockIdx.x * ldm;
#pragma unroll 2
    ALONG(j, M) {
        const float x = get(gu + j), u = get(gu + M + j), s = 1 / (1 + expf(-x)), d = get(dm + j);
        put(gu + j, d * u * s * (1 + x * (1 - s))), put(gu + M + j, d * x * s);
    }
}
void q_silu_back(Some *gu, long ld, const Some *dm, long ldm, long rows, long M, int brief) { START(silu2_back_k, rows, 2 * CREW, (T *)gu, ld, (const T *)dm, ldm, M); }
template <class T> __global__ void miss2_k(T *dy, long ld, const float *lack, const float *c, long H, float branch)
{
    const float k = 2 * c[blockIdx.x] / H * branch;
    dy += blockIdx.x * ld, lack += blockIdx.x * H;
    ALONG(j, H) put(dy + j, k * lack[j]);
}
void q_miss(Some *dy, long ld, const float *lack, const float *c, long rows, long H, float branch, int brief) { START(miss2_k, rows, CREW, (T *)dy, ld, lack, c, H, branch); }

/* ---------------------------------------------------------------- the adapters */
enum { PIECES = 2 * SEVEN };
struct Pieces { Piece at[PIECES]; };
template <class T> __global__ void learn_k(float *p, float *m, float *v, float *grad, Pieces piece, size_t n, float a, float s)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = 0;
    while (i >= piece.at[k].first + piece.at[k].many) k++;
    const long j = i - piece.at[k].first, u = j / piece.at[k].cols, w = j - u * piece.at[k].cols;
    float now = p[i];
    if (m || grad) {
        const float g = piece.at[k].grad[u * piece.at[k].gu + w * piece.at[k].gv];
        if (grad) { grad[i] = g; return; }
        m[i] = 0.9f * m[i] + 0.1f * g;
        v[i] = 0.999f * v[i] + 0.001f * g * g;
        p[i] = now -= a * m[i] / (sqrtf(v[i]) * s + 1e-8f);
    }
    put((T *)piece.at[k].to + u * piece.at[k].tu + w * piece.at[k].tv, now);
    if (!piece.at[k].big) return;
    const size_t at = u + w * piece.at[k].ld;
    if (piece.at[k].second) {
        Short *hi = (Short *)piece.at[k].big + at, half;
        put(&half, now), *hi = half, put(hi + piece.at[k].second, now - get(&half));
    } else put((T *)piece.at[k].big + at, now);
}
void q_learn(float *par, float *m, float *v, float *grad, const Piece piece[PIECES], size_t n, float rate, int step, int brief)
{
    Pieces all;
    memcpy(all.at, piece, sizeof all.at);
    START(learn_k, (n + 255) / 256, 256, par, m, v, grad, all, n, (float)(rate / (1 - pow(0.9, step))), (float)(1 / sqrt(1 - pow(0.999, step))));
}
template <class T> __global__ void shorten2_k(T *to, long ld, const float *from, long cols)
{
    to += blockIdx.x * ld, from += blockIdx.x * cols;
    ALONG(j, cols) put(to + j, from[j]);
}
void q_shorten(Some *to, long ldt, const float *from, long rows, long cols, int brief) { START(shorten2_k, rows, 2 * CREW, (T *)to, ldt, from, cols); }
__global__ void halves_k(Short *hi, Short *lo, long ldt, const float *x, long ldx, long in, long more)
{
    hi += blockIdx.x * ldt, lo += blockIdx.x * ldt, x += blockIdx.x * ldx;
    ALONG(j, in + more) {
        Short a, b;
        put(&a, x[j]), put(&b, x[j] - get(&a));
        hi[j] = a, lo[j] = b;
        if (j >= in) hi[j + more] = a, lo[j + more] = b;
    }
}
void q_halves(Some *hi, Some *lo, long ldt, const float *x, long ldx, long rows, long in, long more)
{
    halves_k<<<rows, 2 * CREW>>>((Short *)hi, (Short *)lo, ldt, x, ldx, in, more);
}
/* ---------------------------------------------------------------- small news for each step
 * They leave from places that the card can read by itself, so the program need not wait: it may be some steps ahead. */
void q_send(void *to, const void *from, size_t bytes)
{
    enum { PLACES = 12 };
    static struct { void *at; size_t size; cudaEvent_t gone; } place[PLACES];
    static int next;
    const int k = next++ % PLACES;
    if (!place[k].gone) check(cudaEventCreate(&place[k].gone), "event");
    else check(cudaEventSynchronize(place[k].gone), "event");
    if (place[k].size < bytes) {
        if (place[k].at) check(cudaFreeHost(place[k].at), "free");
        check(cudaMallocHost(&place[k].at, place[k].size = 2 * bytes), "no room in main memory");
    }
    memcpy(place[k].at, from, bytes);
    check(cudaMemcpyAsync(to, place[k].at, bytes, cudaMemcpyHostToDevice, 0), "copy");
    check(cudaEventRecord(place[k].gone, 0), "event");
}

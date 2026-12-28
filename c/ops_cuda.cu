/* The arithmetic of ops.h on an NVIDIA card: cuBLAS for the matrix products and
 * a few small loops. Everything goes to the default stream, so it runs in the
 * order in which it was asked for. */
#include "ops.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>

enum { CREW = 128 };                    /* threads that share one row */

static void check(cudaError_t e, const char *what)
{
    if (e) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}
static void check(cublasStatus_t e, const char *what)
{
    if (e) { fprintf(stderr, "%s: %s\n", what, cublasGetStatusString(e)); exit(1); }
}

/* ---------------------------------------------------------------- memory */
struct Piece { float *at; size_t n; double gb; int host; struct Piece *next; };
static struct Piece *pieces;
static double in_use, most, top, base, limit = 1e9;

static float *keep(float *at, size_t n, int host)
{
    struct Piece *p = (struct Piece *)malloc(sizeof *p);
    p->at = at; p->n = n ? n : 1; p->gb = n * 4e-9; p->host = host; p->next = pieces;
    pieces = p;
    if (!host && (in_use += p->gb) > most) most = in_use;
    if (in_use > top) top = in_use;
    return at;
}
const char *ops_name(void)
{
    static char s[300];
    cudaDeviceProp d;
    check(cudaGetDeviceProperties(&d, 0), "no card");
    snprintf(s, sizeof s, "%s", d.name);
    return s;
}
/* The compiler may have made no code that this card or its driver understands. Then every loop of this program would do nothing, and only NVIDIA's
 * matrix products would run, so one loop is tried first. */
__global__ void try_k(int *x) { *x = 42; }
static void try_a_loop(void)
{
    static int tried;
    int *x, got = 0;
    if (tried++) return;
    check(cudaMalloc(&x, sizeof *x), "no card");
    try_k<<<1, 1>>>(x);
    const cudaError_t e = cudaGetLastError();
    if (!e) check(cudaMemcpy(&got, x, sizeof got, cudaMemcpyDeviceToHost), "no answer from the card");
    cudaFree(x);
    if (e || got != 42) fprintf(stderr, "this program has no code for the card (%s). In the folder c: make clean cuda\n", e ? cudaGetErrorString(e) : "it calculates wrongly"), exit(1);
}
/* Other programs may take the card's memory for a while. If they are the reason that there is no room, this one waits. */
float *card(size_t n)
{
    void *p;
    cudaError_t e;
    try_a_loop();
    if (in_use + n * 4e-9 > limit) fprintf(stderr, "%.2f GB of the card are allowed and %.2f taken: no room for %.2f more\n", limit, in_use, n * 4e-9), exit(1);
    for (int waited = 0; (e = cudaMalloc(&p, (n ? n : 1) * sizeof(float))) == cudaErrorMemoryAllocation && waited < 3600; waited++) {
        size_t left, all;
        check(cudaMemGetInfo(&left, &all), "memory");
        /* It would not fit on an empty card either, where CUDA, the driver and a desktop take the rest. If this program has most of the card itself, others have little to give back: a minute, then it ends. */
        if (all * 1e-9 - in_use < n * 4e-9 + 0.7 || (in_use > 0.8e-9 * all && waited > 60)) {
            fprintf(stderr, "%s: this program holds %.2f GB of the card and needs %.2f more, but only %.2f are free\n", ops_name(), in_use, n * 4e-9, left * 1e-9);
            break;
        }
        if (!waited) fprintf(stderr, "%s: no room on the card for %.2f GB more: waiting until other programs give some back\n", ops_name(), n * 4e-9);
        sleep(1);
    }
    check(e, "no room on the card");
    return keep((float *)p, n, 0);
}
float *ram(size_t n)
{
    void *p;
    check(cudaMallocHost(&p, (n ? n : 1) * sizeof(float)), "no room in main memory");
    return keep((float *)p, n, 1);
}
void drop(float *x)
{
    for (struct Piece **p = &pieces; x && *p; p = &(*p)->next)
        if ((*p)->at == x) {
            struct Piece *gone = *p;
            *p = gone->next;
            if (gone->host) check(cudaFreeHost(x), "free");
            else { check(cudaFree(x), "free"); in_use -= gone->gb; }
            free(gone);
            return;
        }
}
int is_card(const float *x)
{
    const struct Piece *p = pieces;
    while (p && (x < p->at || x >= p->at + p->n)) p = p->next;          /* x may point into the middle of an array */
    return p && !p->host;
}
double card_peak(void) { return most; }
double card_since(void) { const double x = top - base; base = top = in_use; return x; }
double card_free(void)
{
    size_t left, all;
    check(cudaMemGetInfo(&left, &all), "memory");
    return left * 1e-9 < limit - in_use ? left * 1e-9 : limit - in_use;
}
void card_limit(double GB) { limit = GB; }
void move(float *to, const float *from, size_t n)
{
    if (n) check(cudaMemcpy(to, from, n * sizeof *to, cudaMemcpyDefault), "copy");
}
void zero(float *x, size_t n) { check(cudaMemset(x, 0, n * sizeof *x), "zero"); }
void finish(void) { check(cudaDeviceSynchronize(), "the card"); }

/* ---------------------------------------------------------------- matrix product
 * cuBLAS stores columns, we store rows: C = A B is C' = B' A'. */
static cublasHandle_t blas(void)
{
    static cublasHandle_t h;
    if (!h) check(cublasCreate(&h), "cuBLAS");
    return h;
}
void fast(int on)
{
    check(cublasSetMathMode(blas(), on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH), "math mode");
}
static cublasOperation_t op(int t) { return t ? CUBLAS_OP_T : CUBLAS_OP_N; }

void gemm(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
          const float *B, long ldb, float beta, float *C, long ldc)
{
    check(cublasSgemm(blas(), op(tb), op(ta), n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc), "matrix product");
}
static void gemms(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda, long sa,
                  const float *B, long ldb, long sb, float beta, float *C, long ldc, long sc, long count)
{
    check(cublasSgemmStridedBatched(blas(), op(tb), op(ta), n, m, k, &alpha, B, ldb, sb, A, lda, sa, &beta, C, ldc, sc,
                                    count), "matrix products");
}

/* ---------------------------------------------------------------- loops over single numbers: one thread each */
#define PER_NUMBER(n) (((n) + 255) / 256), 256
#define HERE ((size_t)blockIdx.x * blockDim.x + threadIdx.x)

__global__ void add_k(float *y, const float *x, size_t n) { size_t i = HERE; if (i < n) y[i] += x[i]; }
void add(float *y, const float *x, size_t n) { add_k<<<PER_NUMBER(n)>>>(y, x, n); }
__global__ void add_row_k(float *y, const float *x, long d, size_t n) { size_t i = HERE; if (i < n) y[i] += x[i % d]; }
void add_row(float *y, const float *x, long rows, long d) { const size_t n = (size_t)rows * d; add_row_k<<<PER_NUMBER(n)>>>(y, x, d, n); }

__global__ void silu_k(float *m, const float *g, const float *u, size_t n)
{
    size_t i = HERE;
    if (i < n) m[i] = g[i] / (1 + expf(-g[i])) * u[i];
}
void silu(float *m, const float *g, const float *u, size_t n) { silu_k<<<PER_NUMBER(n)>>>(m, g, u, n); }

__global__ void silu_back_k(float *g, float *u, const float *dm, size_t n)
{
    size_t i = HERE;
    if (i >= n) return;
    const float x = g[i], s = 1 / (1 + expf(-x)), d = dm[i];
    g[i] = d * u[i] * s * (1 + x * (1 - s));
    u[i] = d * x * s;
}
void silu_back(float *g, float *u, const float *dm, size_t n) { silu_back_k<<<PER_NUMBER(n)>>>(g, u, dm, n); }

__global__ void adam_k(float *p, float *m, float *v, const float *g, size_t n, float a, float s)
{
    size_t i = HERE;
    if (i >= n) return;
    m[i] = 0.9f * m[i] + 0.1f * g[i];
    v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i];
    p[i] -= a * m[i] / (sqrtf(v[i]) * s + 1e-8f);
}
void adam(float *p, float *m, float *v, const float *g, size_t n, float rate, int step)
{
    adam_k<<<PER_NUMBER(n)>>>(p, m, v, g, n, rate / (1 - pow(0.9, step)), 1 / sqrt(1 - pow(0.999, step)));
}

__global__ void weigh_k(float *y, const float *a, const float *b, const float *s, size_t n, long d)
{
    size_t i = HERE;
    if (i < n) y[i] = s[i / d] * (b ? a[i] - b[i] : a[i]);
}
void weigh(float *y, const float *a, const float *b, const float *s, long rows, long d)
{
    const size_t n = (size_t)rows * d;
    weigh_k<<<PER_NUMBER(n)>>>(y, a, b, s, n, d);
}

__global__ void turn_k(float *x, size_t n, long heads, long d, const float *pos, const float *cs, float sign)
{
    size_t i = HERE;                    /* one pair of numbers */
    if (i >= n) return;
    const long h = d / 2, j = i % h, v = i / h;
    const float *c = cs + (long)pos[v / heads] * d + j;
    float *a = x + v * d + j, p = a[0], q = a[h], t = sign * c[h];
    a[0] = p * c[0] - q * t;
    a[h] = q * c[0] + p * t;
}
void turn(float *x, long rows, long heads, long d, const float *pos, const float *cs, int back)
{
    const size_t n = (size_t)rows * heads * d / 2;
    turn_k<<<PER_NUMBER(n)>>>(x, n, heads, d, pos, cs, back ? -1.f : 1.f);
}

__global__ void shorten_k(__half *y, const float *x, float k, size_t n) { size_t i = HERE; if (i < n) y[i] = __float2half(k * x[i]); }
void shorten(float *y, const float *x, float scale, size_t n) { shorten_k<<<PER_NUMBER(n)>>>((__half *)y, x, 1 / scale, n); }
__global__ void lengthen_k(float *x, const __half *y, float k, size_t n) { size_t i = HERE; if (i < n) x[i] = k * __half2float(y[i]); }
void lengthen(float *x, const float *y, float scale, size_t n) { lengthen_k<<<PER_NUMBER(n)>>>(x, (const __half *)y, scale, n); }
__global__ void brief_k(unsigned short *y, const float *x, size_t n)
{
    size_t i = HERE;
    if (i >= n) return;
    const unsigned v = __float_as_uint(x[i]);
    y[i] = (v & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (v + 0x7fffu + (v >> 16 & 1)) >> 16;    /* to the nearest; from the middle to the even one; what is no number stays none */
}
void brief(float *y, const float *x, size_t n) { brief_k<<<PER_NUMBER(n)>>>((unsigned short *)y, x, n); }
__global__ void halves_k(unsigned short *hi, unsigned short *lo, const float *x, size_t n)
{
    const size_t i = HERE;
    if (i >= n) return;
    unsigned v = __float_as_uint(x[i]);
    hi[i] = v = (v & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (v + 0x7fffu + (v >> 16 & 1)) >> 16;
    v = __float_as_uint(x[i] - __uint_as_float(v << 16));
    lo[i] = (v & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (v + 0x7fffu + (v >> 16 & 1)) >> 16;
}
void halves(float *hi, float *lo, const float *x, size_t n) { halves_k<<<PER_NUMBER(n)>>>((unsigned short *)hi, (unsigned short *)lo, x, n); }
__global__ void is_brief_k(int *no, const float *x, size_t n)
{
    const size_t i = HERE;
    if (i < n && (__float_as_uint(x[i]) & 0xffffu)) atomicExch(no, 1);
}
int is_brief(const float *x, size_t n)
{
    int *no, answer = 0;
    check(cudaMalloc(&no, sizeof *no), "no room on the card"), check(cudaMemset(no, 0, sizeof *no), "zero");
    is_brief_k<<<PER_NUMBER(n)>>>(no, x, n);
    check(cudaMemcpy(&answer, no, sizeof answer, cudaMemcpyDeviceToHost), "copy"), check(cudaFree(no), "free");
    return !answer;
}
void gemm_brief(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
                const float *B, long ldb, float beta, float *C, long ldc)
{
    check(cublasGemmEx(blas(), op(tb), op(ta), n, m, k, &alpha, B, CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda, &beta, C, CUDA_R_32F, ldc,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "brief matrix product");
}
float largest(const float *x, size_t n)
{
    float m = 0;
    for (size_t i = 0; i < n; i += 1 << 30) {
        int at;
        float v;
        check(cublasIsamax(blas(), n - i < 1 << 30 ? n - i : 1 << 30, x + i, 1, &at), "largest number");
        move(&v, x + i + at - 1, 1);
        m = fmaxf(m, fabsf(v));
    }
    return m;
}


/* ---- matrices with 4 bits for each weight */
__device__ static inline float weight_of(const uint4 c, int j)          /* number j of a group, less 8 */
{
    const unsigned w = j < 16 ? (j < 8 ? c.x : c.y) : (j < 24 ? c.z : c.w);
    return (float)((int)(w >> 4 * (j & 7) & 15) - 8);
}
__global__ void unpack_k(float *W, const uint4 *code, const __half *step, size_t groups)
{
    const size_t g = HERE;
    if (g >= groups) return;
    const uint4 c = code[g];
    const float s = __half2float(step[g]);
    for (int j = 0; j < 32; j++) W[32 * g + j] = s * weight_of(c, j);
}
/* Products with a packed matrix, for up to R rows of x. A thread takes eight neighbouring columns, which are one word of the
 * code. It reads their inputs once and keeps them in registers while it goes down TALL rows of the matrix. The numbers 0 to 15
 * become floats without a conversion: put into the first digits of a float between 1 and 2 they are 1 + n / 16, and what
 * that adds to the sum is known beforehand. */
enum { TALL = 32 };
template <int R, int MOST> __global__ __launch_bounds__(MOST)
void thin_k(float *y, const float *x, int rows, const unsigned *code, const __half *step, int out, int in, int from, int more)
{
    __shared__ float part[TALL][R][MOST / 32];
    const int me = threadIdx.x, lane = me & 31, column = from + 8 * me, top = blockIdx.x * TALL;
    const int here = column < in;
    const size_t word = (size_t)top * (in / 8) + column / 8, group = (size_t)top * (in / 32) + column / 32;
    float v[R][8], known[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        float4 a = make_float4(0, 0, 0, 0), b = a;
        if (here && r < rows) { const float4 *p = (const float4 *)(x + (size_t)r * in + column); a = p[0], b = p[1]; }
        v[r][0] = a.x, v[r][1] = a.y, v[r][2] = a.z, v[r][3] = a.w, v[r][4] = b.x, v[r][5] = b.y, v[r][6] = b.z, v[r][7] = b.w;
        known[r] = 1.5f * (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
    }
    unsigned c = 0;
    float s = 0;
    if (here && top < out) c = code[word], s = 16 * __half2float(step[group]);
    for (int k = 0; k < TALL; k++) {
        const int another = here && k + 1 < TALL && top + k + 1 < out;
        unsigned next = 0;                              /* is already on its way while this row is calculated */
        float next_s = 0, sum[R];
        if (another) next = code[word + (size_t)(k + 1) * (in / 8)], next_s = 16 * __half2float(step[group + (size_t)(k + 1) * (in / 32)]);
#pragma unroll
        for (int r = 0; r < R; r++) sum[r] = -known[r];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f = __uint_as_float((c >> 4 * j & 15) << 19 | 0x3f800000u);
#pragma unroll
            for (int r = 0; r < R; r++) sum[r] += f * v[r][j];
        }
#pragma unroll
        for (int r = 0; r < R; r++) sum[r] *= s;
        /* the 32 threads of a warp add up: partners share the work, each keeps half of the rows, until every thread has one */
#pragma unroll
        for (int half = R / 2; half > 0; half /= 2)
#pragma unroll
            for (int r = 0; r < half; r++) {
                const float keep = lane & half ? sum[r + half] : sum[r], give = lane & half ? sum[r] : sum[r + half];
                sum[r] = keep + __shfl_xor_sync(0xffffffffu, give, half);
            }
#pragma unroll
        for (int far = R; far < 32; far *= 2) sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], far);
        if (lane < R) part[k][lane][me / 32] = sum[0];
        c = next, s = next_s;
    }
    __syncthreads();
    for (int i = me; i < TALL * R; i += blockDim.x) {
        const int o = top + i / R, r = i % R;
        if (o >= out || r >= rows) continue;
        float all = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) all += part[i / R][r][w];
        float *to = &y[(size_t)r * out + o];
        *to = more ? *to + all : all;
    }
}
template <int R> static void thin_rows(float *y, const float *x, long rows, const float *code, const float *step, long out, long in)
{
    enum { MOST = R > 4 ? 512 : 1024 };                 /* so many threads have room for their registers */
    for (long from = 0; from < in; from += 8 * MOST) {
        const long wide = in - from < 8 * MOST ? in - from : 8 * MOST;
        thin_k<R, MOST><<<(out + TALL - 1) / TALL, (wide / 8 + 31) / 32 * 32>>>(y, x, rows, (const unsigned *)code, (const __half *)step, out, in, from, from > 0);
    }
}
/* a crew of 32 for every row; the first 19 of them try a scale each, and the one that costs least writes */
__global__ void round_columns_k(float *W, float *e, const float *p, const float *l, long rows, long n, long at, int half, unsigned *code, __half *step)
{
    enum { G = 32, WAYS = 19 };
    __shared__ float x[G], before[G], cost[G];
    const long r = blockIdx.x, g = (r * n + at) / G;
    const int t = threadIdx.x;
    float *w = W + r * n + at, now[G], far = 0, most = 0, scale = 0;
    x[t] = w[t], before[t] = p[t * rows + r], cost[t] = INFINITY;
    __syncthreads();
    for (int j = G - 1; j >= 0; j--) {                  /* where the group would go if it did not have to be rounded */
        float s = before[j];
        for (int k = j + 1; k < G; k++) s += now[k] * l[j * G + k];
        now[j] = -s / l[j * G + j];
        if (fabsf(x[j] - now[j]) > far) most = x[j] - now[j], far = fabsf(most);
    }
    int q[G];
    if (far > 0 && t < WAYS) scale = __half2float(__float2half(-most / (half + 0.1f * (t - 9))));
    if (scale) {
        float all = 0;
        for (int j = G - 1; j >= 0; j--) {
            float s = before[j];
            for (int k = j + 1; k < G; k++) s += now[k] * l[j * G + k];
            const float to = fminf(fmaxf(floorf((x[j] + s / l[j * G + j]) / scale + 0.5f), -half), half - 1);
            q[j] = to, now[j] = x[j] - to * scale;
            s += now[j] * l[j * G + j], all += s * s;
        }
        cost[t] = all;
    }
    __syncthreads();
    int best = 0;
    for (int i = 1; i < WAYS; i++) if (cost[i] < cost[best]) best = i;
    if (t != best) return;
    const int none = !(cost[best] < INFINITY);          /* nothing but zeros */
    if (none) scale = 0;
    for (int j = 0; j < G; j++) {
        if (none) q[j] = 0, now[j] = x[j];
        w[j] = q[j] * scale, e[j * rows + r] = now[j];
    }
    if (step) step[g] = __float2half(scale);
    for (int k = 0; code && k < 4; k++) {
        unsigned c = 0;
        for (int j = 0; j < 8; j++) c |= (unsigned)(q[8 * k + j] + half) << 4 * j;
        code[4 * g + k] = c;
    }
}
int round_columns(float *W, float *e, const float *p, const float *l, long rows, long n, long at, int bits, float *code, float *step)
{
    round_columns_k<<<rows, 32>>>(W, e, p, l, rows, n, at, 1 << (bits - 1), (unsigned *)code, (__half *)step);
    return 1;
}
__global__ void squares_k(float *sum, const float *x, const float *w, const float *from, long rows, long d)
{
    const size_t j = HERE;
    if (j >= (size_t)d) return;
    float s = 0;
    for (long r = 0; r < rows; r++) { const float v = x[r * d + j]; s += w[from ? (long)from[r] : r] * v * v; }
    sum[j] += s;
}
void squares(float *sum, const float *x, const float *w, const float *from, long rows, long d)
{
    squares_k<<<(d + 255) / 256, 256>>>(sum, x, w, from, rows, d);
}
void unpack(float *W, const float *code, const float *step, size_t groups)
{
    unpack_k<<<(groups + 255) / 256, 256>>>(W, (const uint4 *)code, (const __half *)step, groups);
}
void thin(float *y, const float *x, long rows, const float *code, const float *step, long out, long in, float *room)
{
    if (rows > 128) {                                   /* many rows: then it pays to write the matrix out */
        unpack(room, code, step, in * out / 32);
        gemm(0, 1, rows, out, in, 1, x, in, room, in, 0, y, out);
        return;
    }
    for (; rows > 0; rows -= 8, x += 8 * in, y += 8 * out)      /* 16 rows at once would leave room for too few threads */
        (rows > 4 ? thin_rows<8> : rows > 2 ? thin_rows<4> : rows > 1 ? thin_rows<2> : thin_rows<1>)(y, x, rows < 8 ? rows : 8, code, step, out, in);
}
/* rows that visit several places */
__global__ void pick_k(float *y, const float *x, const float *from, const float *s, size_t n, long d)
{
    size_t i = HERE;
    if (i >= n) return;
    const size_t r = i / d;
    y[i] = (s ? s[r] : 1) * x[(size_t)from[r] * d + (i - r * d)];
}
void pick(float *y, const float *x, const float *from, const float *s, long rows, long d)
{
    const size_t n = (size_t)rows * d;
    pick_k<<<PER_NUMBER(n)>>>(y, x, from, s, n, d);
}
__global__ void gather_k(float *y, const float *x, const float *where, const float *s, size_t n, long k, long d, int more)
{
    size_t i = HERE;
    if (i >= n) return;
    const size_t r = i / d, j = i - r * d;
    float q = more ? y[i] : 0;
    for (size_t a = r * k; a < (r + 1) * k; a++) q += (s ? s[a] : 1) * x[(size_t)where[a] * d + j];
    y[i] = q;
}
void gather(float *y, const float *x, const float *where, const float *s, long rows, long k, long d, int more)
{
    const size_t n = (size_t)rows * d;
    gather_k<<<PER_NUMBER(n)>>>(y, x, where, s, n, k, d, more);
}
__global__ void deposit_k(float *K, long ld, const float *S, const float *r, const float *s, size_t all, long n)
{
    size_t i = HERE;
    if (i < all) K[(size_t)r[i / n] * ld + (size_t)s[i % n]] += S[i];
}
void deposit(float *K, long ld, const float *S, const float *r, const float *s, long m, long n)
{
    const size_t all = (size_t)m * n;
    deposit_k<<<PER_NUMBER(all)>>>(K, ld, S, r, s, all, n);
}
double inner(const float *a, const float *b, size_t n)
{
    double all = 0;
    for (size_t i = 0; i < n; i += 1 << 26) {           /* in parts: a sum in 32 bits should not grow too long */
        float s;
        check(cublasSdot(blas(), n - i < 1 << 26 ? n - i : 1 << 26, a + i, 1, b + i, 1, &s), "inner product");
        all += s;
    }
    return all;
}
void inner_later(const float *a, const float *b, size_t n, float *to)
{
    check(cublasSetPointerMode(blas(), CUBLAS_POINTER_MODE_DEVICE), "pointer mode");
    check(cublasSdot(blas(), n, a, 1, b, 1, to), "inner product");
    check(cublasSetPointerMode(blas(), CUBLAS_POINTER_MODE_HOST), "pointer mode");
}
__global__ void to_unit_k(float *x, const float *square, size_t n) { size_t i = HERE; if (i < n) x[i] = *square > 1e-36f ? x[i] / sqrtf(*square) : 0; }
void to_unit(float *x, const float *square, size_t n) { to_unit_k<<<PER_NUMBER(n)>>>(x, square, n); }
__global__ void step_along_k(float *y, const float *x, float h, float most, float far1, const float *square1, float far2, const float *square2, size_t n)
{
    size_t i = HERE;
    if (i >= n) return;
    most = fminf(most, far1 / sqrtf(fmaxf(*square1, 1e-36f)));
    if (square2) most = fminf(most, far2 / sqrtf(fmaxf(*square2, 1e-36f)));
    y[i] -= h * most * x[i];
}
void step_along(float *y, const float *x, float h, float most, float far1, const float *square1, float far2, const float *square2, size_t n)
{
    step_along_k<<<PER_NUMBER(n)>>>(y, x, h, most, far1, square1, far2, square2, n);
}
__global__ void blend_k(float *y, float a, const float *x, float b, size_t n) { size_t i = HERE; if (i < n) y[i] = a * x[i] + (b == 0 ? 0 : b * y[i]); }
void blend(float *y, float a, const float *x, float b, size_t n) { blend_k<<<PER_NUMBER(n)>>>(y, a, x, b, n); }
__global__ void stretch_k(float *y, const float *x, float s, size_t n) { size_t i = HERE; if (i < n) y[i] = s * x[i]; }
void stretch(float *y, const float *x, float s, size_t n) { stretch_k<<<PER_NUMBER(n)>>>(y, x, s, n); }

/* ---------------------------------------------------------------- loops over rows: a crew of threads each */
#define ALONG(j, n) for (long j = threadIdx.x; j < (n); j += CREW)

static __device__ float total(float x, float *pool)
{
    const int t = threadIdx.x;
    pool[t] = x;
    __syncthreads();
    for (int h = CREW / 2; h; h /= 2) {
        if (t < h) pool[t] += pool[t + h];
        __syncthreads();
    }
    x = pool[0];
    __syncthreads();
    return x;
}
static __device__ float highest(float x, float *pool)
{
    const int t = threadIdx.x;
    pool[t] = x;
    __syncthreads();
    for (int h = CREW / 2; h; h /= 2) {
        if (t < h) pool[t] = fmaxf(pool[t], pool[t + h]);
        __syncthreads();
    }
    x = pool[0];
    __syncthreads();
    return x;
}

__global__ void norm_k(float *y, float *s, const float *x, const float *w, long d, float eps)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    const float *a = x + r * d;
    float q = 0;
    ALONG(j, d) q += a[j] * a[j];
    q = 1 / sqrtf(total(q, pool) / d + eps);
    if (s && !threadIdx.x) s[r] = q;
    ALONG(j, d) y[r * d + j] = w[j] * a[j] * q;
}
void rms_norm(float *y, float *s, const float *x, const float *w, long rows, long d, float eps)
{
    norm_k<<<rows, CREW>>>(y, s, x, w, d, eps);
}

__global__ void norm_back_k(float *dx, const float *dy, const float *x, const float *s, const float *w, long d, int more)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    const float *a = x + r * d, *g = dy + r * d, k = s[r];
    float *o = dx + r * d, q = 0;
    ALONG(j, d) q += w[j] * g[j] * a[j];
    q = total(q, pool) * k * k * k / d;
    ALONG(j, d) o[j] = (more ? o[j] : 0) + w[j] * g[j] * k - a[j] * q;
}
void rms_norm_back(float *dx, const float *dy, const float *x, const float *s, const float *w, long rows, long d, int more)
{
    norm_back_k<<<rows, CREW>>>(dx, dy, x, s, w, d, more);
}

__global__ void bound_k(float *c, const float *err, const float *most, size_t rows)
{
    const size_t r = HERE;
    if (r < rows && c[r] * err[r] > most[r]) c[r] *= sqrtf(most[r] / (c[r] * err[r]));
}
void bound(float *c, const float *err, const float *most, size_t rows) { bound_k<<<PER_NUMBER(rows)>>>(c, err, most, rows); }
__global__ void miss_k(float *dy, float *err, const float *y, const float *target, const float *c, long d)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    const float k = 2 * c[r] / d;
    float q = 0;
    ALONG(j, d) {
        const float e = y[r * d + j] - target[r * d + j];
        dy[r * d + j] = k * e;
        q += e * e;
    }
    q = total(q, pool) / d;
    if (!threadIdx.x) err[r] = q;
}
void miss(float *dy, float *err, const float *y, const float *target, const float *c, long rows, long d)
{
    miss_k<<<rows, CREW>>>(dy, err, y, target, c, d);
}

__global__ void apart_k(float *out, const float *a, const float *b, long d)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    float q = 0;
    ALONG(j, d) {
        const float e = b ? a[r * d + j] - b[r * d + j] : a[r * d + j];
        q += e * e;
    }
    q = total(q, pool) / d;
    if (!threadIdx.x) out[r] = q;
}
void apart(float *out, const float *a, const float *b, long rows, long d) { apart_k<<<rows, CREW>>>(out, a, b, d); }

__global__ void shorten_rows_k(float *y, const float *x, long d)
{
    __shared__ float pool[CREW];
    const float *a = x + (size_t)blockIdx.x * d;
    float *to = y + (size_t)blockIdx.x * (d / 2 + 1), high = 0;
    __half *h = (__half *)(to + 1);
    ALONG(j, d) high = fmaxf(high, fabsf(a[j]));
    pool[threadIdx.x] = high;
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 1; i < CREW; i++) high = fmaxf(high, pool[i]);
        pool[0] = to[0] = high > 0 && high < INFINITY ? ldexpf(1.f, ilogbf(high) - 14) : 1;
    }
    __syncthreads();
    const float one = 1 / pool[0];
    ALONG(j, d) h[j] = __float2half(one * a[j]);
}
void shorten_rows(float *y, const float *x, long rows, long d) { if (rows) shorten_rows_k<<<rows, CREW>>>(y, x, d); }
__global__ void lengthen_rows_k(float *x, const float *y, long d)
{
    const float *from = y + (size_t)blockIdx.x * (d / 2 + 1), scale = from[0];
    const __half *h = (const __half *)(from + 1);
    float *to = x + (size_t)blockIdx.x * d;
    ALONG(j, d) to[j] = scale * __half2float(h[j]);
}
void lengthen_rows(float *x, const float *y, long rows, long d) { if (rows) lengthen_rows_k<<<rows, CREW>>>(x, y, d); }

__global__ void agree_k(float *out, const float *x, const float *y, const float *where, long k, long d)
{
    __shared__ float pool[CREW];
    const size_t i = blockIdx.x;
    const float *a = x + (size_t)where[i] * d, *b = y + i / k * d;
    float q = 0;
    ALONG(j, d) q += a[j] * b[j];
    q = total(q, pool);
    if (!threadIdx.x) out[i] = q;
}
void agree(float *out, const float *x, const float *y, const float *where, long rows, long k, long d)
{
    agree_k<<<rows * k, CREW>>>(out, x, y, where, k, d);
}

__global__ void tally_k(float *high, float *place, float *sum, const float *x, long n, long first)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    const float *a = x + r * n, old = high[r];
    float best = -INFINITY, at = INFINITY, s = 0;
    ALONG(j, n) if (a[j] > best) { best = a[j]; at = j; }
    const float slice = highest(best, pool), top = fmaxf(slice, old);
    at = -highest(best == slice ? -at : -INFINITY, pool);       /* the first of them, as argmax gives it */
    ALONG(j, n) s += expf(a[j] - top);
    s = total(s, pool);
    if (threadIdx.x) return;
    if (slice > old) place[r] = first + at;
    sum[r] = sum[r] * expf(old - top) + s;
    high[r] = top;
}
void tally(float *high, float *place, float *sum, const float *x, long rows, long n, long first)
{
    tally_k<<<rows, CREW>>>(high, place, sum, x, n, first);
}
__global__ void diverge_k(float *out, const float *x, const float *xh, const float *xs, const float *y, const float *yh, const float *ys, long n)
{
    __shared__ float pool[CREW];
    const size_t r = blockIdx.x;
    const float *a = x + r * n, *b = y + r * n, za = xh[r] + logf(xs[r]), zb = yh[r] + logf(ys[r]);
    float s = 0;
    ALONG(j, n) s += expf(a[j] - za) * ((a[j] - za) - (b[j] - zb));
    s = total(s, pool);
    if (!threadIdx.x) out[r] += s;
}
void diverge(float *out, const float *x, const float *xh, const float *xs, const float *y, const float *yh, const float *ys, long rows, long n)
{
    diverge_k<<<rows, CREW>>>(out, x, xh, xs, y, yh, ys, n);
}

/* ---------------------------------------------------------------- attention
 * Hundreds of small products, one per text and head, would each cost a call.
 * So texts of similar length go together: they are copied into matrices of one
 * size, T x d for every text and head, filled up with zeros. */
enum { TEXTS = 4096 };                  /* at most so many texts at a time */
#define SIMILAR 0.75                    /* the shortest of a pack has this share of the longest at least */

size_t attention_room(long heads, double squares) { return heads * squares / (SIMILAR * SIMILAR) + 1; }

typedef struct { long texts, T; const unsigned *place; size_t offset; } Pack;      /* place: start and length of each text, on the card */
static Pack pack[TEXTS];
static float *room[3];                  /* three sets of padded matrices */

static int longer(const void *a, const void *b)
{
    const unsigned *x = (const unsigned *)a, *y = (const unsigned *)b;
    return x[1] != y[1] ? (x[1] < y[1]) - (x[1] > y[1]) : (x[0] > y[0]) - (x[0] < y[0]);
}
static long packs(long texts, const long *start, const long *len, long heads, long d)
{
    static unsigned *there, here[2 * TEXTS];
    static size_t size;
    if (texts > TEXTS) { fprintf(stderr, "more than %d texts at a time\n", TEXTS); exit(1); }
    if (!there) there = (unsigned *)card(2 * TEXTS);
    for (long i = 0; i < texts; i++) here[2 * i] = start[i], here[2 * i + 1] = len[i];
    qsort(here, texts, 2 * sizeof *here, longer);
    move((float *)there, (const float *)here, 2 * texts);
    long n = 0;
    size_t offset = 0, most = 0;
    for (long i = 0, k; i < texts; i = k, n++) {
        const long T = here[2 * i + 1];
        for (k = i; k < texts && here[2 * k + 1] >= SIMILAR * T;) k++;
        pack[n].texts = k - i, pack[n].T = T, pack[n].place = there + 2 * i, pack[n].offset = offset;
        offset += (k - i) * heads * T * T;
        if ((size_t)((k - i) * heads * T * d) > most) most = (k - i) * heads * T * d;
    }
    if (most > 0xffffffffu) { fprintf(stderr, "the texts of one step are too long together\n"); exit(1); }
    if (most > size) {
        size = most;
        for (int i = 0; i < 3; i++) drop(room[i]), room[i] = card(size);
    }
    return n;
}

/* rows of texts to padded matrices; `share` heads read the same keys and values */
__global__ void spread_k(float *to, const float *from, unsigned n, const unsigned *place, unsigned T, unsigned heads, unsigned share, unsigned d)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned v = i / d, j = i - v * d, u = v / T, r = v - u * T, x = u / heads, h = u - x * heads;
    to[i] = r < place[2 * x + 1] ? from[((size_t)(place[2 * x] + r) * (heads / share) + h / share) * d + j] : 0;
}
static void spread(float *to, const float *from, const Pack *k, long heads, long share, long d)
{
    const size_t n = k->texts * k->T * heads * d;
    spread_k<<<PER_NUMBER(n)>>>(to, from, n, k->place, k->T, heads, share, d);
}
/* and back; what `share` heads give for the same number is added up */
__global__ void unspread_k(float *to, const float *from, unsigned n, const unsigned *place, unsigned T, unsigned groups, unsigned share, unsigned d)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned v = i / d, j = i - v * d, u = v / T, r = v - u * T, x = u / groups, g = u - x * groups;
    if (r >= place[2 * x + 1]) return;
    float q = 0;
    for (unsigned s = 0; s < share; s++) q += from[(((size_t)(x * groups + g) * share + s) * T + r) * d + j];
    to[((size_t)(place[2 * x] + r) * groups + g) * d + j] = q;
}
static void unspread(float *to, const float *from, const Pack *k, long heads, long share, long d)
{
    const size_t n = k->texts * k->T * (heads / share) * d;
    unspread_k<<<PER_NUMBER(n)>>>(to, from, n, k->place, k->T, heads / share, share, d);
}

__global__ void choose_k(float *p, const unsigned *place, long T, long heads)     /* scores to weights: softmax over the row's own past */
{
    __shared__ float pool[CREW];
    const long r = blockIdx.x % T, x = blockIdx.x / T / heads, n = r < place[2 * x + 1] ? r + 1 : 0;
    float *a = p + (size_t)blockIdx.x * T, high = -INFINITY, sum = 0;
    ALONG(j, n) high = fmaxf(high, a[j]);
    high = highest(high, pool);
    ALONG(j, n) sum += a[j] = expf(a[j] - high);
    sum = 1 / total(sum, pool);
    ALONG(j, T) a[j] = j < n ? a[j] * sum : 0;
}
__global__ void choose_back_k(float *dp, const float *p, long T)
{
    __shared__ float pool[CREW];
    const long n = blockIdx.x % T + 1;
    const float *a = p + (size_t)blockIdx.x * T;
    float *o = dp + (size_t)blockIdx.x * T, mean = 0;
    ALONG(j, n) mean += a[j] * o[j];
    mean = total(mean, pool);
    ALONG(j, T) o[j] = j < n ? a[j] * (o[j] - mean) : 0;
}

void attention(float *z, float *p, const float *Q, const float *K, const float *V, long texts,
               const long *start, const long *len, long heads, long groups, long d, float scale)
{
    const long n = packs(texts, start, len, heads, d), share = heads / groups;
    for (const Pack *k = pack; k < pack + n; k++) {
        const long T = k->T, a = T * d, count = k->texts * heads;
        float *w = p + k->offset;
        spread(room[0], Q, k, heads, 1, d), spread(room[1], K, k, heads, share, d);
        gemms(0, 1, T, T, d, scale, room[0], d, a, room[1], d, a, 0, w, T, T * T, count);
        choose_k<<<count * T, CREW>>>(w, k->place, T, heads);
        spread(room[1], V, k, heads, share, d);
        gemms(0, 0, T, d, T, 1, w, T, T * T, room[1], d, a, 0, room[0], d, a, count);
        unspread(z, room[0], k, heads, 1, d);
    }
}
__global__ void read_by_k(float *got, const float *p, const float *w, const unsigned *place, long T, long heads)     /* a crew for every row: over the heads, and in each over the rows that follow */
{
    __shared__ float pool[CREW];
    const long j = blockIdx.x % T, x = blockIdx.x / T, at = place[2 * x], n = (long)place[2 * x + 1] - j;
    if (n <= 0) return;
    const float *a = p + (size_t)x * heads * T * T;
    float sum = 0;
    ALONG(e, heads * n) { const long i = j + e % n; const float q = a[(e / n * T + i) * T + j]; sum += w[at + i] * q * q; }
    sum = total(sum, pool);
    if (!threadIdx.x) got[at + j] += sum / heads;
}
void read_by(float *got, const float *p, const float *w, long texts, const long *start, const long *len, long heads, long d)
{
    const long n = packs(texts, start, len, heads, d);
    for (const Pack *k = pack; k < pack + n; k++) read_by_k<<<k->texts * k->T, CREW>>>(got, p + k->offset, w, k->place, k->T, heads);
}
void attention_back(float *dQ, float *dK, float *dV, float *dp, const float *dz, const float *p, const float *Q,
                    const float *K, const float *V, long texts, const long *start, const long *len, long heads,
                    long groups, long d, float scale)
{
    const long n = packs(texts, start, len, heads, d), share = heads / groups;
    for (const Pack *k = pack; k < pack + n; k++) {
        const long T = k->T, a = T * d, count = k->texts * heads;
        const float *w = p + k->offset;
        float *dw = dp + k->offset;
        spread(room[0], dz, k, heads, 1, d), spread(room[1], V, k, heads, share, d);
        gemms(0, 1, T, T, d, 1, room[0], d, a, room[1], d, a, 0, dw, T, T * T, count);
        gemms(1, 0, T, d, T, 1, w, T, T * T, room[0], d, a, 0, room[2], d, a, count);
        unspread(dV, room[2], k, heads, share, d);
        choose_back_k<<<count * T, CREW>>>(dw, w, T);
        spread(room[1], K, k, heads, share, d);
        gemms(0, 0, T, d, T, scale, dw, T, T * T, room[1], d, a, 0, room[2], d, a, count);
        unspread(dQ, room[2], k, heads, 1, d);
        spread(room[0], Q, k, heads, 1, d);
        gemms(1, 0, T, d, T, scale, dw, T, T * T, room[0], d, a, 0, room[2], d, a, count);
        unspread(dK, room[2], k, heads, share, d);
    }
}

__global__ void choose_on_k(float *p, long rows, long before)
{
    __shared__ float pool[CREW];
    const long T = before + rows, n = before + blockIdx.x % rows + 1;
    float *a = p + (size_t)blockIdx.x * T, high = -INFINITY, sum = 0;
    ALONG(j, n) high = fmaxf(high, a[j]);
    high = highest(high, pool);
    ALONG(j, n) sum += a[j] = expf(a[j] - high);
    sum = 1 / total(sum, pool);
    ALONG(j, T) a[j] = j < n ? a[j] * sum : 0;
}
void attention_on(float *z, float *p, const float *Q, const float *K, const float *V, long rows, long before,
                  long heads, long groups, long d, float scale)
{
    const long hd = heads * d, gd = groups * d, share = heads / groups, T = before + rows, one = rows * T;
    for (long s = 0; s < share; s++)
        gemms(0, 1, rows, T, d, scale, Q + s * d, hd, share * d, K, gd, d, 0, p + s * one, T, share * one, groups);
    choose_on_k<<<heads * rows, CREW>>>(p, rows, before);
    for (long s = 0; s < share; s++)
        gemms(0, 0, rows, d, T, 1, p + s * one, T, share * one, V, gd, d, 0, z + s * d, hd, share * d, groups);
}
__global__ void settle_k(float *K, float *V, const float *k, const float *v, const float *at, long room, long gd)
{
    const long i = blockIdx.x;
    ALONG(c, gd) {
        const long to = (i * room + (long)at[i]) * gd + c;
        K[to] = k[i * gd + c], V[to] = v[i * gd + c];
    }
}
__global__ void attention_each_k(float *z, float *p, const float *Q, const float *K, const float *V, const float *at, long room, long heads, long share, long gd, long d, float scale)
{
    __shared__ float pool[CREW];
    const long i = blockIdx.x / heads, h = blockIdx.x % heads, n = (long)at[i] + 1, from = i * room * gd + h / share * d;
    const float *q = Q + (i * heads + h) * d;
    float *a = p + blockIdx.x * room, high = -INFINITY, sum = 0;
    K += from, V += from, z += (i * heads + h) * d;
    ALONG(j, n) {
        float s = 0;
        for (long c = 0; c < d; c++) s += q[c] * K[j * gd + c];
        a[j] = s * scale, high = fmaxf(high, a[j]);
    }
    high = highest(high, pool);
    ALONG(j, n) sum += a[j] = expf(a[j] - high);
    sum = total(sum, pool);
    ALONG(c, d) {
        float s = 0;
        for (long j = 0; j < n; j++) s += a[j] * V[j * gd + c];
        z[c] = s / sum;
    }
}
void attention_each(float *z, float *p, const float *Q, const float *k, const float *v, float *K, float *V, const float *at,
                    long room, long texts, long heads, long groups, long d, float scale)
{
    settle_k<<<texts, CREW>>>(K, V, k, v, at, room, groups * d);
    attention_each_k<<<texts * heads, CREW>>>(z, p, Q, K, V, at, room, heads, heads / groups, groups * d, d, scale);
}

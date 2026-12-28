/* The arithmetic of ops.h in plain C. OpenMP spreads the loops over the cores;
 * the compiler turns the inner ones into vector instructions. */
#include "ops.h"

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define LOOP _Pragma("omp parallel for schedule(static)")
#define EACH _Pragma("omp simd")
#define ALL _Pragma("omp parallel for simd schedule(static)")

/* ---------------------------------------------------------------- memory */
enum { HEAD = 64, LARGE_PAGE = 1 << 21 };        /* every array is preceded by its size */
static double in_use, most, top, base, limit = 1e9;

/* Large arrays ask for pages of 2 MB: with small ones the processor loses time looking up where the rows of a matrix are. */
static void *pages(size_t bytes)
{
    const size_t unit = bytes >= 2 * LARGE_PAGE ? LARGE_PAGE : 64;
    void *p = aligned_alloc(unit, (bytes + unit - 1) / unit * unit);
    if (!p) { fprintf(stderr, "no room for %.2f GB\n", bytes * 1e-9); exit(1); }
#ifdef MADV_HUGEPAGE
    if (unit == LARGE_PAGE) madvise(p, bytes / unit * unit, MADV_HUGEPAGE);
#endif
    return p;
}
static float *fresh(size_t n, int counts)
{
    if (counts && in_use + n * 4e-9 > limit) fprintf(stderr, "%.2f GB are allowed and %.2f taken: no room for %.2f more\n", limit, in_use, n * 4e-9), exit(1);
    char *p = pages(HEAD + n * sizeof(float));
    *(double *)p = counts ? n * 4e-9 : 0;
    in_use += *(double *)p;
    if (in_use > most) most = in_use;
    if (in_use > top) top = in_use;
    return (float *)(p + HEAD);
}
const char *ops_name(void)
{
    static char s[64];
    snprintf(s, sizeof s, "processor, %d threads", omp_get_max_threads());
    return s;
}
float *card(size_t n) { return fresh(n, 1); }
float *ram(size_t n) { return fresh(n, 0); }
void drop(float *x)
{
    if (!x) return;
    char *p = (char *)x - HEAD;
    in_use -= *(double *)p;
    free(p);
}
int is_card(const float *x) { (void)x; return 1; }                     /* there is only one kind of memory here */
double card_peak(void) { return most; }
double card_since(void) { const double x = top - base; base = top = in_use; return x; }
double card_free(void)                  /* what could be had: also the memory that only holds copies of files */
{
    double kb = 0;
    char line[256];
    FILE *f = fopen("/proc/meminfo", "r");
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lf", &kb) == 1) break;
    if (f) fclose(f);
    kb = kb ? kb * 1.024e-6 : 1e-9 * sysconf(_SC_AVPHYS_PAGES) * sysconf(_SC_PAGESIZE);
    return kb < limit - in_use ? kb : limit - in_use;
}
void card_limit(double GB) { limit = GB; }
/* Long arrays in pieces, by all threads. On a machine with several processors a page lies near the one that writes to it first. */
#define PIECES(n) _Pragma("omp parallel for schedule(static) if (n > 1 << 18)") for (size_t i = 0; i < n; i += 1 << 14)
#define PIECE(n) ((n) - i < 1 << 14 ? (n) - i : 1 << 14)
void move(float *to, const float *from, size_t n) { PIECES(n) memcpy(to + i, from + i, PIECE(n) * sizeof *to); }
void zero(float *x, size_t n) { PIECES(n) memset(x + i, 0, PIECE(n) * sizeof *x); }
void finish(void) {}
void fast(int on) { (void)on; }

/* ---------------------------------------------------------------- matrix product
 * What stays where decides the speed. The innermost loop keeps a tile of the result in the registers. Around it a core keeps MC rows
 * of A and of the result in its own cache until these rows have seen all columns of a block of B. That block (KB x NC numbers) waits
 * in the cache that all cores share. So the result travels to main memory and back once for every KB columns of A. Both factors are
 * copied into narrow strips, which the innermost loop reads in order. A stays where it is if the result has few columns: then the
 * copy would take longer than what it saves. */
#if defined __AVX512F__
enum { VL = 16, MR = 14 };
#define TILE_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13)
#elif defined __AVX__
enum { VL = 8, MR = 6 };
#define TILE_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5)
#else
enum { VL = 4, MR = 6 };
#define TILE_ROWS(X) X(0) X(1) X(2) X(3) X(4) X(5)
#endif
enum { NR = 2 * VL, KC = 256, KB = 4 * KC, MC = 84, NC = 1536, FEW = 192 };
typedef float vec __attribute__((vector_size(4 * VL), aligned(4), may_alias));

/* c += alpha a b for MR x k numbers of A, number (i, p) at a[i * down + p * right], and a strip of B */
static inline __attribute__((always_inline)) void tile(long k, const float *restrict a, long down, long right, const float *restrict b, float alpha, float *restrict c, long ldc, long m, long n)
{
#define START(i) vec l##i = {0}, r##i = {0};
#define STEP(i) l##i += a[i * down] * l; r##i += a[i * down] * r;
#define ADD(i) ((vec *)(c + i * ldc))[0] += alpha * l##i; ((vec *)(c + i * ldc))[1] += alpha * r##i;
#define SPILL(i) *(vec *)t[i] = l##i; *(vec *)(t[i] + VL) = r##i;
    TILE_ROWS(START)
    for (; k; k--, a += right, b += NR) {
        const vec l = *(const vec *)b, r = *(const vec *)(b + VL);
        TILE_ROWS(STEP)
    }
    if (m == MR && n == NR) { TILE_ROWS(ADD) return; }
    float t[MR][NR];
    TILE_ROWS(SPILL)
    for (long i = 0; i < m; i++)
        for (long j = 0; j < n; j++) c[i * ldc + j] += alpha * t[i][j];
}
static __attribute__((noinline)) void tile_of_strips(long k, const float *a, const float *b, float alpha, float *c, long ldc, long m, long n) { tile(k, a, 1, MR, b, alpha, c, ldc, m, n); }
static __attribute__((noinline)) void tile_in_place(long k, const float *a, long lda, const float *b, float alpha, float *c, long ldc, long n) { tile(k, a, lda, 1, b, alpha, c, ldc, MR, n); }

static float *room(int which, size_t n)         /* strips of each thread that calls gemm */
{
    static _Thread_local float *have[3];
    static _Thread_local size_t size[3];
    if (n > size[which]) {
        free(have[which]);
        size[which] = n + n / 4;
        have[which] = pages(size[which] * sizeof(float));
    }
    return have[which];
}
static void strips_of_A(float *q, const float *A, long lda, int ta, long m, long k)              /* k x MR numbers for every MR rows, filled up with zeros */
{
    for (; m > 0; m -= MR, q += MR * k, A += MR * (ta ? 1 : lda)) {
        const long left = m < MR ? m : MR;
        if (left < MR) memset(q, 0, MR * k * sizeof *q);
        if (ta && left == MR) for (long p = 0; p < k; p++) for (long i = 0; i < MR; i++) q[p * MR + i] = A[p * lda + i];
        else if (ta) for (long p = 0; p < k; p++) for (long i = 0; i < left; i++) q[p * MR + i] = A[p * lda + i];
        else for (long i = 0; i < left; i++) for (long p = 0; p < k; p++) q[p * MR + i] = A[i * lda + p];
    }
}
static void strip_of_B(float *q, const float *B, long ldb, int tb, long n, long k)              /* k x NR numbers, filled up with zeros */
{
    if (n < NR) memset(q, 0, NR * k * sizeof *q);
    if (tb) {
        const long whole = n == NR ? k / VL * VL : 0;
        for (long p = 0; p < whole; p += VL) for (long j = 0; j < NR; j++) for (long i = 0; i < VL; i++) q[(p + i) * NR + j] = B[j * ldb + p + i];
        for (long j = 0; j < n; j++) for (long p = whole; p < k; p++) q[p * NR + j] = B[j * ldb + p];
    } else for (long p = 0; p < k; p++) memcpy(q + p * NR, B + p * ldb, n * sizeof *q);
}

void gemm(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
          const float *B, long ldb, float beta, float *C, long ldc)
{
    if (m == 1 && !ta && tb) {          /* one row, as when a model speaks: plain inner products, nothing is copied */
#pragma omp parallel for schedule(static) if (n * k > 100000)
        for (long j = 0; j < n; j++) {
            const float *w = B + j * ldb;
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (long p = 0; p < k; p++) s += A[p] * w[p];
            C[j] = alpha * s + (beta ? beta * C[j] : 0);
        }
        return;
    }
    const long wide = n < NC ? n : NC, deep = k < KB ? k : KB, threads = omp_in_parallel() ? 1 : omp_get_max_threads();
    const int in_place = !ta && n <= FEW, big = m * n * k > 200000;
    long mc = m / (4 * threads) / MR * MR, jc = wide;                           /* pieces of the work: rows of A, all columns of B's block ... */
    if (threads > 1 && m < 4 * threads * MR) mc = m, jc = (wide / (4 * threads) + NR) / NR * NR;        /* ... or all rows and some columns, if there are few rows */
    mc = mc > MC ? MC : mc < MR ? MR : mc;
    const int common = mc == m && jc < wide && !in_place;                       /* then all cores read the same strips of A */
    float *b = room(1, (wide + NR - 1) / NR * NR * deep), *all = common ? room(2, (m + MR - 1) / MR * MR * deep) : NULL;
#pragma omp parallel if (big)
    {
        float *a = room(0, MC * KC);
        for (long j0 = 0; j0 < n; j0 += NC)
            for (long k0 = 0; k0 < k; k0 += KB) {
                const long nc = n - j0 < NC ? n - j0 : NC, kb = k - k0 < KB ? k - k0 : KB;
                if (common) {
#pragma omp for schedule(static) nowait
                    for (long s = 0; s < kb; s += KC)
                        strips_of_A(all + s * ((m + MR - 1) / MR * MR), ta ? A + (k0 + s) * lda : A + k0 + s, lda, ta, m, kb - s < KC ? kb - s : KC);
                }
#pragma omp for schedule(static)
                for (long j = 0; j < nc; j += NR)                               /* one slice of KC columns behind the other */
                    for (long s = 0; s < kb; s += KC) {
                        const long kc = kb - s < KC ? kb - s : KC, at = k0 + s;
                        strip_of_B(b + s * ((nc + NR - 1) / NR * NR) + j * kc, tb ? B + (j0 + j) * ldb + at : B + at * ldb + j0 + j, ldb, tb, nc - j < NR ? nc - j : NR, kc);
                    }
#pragma omp for collapse(2) schedule(dynamic)
                for (long i0 = 0; i0 < m; i0 += mc) for (long j1 = 0; j1 < nc; j1 += jc) {
                    const long rows = m - i0 < mc ? m - i0 : mc, j2 = nc - j1 < jc ? nc : j1 + jc;
                    if (!k0 && beta != 1)
                        for (long i = i0; i < i0 + rows; i++)
                            for (long j = j0 + j1; j < j0 + j2; j++) C[i * ldc + j] = beta ? beta * C[i * ldc + j] : 0;
                    for (long s = 0; s < kb; s += KC) {
                        const long kc = kb - s < KC ? kb - s : KC;
                        const float *x = ta ? A + (k0 + s) * lda + i0 : A + i0 * lda + k0 + s, *strips = b + s * ((nc + NR - 1) / NR * NR);
                        const long whole = in_place ? rows / MR * MR : 0;      /* so many rows need no copy */
                        const float *mine = common ? all + s * ((m + MR - 1) / MR * MR) : a;
                        if (whole < rows && !common) strips_of_A(a, ta ? x + whole : x + whole * lda, lda, ta, rows - whole, kc);
                        for (long j = j1; j < j2; j += NR) {
                            const long columns = nc - j < NR ? nc - j : NR;
                            for (long i = 0; i < whole; i += MR) tile_in_place(kc, x + i * lda, lda, strips + j * kc, alpha, C + (i0 + i) * ldc + j0 + j, ldc, columns);
                            for (long i = whole; i < rows; i += MR)
                                tile_of_strips(kc, mine + (i - whole) * kc, strips + j * kc, alpha, C + (i0 + i) * ldc + j0 + j, ldc, rows - i < MR ? rows - i : MR, columns);
                        }
                    }
                }
            }
    }
}

/* ---------------------------------------------------------------- loops over single numbers */
static inline float expo(float x)       /* e^x to two parts in ten million; written so that the compiler can vectorize it */
{
    x = x < -87 ? -87 : x > 88 ? 88 : x;
    const float n = floorf(x * 1.44269504f + 0.5f), r = x - n * 0.693359375f + n * 2.12194440e-4f;
    float y = 1.9875691500e-4f;
    y = y * r + 1.3981999507e-3f;
    y = y * r + 8.3334519073e-3f;
    y = y * r + 4.1665795894e-2f;
    y = y * r + 1.6666665459e-1f;
    y = y * r + 5.0000001201e-1f;
    y = y * r * r + r + 1;
    const union { int32_t i; float f; } two = {((int32_t)n + 127) << 23};
    return y * two.f;
}
static inline float gate(float x) { return 1 / (1 + expo(-x)); }

void add_row(float *y, const float *x, long rows, long d)
{
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) for (long j = 0; j < d; j++) y[r * d + j] += x[j];
}
void add(float *y, const float *x, size_t n)
{
    ALL for (size_t i = 0; i < n; i++) y[i] += x[i];
}
void silu(float *m, const float *g, const float *u, size_t n)
{
    ALL for (size_t i = 0; i < n; i++) m[i] = g[i] * gate(g[i]) * u[i];
}
void silu_back(float *g, float *u, const float *dm, size_t n)
{
    ALL for (size_t i = 0; i < n; i++) {
        const float x = g[i], s = gate(x);
        g[i] = dm[i] * u[i] * s * (1 + x * (1 - s));
        u[i] = dm[i] * x * s;
    }
}
void adam(float *p, float *m, float *v, const float *g, size_t n, float rate, int step)
{
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float a = rate / (1 - pow(0.9, step)), s = 1 / sqrt(1 - pow(0.999, step));
    ALL for (size_t i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        p[i] -= a * m[i] / (sqrtf(v[i]) * s + eps);
    }
}

/* ---------------------------------------------------------------- loops over rows */
void rms_norm(float *y, float *s, const float *x, const float *w, long rows, long d, float eps)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + r * d;
        float *o = y + r * d, q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < d; j++) q += a[j] * a[j];
        q = 1 / sqrtf(q / d + eps);
        if (s) s[r] = q;
        EACH for (long j = 0; j < d; j++) o[j] = w[j] * a[j] * q;
    }
}
void rms_norm_back(float *dx, const float *dy, const float *x, const float *s, const float *w, long rows, long d, int more)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + r * d, *g = dy + r * d;
        float *o = dx + r * d, q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < d; j++) q += w[j] * g[j] * a[j];
        q *= s[r] * s[r] * s[r] / d;
        EACH for (long j = 0; j < d; j++) o[j] = (more ? o[j] : 0) + w[j] * g[j] * s[r] - a[j] * q;
    }
}
void turn(float *x, long rows, long heads, long d, const float *pos, const float *cs, int back)
{
    const long h = d / 2;
    LOOP for (long r = 0; r < rows; r++) {
        const float *c = cs + (long)pos[r] * d, *s = c + h;
        for (long i = 0; i < heads; i++) {
            float *a = x + (r * heads + i) * d, *b = a + h;
            EACH for (long j = 0; j < h; j++) {
                const float u = a[j], v = b[j], t = back ? -s[j] : s[j];
                a[j] = u * c[j] - v * t;
                b[j] = v * c[j] + u * t;
            }
        }
    }
}
void bound(float *c, const float *err, const float *most, size_t rows)
{
    for (size_t r = 0; r < rows; r++) if (c[r] * err[r] > most[r]) c[r] *= sqrtf(most[r] / (c[r] * err[r]));
}
void miss(float *dy, float *err, const float *y, const float *target, const float *c, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = y + r * d, *b = target + r * d;
        float *o = dy + r * d, q = 0, k = 2 * c[r] / d;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < d; j++) {
            const float e = a[j] - b[j];
            o[j] = k * e;
            q += e * e;
        }
        err[r] = q / d;
    }
}
void apart(float *out, const float *a, const float *b, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *x = a + r * d, *y = b ? b + r * d : NULL;
        float q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < d; j++) {
            const float e = y ? x[j] - y[j] : x[j];
            q += e * e;
        }
        out[r] = q / d;
    }
}
void weigh(float *y, const float *a, const float *b, const float *s, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *x = a + r * d, *z = b ? b + r * d : NULL, k = s[r];
        float *o = y + r * d;
        EACH for (long j = 0; j < d; j++) o[j] = k * (z ? x[j] - z[j] : x[j]);
    }
}
void tally(float *high, float *place, float *sum, const float *x, long rows, long n, long first)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + r * n, old = high[r];
        float top = old, s = 0;
#pragma omp simd reduction(max : top)
        for (long j = 0; j < n; j++) top = a[j] > top ? a[j] : top;
        if (top > old) for (long j = 0; j < n; j++) if (a[j] == top) { place[r] = first + j; break; }
#pragma omp simd reduction(+ : s)
        for (long j = 0; j < n; j++) s += expo(a[j] - top);
        sum[r] = sum[r] * expo(old - top) + s, high[r] = top;
    }
}
void diverge(float *out, const float *x, const float *xh, const float *xs, const float *y, const float *yh, const float *ys, long rows, long n)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + r * n, *b = y + r * n, za = xh[r] + logf(xs[r]), zb = yh[r] + logf(ys[r]);
        float s = 0;
#pragma omp simd reduction(+ : s)
        for (long j = 0; j < n; j++) s += expo(a[j] - za) * ((a[j] - za) - (b[j] - zb));
        out[r] += s;
    }
}
void shorten(float *y, const float *x, float scale, size_t n)
{
    _Float16 *h = (_Float16 *)y;
    const float k = 1 / scale;
    ALL for (size_t i = 0; i < n; i++) h[i] = k * x[i];
}
void lengthen(float *x, const float *y, float scale, size_t n)
{
    const _Float16 *h = (const _Float16 *)y;
    ALL for (size_t i = 0; i < n; i++) x[i] = scale * h[i];
}
void shorten_rows(float *y, const float *x, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + r * d;
        float *to = y + r * (d / 2 + 1), high = 0;
        _Float16 *h = (_Float16 *)(to + 1);
#pragma omp simd reduction(max : high)
        for (long j = 0; j < d; j++) high = fabsf(a[j]) > high ? fabsf(a[j]) : high;
        const float scale = high > 0 && high < INFINITY ? ldexpf(1, ilogbf(high) - 14) : 1, one = 1 / scale;
        to[0] = scale;
        EACH for (long j = 0; j < d; j++) h[j] = one * a[j];
    }
}
void lengthen_rows(float *x, const float *y, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *from = y + r * (d / 2 + 1), scale = from[0];
        const _Float16 *h = (const _Float16 *)(from + 1);
        float *to = x + r * d;
        EACH for (long j = 0; j < d; j++) to[j] = scale * h[j];
    }
}
void brief(float *y, const float *x, size_t n)
{
    unsigned short *h = (unsigned short *)y;
    ALL for (size_t i = 0; i < n; i++) {
        unsigned v;
        memcpy(&v, x + i, sizeof v);
        h[i] = (v + 0x7fffu + (v >> 16 & 1)) >> 16;     /* to the nearest; from the middle to the even one */
    }
}
static float *full(const float *y, size_t n)
{
    const unsigned short *h = (const unsigned short *)y;
    float *x = ram(n);
    ALL for (size_t i = 0; i < n; i++) { const unsigned v = (unsigned)h[i] << 16; memcpy(x + i, &v, sizeof v); }
    return x;
}
void halves(float *hi, float *lo, const float *x, size_t n) { (void)hi, (void)lo, (void)x, (void)n; }          /* is_brief() keeps everybody from asking */
int is_brief(const float *x, size_t n) { (void)x, (void)n; return 0; }
void gemm_brief(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
                const float *B, long ldb, float beta, float *C, long ldc)
{
    float *a = full(A, (ta ? k : m) * lda), *b = full(B, (tb ? n : k) * ldb);
    gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, C, ldc);
    drop(a), drop(b);
}
int round_columns(float *W, float *e, const float *p, const float *l, long rows, long n, long at, int bits, float *code, float *step)
{
    (void)W, (void)e, (void)p, (void)l, (void)rows, (void)n, (void)at, (void)bits, (void)code, (void)step;
    return 0;
}
void squares(float *sum, const float *x, const float *w, const float *from, long rows, long d)
{
#pragma omp parallel for schedule(static)
    for (long j = 0; j < d; j += 64) {
        const long n = d - j < 64 ? d - j : 64;
        for (long r = 0; r < rows; r++) {
            const float c = w[from ? (long)from[r] : r], *v = x + r * d + j;
            for (long i = 0; i < n; i++) sum[j + i] += c * v[i] * v[i];
        }
    }
}
static void group_of(const uint32_t *code, float step, float *w)
{
    const unsigned char *c = (const unsigned char *)code;
    for (int j = 0; j < 16; j++) w[2 * j] = step * ((c[j] & 15) - 8), w[2 * j + 1] = step * ((c[j] >> 4) - 8);
}
void unpack(float *W, const float *code, const float *step, size_t groups)
{
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < groups; g++) group_of((const uint32_t *)code + 4 * g, ((const _Float16 *)step)[g], W + 32 * g);
}
void thin(float *y, const float *x, long rows, const float *code, const float *step, long out, long in, float *room)
{
    if (rows > 4) {
        unpack(room, code, step, in * out / 32);
        gemm(0, 1, rows, out, in, 1, x, in, room, in, 0, y, out);
        return;
    }
    const long groups = in / 32;
#pragma omp parallel for schedule(static)
    for (long o = 0; o < out; o++) {
        float sum[4] = {0}, w[32];
        for (long g = 0; g < groups; g++) {
            group_of((const uint32_t *)code + 4 * (o * groups + g), ((const _Float16 *)step)[o * groups + g], w);
            for (long r = 0; r < rows; r++) {
                const float *v = x + r * in + 32 * g;
                float part = 0;
#pragma omp simd reduction(+ : part)
                for (int j = 0; j < 32; j++) part += w[j] * v[j];
                sum[r] += part;
            }
        }
        for (long r = 0; r < rows; r++) y[r * out + o] = sum[r];
    }
}
float largest(const float *x, size_t n)
{
    float m = 0;
#pragma omp parallel for simd schedule(static) reduction(max : m)
    for (size_t i = 0; i < n; i++) m = fabsf(x[i]) > m ? fabsf(x[i]) : m;
    return m;
}
void pick(float *y, const float *x, const float *from, const float *s, long rows, long d)
{
    LOOP for (long r = 0; r < rows; r++) {
        const float *a = x + (long)from[r] * d, k = s ? s[r] : 1;
        float *o = y + r * d;
        EACH for (long j = 0; j < d; j++) o[j] = k * a[j];
    }
}
void gather(float *y, const float *x, const float *where, const float *s, long rows, long k, long d, int more)
{
    LOOP for (long r = 0; r < rows; r++) {
        float *o = y + r * d;
        if (!more) memset(o, 0, d * sizeof *o);
        for (long i = r * k; i < (r + 1) * k; i++) {
            const float *a = x + (long)where[i] * d, w = s ? s[i] : 1;
            EACH for (long j = 0; j < d; j++) o[j] += w * a[j];
        }
    }
}
void agree(float *out, const float *x, const float *y, const float *where, long rows, long k, long d)
{
    LOOP for (long i = 0; i < rows * k; i++) {
        const float *a = x + (long)where[i] * d, *b = y + i / k * d;
        float q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < d; j++) q += a[j] * b[j];
        out[i] = q;
    }
}
void deposit(float *K, long ld, const float *S, const float *r, const float *s, long m, long n)
{
    LOOP for (long i = 0; i < m; i++) {
        float *k = K + (long)r[i] * ld;
        for (long j = 0; j < n; j++) k[(long)s[j]] += S[i * n + j];
    }
}
double inner(const float *a, const float *b, size_t n)
{
    enum { PART = 1 << 16 };            /* summed in fixed parts, so the result does not depend on the threads */
    const long parts = (n + PART - 1) / PART;
    double *s = calloc(parts, sizeof *s), all = 0;
    LOOP for (long p = 0; p < parts; p++) {
        const size_t end = (size_t)(p + 1) * PART < n ? (size_t)(p + 1) * PART : n;
        double q = 0;
#pragma omp simd reduction(+ : q)
        for (size_t i = (size_t)p * PART; i < end; i++) q += (double)a[i] * b[i];
        s[p] = q;
    }
    for (long p = 0; p < parts; p++) all += s[p];
    free(s);
    return all;
}
void inner_later(const float *a, const float *b, size_t n, float *to) { *to = inner(a, b, n); }
void to_unit(float *x, const float *square, size_t n)
{
    const float s = *square > 1e-36f ? 1 / sqrtf(*square) : 0;
    #pragma omp parallel for simd
    for (size_t i = 0; i < n; i++) x[i] *= s;
}
void step_along(float *y, const float *x, float h, float most, float far1, const float *square1, float far2, const float *square2, size_t n)
{
    most = fminf(most, far1 / sqrtf(fmaxf(*square1, 1e-36f)));
    if (square2) most = fminf(most, far2 / sqrtf(fmaxf(*square2, 1e-36f)));
    #pragma omp parallel for simd
    for (size_t i = 0; i < n; i++) y[i] -= h * most * x[i];
}
void blend(float *y, float a, const float *x, float b, size_t n)
{
    if (b == 0) { ALL for (size_t i = 0; i < n; i++) y[i] = a * x[i]; }          /* y may hold anything then */
    else { ALL for (size_t i = 0; i < n; i++) y[i] = a * x[i] + b * y[i]; }
}
void stretch(float *y, const float *x, float s, size_t n)
{
    ALL for (size_t i = 0; i < n; i++) y[i] = s * x[i];
}

/* ---------------------------------------------------------------- attention: every text and head is a small job of its own */
static void choose(float *p, long rows, long before)    /* scores to weights: softmax over each row's own past */
{
    const long T = before + rows;
    for (long r = 0; r < rows; r++, p += T) {
        const long n = before + r + 1;
        float high = p[0], sum = 0;
#pragma omp simd reduction(max : high)
        for (long j = 0; j < n; j++) high = p[j] > high ? p[j] : high;
#pragma omp simd reduction(+ : sum)
        for (long j = 0; j < n; j++) sum += p[j] = expo(p[j] - high);
        sum = 1 / sum;
        EACH for (long j = 0; j < n; j++) p[j] *= sum;
        for (long j = n; j < T; j++) p[j] = 0;
    }
}
static void choose_back(float *dp, const float *p, long T)
{
    for (long r = 0; r < T; r++, p += T, dp += T) {
        float mean = 0;
#pragma omp simd reduction(+ : mean)
        for (long j = 0; j <= r; j++) mean += p[j] * dp[j];
        EACH for (long j = 0; j <= r; j++) dp[j] = p[j] * (dp[j] - mean);
        for (long j = r + 1; j < T; j++) dp[j] = 0;
    }
}
size_t attention_room(long heads, double squares) { return heads * squares; }
static size_t *places(long texts, const long *len, long heads)
{
    size_t *at = malloc((texts + 1) * sizeof *at);
    at[0] = 0;
    for (long i = 0; i < texts; i++) at[i + 1] = at[i] + heads * len[i] * len[i];
    return at;
}

void attention(float *z, float *p, const float *Q, const float *K, const float *V, long texts,
               const long *start, const long *len, long heads, long groups, long d, float scale)
{
    const long hd = heads * d, gd = groups * d, share = heads / groups;
    size_t *at = places(texts, len, heads);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (long i = 0; i < texts; i++)
        for (long h = 0; h < heads; h++) {
            const long T = len[i], g = h / share * d;
            float *w = p + at[i] + h * T * T;
            gemm(0, 1, T, T, d, scale, Q + start[i] * hd + h * d, hd, K + start[i] * gd + g, gd, 0, w, T);
            choose(w, T, 0);
            gemm(0, 0, T, d, T, 1, w, T, V + start[i] * gd + g, gd, 0, z + start[i] * hd + h * d, hd);
        }
    free(at);
}
void read_by(float *got, const float *p, const float *w, long texts, const long *start, const long *len, long heads, long d)
{
    (void)d;
    size_t *at = places(texts, len, heads);
#pragma omp parallel for schedule(dynamic)
    for (long i = 0; i < texts; i++) {
        const long T = len[i];
        float *g = got + start[i];
        for (long h = 0; h < heads; h++)
            for (long r = 0; r < T; r++) {
                const float *a = p + at[i] + (h * T + r) * T, much = w[start[i] + r] / heads;
                for (long j = 0; j <= r; j++) g[j] += much * a[j] * a[j];
            }
    }
    free(at);
}
void attention_on(float *z, float *p, const float *Q, const float *K, const float *V, long rows, long before,
                  long heads, long groups, long d, float scale)
{
    const long hd = heads * d, gd = groups * d, share = heads / groups, T = before + rows;
#pragma omp parallel for schedule(dynamic)
    for (long h = 0; h < heads; h++) {
        float *w = p + h * rows * T;
        gemm(0, 1, rows, T, d, scale, Q + h * d, hd, K + h / share * d, gd, 0, w, T);
        choose(w, rows, before);
        gemm(0, 0, rows, d, T, 1, w, T, V + h / share * d, gd, 0, z + h * d, hd);
    }
}
void attention_each(float *z, float *p, const float *Q, const float *k, const float *v, float *K, float *V, const float *at,
                    long room, long texts, long heads, long groups, long d, float scale)
{
    const long hd = heads * d, gd = groups * d;
    for (long i = 0; i < texts; i++) {
        const long before = at[i];
        float *Ki = K + i * room * gd, *Vi = V + i * room * gd;
        memcpy(Ki + before * gd, k + i * gd, gd * sizeof *k), memcpy(Vi + before * gd, v + i * gd, gd * sizeof *v);
        attention_on(z + i * hd, p, Q + i * hd, Ki, Vi, 1, before, heads, groups, d, scale);
    }
}
void attention_back(float *dQ, float *dK, float *dV, float *dp, const float *dz, const float *p, const float *Q,
                    const float *K, const float *V, long texts, const long *start, const long *len, long heads,
                    long groups, long d, float scale)
{
    const long hd = heads * d, gd = groups * d, share = heads / groups;
    size_t *at = places(texts, len, heads);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (long i = 0; i < texts; i++)
        for (long g = 0; g < groups; g++)
            for (long h = g * share; h < (g + 1) * share; h++) {        /* these heads read the same keys and values */
                const long T = len[i], qa = start[i] * hd + h * d, ka = start[i] * gd + g * d;
                const float *w = p + at[i] + h * T * T, first = h > g * share;
                float *dw = dp + at[i] + h * T * T;
                gemm(0, 1, T, T, d, 1, dz + qa, hd, V + ka, gd, 0, dw, T);
                gemm(1, 0, T, d, T, 1, w, T, dz + qa, hd, first, dV + ka, gd);
                choose_back(dw, w, T);
                gemm(0, 0, T, d, T, scale, dw, T, K + ka, gd, 0, dQ + qa, hd);
                gemm(1, 0, T, d, T, scale, dw, T, Q + qa, hd, first, dK + ka, gd);
            }
    free(at);
}

/* The loops of quick.h for the processor: plain C with OpenMP. Every number has 32 bits here, for a processor gains nothing from shorter ones.
 * A thread takes a row of the batch and does with it in one go what block.c asks for in several. */
#include "quick.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

#define ROWS _Pragma("omp parallel for schedule(static)") for (long r = 0; r < rows; r++)
#define EACH _Pragma("omp simd")

int q_ready(int way, long d) { (void)d; return way != BRIEF; }
void q_halves(Some *hi, Some *lo, long ldt, const float *x, long ldx, long rows, long in, long more) { (void)hi, (void)lo, (void)ldt, (void)x, (void)ldx, (void)rows, (void)in, (void)more; abort(); }
void q_send(void *to, const void *from, size_t bytes) { memcpy(to, from, bytes); }

void q_product(int way, int ta, int tb, long m, long n, long k, float alpha, const Some *A, long lda, long sa, const Some *B, long ldb, long sb,
               float beta, Some *C, long ldc, long sc, int full, long many)
{
    (void)way, (void)full;
    if (many == 1) { gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc); return; }
#pragma omp parallel for schedule(dynamic)
    for (long i = 0; i < many; i++) gemm(ta, tb, m, n, k, alpha, (const float *)A + i * sa, lda, (const float *)B + i * sb, ldb, beta, (float *)C + i * sc, ldc);
}
static inline float expo(float x)       /* as in ops_cpu.c */
{
    x = x < -87 ? -87 : x > 88 ? 88 : x;
    const float n = floorf(x * 1.44269504f + 0.5f), r = x - n * 0.693359375f + n * 2.12194440e-4f;
    float y = 1.9875691500e-4f;
    y = y * r + 1.3981999507e-3f, y = y * r + 8.3334519073e-3f, y = y * r + 4.1665795894e-2f, y = y * r + 1.6666665459e-1f, y = y * r + 5.0000001201e-1f;
    y = y * r * r + r + 1;
    const union { int32_t i; float f; } two = {((int32_t)n + 127) << 23};
    return y * two.f;
}

/* ---------------------------------------------------------------- into the attention and out of it */
#define PLACE(s, h) ((((size_t)(s)->base * many + (h) * (s)->high) + (s)->place) * d)
void q_rows(Some *to, long ld, const float *x, long rows, long n, int brief)
{
    (void)brief;
    ROWS for (long j = 0; j < n; j++) ((float *)to)[r * ld + j] = x[j];
}
void q_enter(Some *to, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs, long many, long d, float eps, int brief)
{
    const long half = d / 2;
    (void)brief;
    ROWS for (long h = 0; h < many; h++) {
        const Seat *s = seat + r;
        const float *x = (const float *)s->known + skip + h * d, *y = (const float *)more + r * ldm + h * d;
        float *o = (float *)to + PLACE(s, h), q = 0;
        EACH for (long j = 0; j < d; j++) o[j] = x[j] + y[j];
        if (w) {
#pragma omp simd reduction(+ : q)
            for (long j = 0; j < d; j++) q += o[j] * o[j];
            q = 1 / sqrtf(q / d + eps);
            EACH for (long j = 0; j < d; j++) o[j] *= w[j] * q;
        }
        if (!cs) continue;
        const float *c = cs + s->place * d, *e = c + half;
        float *b = o + half;
        EACH for (long j = 0; j < half; j++) { const float p = o[j]; o[j] = p * c[j] - b[j] * e[j], b[j] = b[j] * c[j] + p * e[j]; }
    }
}
void q_enter_back(Some *dq, long ld, const Some *from, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs,
                  long many, long d, float eps, int brief)
{
    const long half = d / 2;
    (void)brief;
    ROWS for (long h = 0; h < many; h++) {
        const Seat *s = seat + r;
        const float *x = (const float *)s->known + skip + h * d, *y = (const float *)more + r * ldm + h * d, *f = (const float *)from + PLACE(s, h);
        float *o = (float *)dq + r * ld + h * d, q = 0, p = 0;
        if (cs) {
            const float *c = cs + s->place * d, *e = c + half;
            EACH for (long j = 0; j < half; j++) o[j] = f[j] * c[j] + f[j + half] * e[j], o[j + half] = f[j + half] * c[j] - f[j] * e[j];
        } else memcpy(o, f, d * sizeof *o);
        if (!w) continue;
#pragma omp simd reduction(+ : q, p)
        for (long j = 0; j < d; j++) { const float a = x[j] + y[j]; q += a * a, p += o[j] * w[j] * a; }
        q = 1 / sqrtf(q / d + eps), p *= q * q * q / d;
        EACH for (long j = 0; j < d; j++) o[j] = o[j] * w[j] * q - (x[j] + y[j]) * p;
    }
}
void q_gather(Some *a, long ld, const Seat *seat, long rows, long H, int brief) { (void)brief; ROWS memcpy((float *)a + r * ld, seat[r].known, H * sizeof(float)); }
void q_carry(Some *rows_, long ld, Some *cells, const Seat *seat, long rows, long many, long d, int back, int brief)
{
    (void)brief;
    ROWS for (long h = 0; h < many; h++) {
        float *a = (float *)rows_ + r * ld + h * d, *b = (float *)cells + PLACE(seat + r, h);
        memcpy(back ? b : a, back ? a : b, d * sizeof *a);
    }
}
/* Each text for itself, and as few rows of each at a time as fit well into the cache: a row looks only at its own past, so a strip of rows needs only the
 * columns up to its end. */
enum { STRIP = 28 };
int q_triangles(const Texts *a, long texts, long longest, long d, int back) { (void)a, (void)texts, (void)longest, (void)d, (void)back; return 0; }
double q_similar(void) { return 1; }
long q_even(long rows) { return rows; }
#define TEXTS _Pragma("omp parallel for collapse(2) schedule(dynamic)") for (long i = 0; i < texts; i++) for (long g = 0; g < groups; g++)
static long texts_of(const Pack *pack, long packs) { return packs ? pack[packs - 1].first + pack[packs - 1].texts : 0; }
static const Pack *pack_of(const Pack *k, long text) { while (text >= k->first + k->texts) k++; return k; }
void q_attend(int way, const Pack *pack, long packs, const unsigned *len, float *S, Some *p, const Some *Q, const Some *K, const Some *V, Some *Z, long heads, long groups,
              long d, float scale)
{
    const long texts = texts_of(pack, packs), share = heads / groups;
    (void)way, (void)S, (void)len;
    TEXTS {
        const Pack *k = pack_of(pack, i);
        const long T = k->high, t = i - k->first;
        const float *key = (const float *)K + ((k->base + t * T) * groups + g * T) * d, *v = (const float *)V + ((k->base + t * T) * groups + g * T) * d;
        for (long h = g * share; h < (g + 1) * share; h++) {
            const float *q = (const float *)Q + ((k->base + t * T) * heads + h * T) * d;
            float *w = (float *)p + k->offset + (t * heads + h) * T * T, *z = (float *)Z + ((k->base + t * T) * heads + h * T) * d;
            for (long r = 0; r < T; r += STRIP) {
                const long rows = T - r < STRIP ? T - r : STRIP, far = r + rows;
                gemm(0, 1, rows, far, d, scale, q + r * d, d, key, d, 0, w + r * T, T);
                for (long j = r; j < far; j++) {
                    float *o = w + j * T, top = -INFINITY, sum = 0;
#pragma omp simd reduction(max : top)
                    for (long c = 0; c <= j; c++) top = top > o[c] ? top : o[c];
#pragma omp simd reduction(+ : sum)
                    for (long c = 0; c <= j; c++) sum += o[c] = expo(o[c] - top);
                    sum = 1 / sum;
                    EACH for (long c = 0; c <= j; c++) o[c] *= sum;
                    memset(o + j + 1, 0, (T - j - 1) * sizeof *o);
                }
                gemm(0, 0, rows, d, far, 1, w + r * T, T, v, d, 0, z + r * d, d);
            }
        }
    }
}
void q_attend_back(int way, const Pack *pack, long packs, const unsigned *len, float *S, const Some *p, Some *dp, const Some *Q, Some *K, Some *V, Some *Z, long heads,
                   long groups, long d, float scale)
{
    const long texts = texts_of(pack, packs), share = heads / groups;
    (void)way, (void)S, (void)len;
#pragma omp parallel
    {
        long most = 0;
        for (long k = 0; k < packs; k++) if (pack[k].high > most) most = pack[k].high;
        float *dk = aligned_alloc(64, (2 * most * d * sizeof *dk + 63) / 64 * 64), *dv = dk + most * d;                 /* K and V are read until the end */
#pragma omp for collapse(2) schedule(dynamic)
        for (long i = 0; i < texts; i++) for (long g = 0; g < groups; g++) {
            const Pack *k = pack_of(pack, i);
            const long T = k->high, t = i - k->first;
            float *key = (float *)K + ((k->base + t * T) * groups + g * T) * d, *v = (float *)V + ((k->base + t * T) * groups + g * T) * d;
            memset(dk, 0, T * d * sizeof *dk), memset(dv, 0, T * d * sizeof *dv);
            for (long h = g * share; h < (g + 1) * share; h++) {
                const float *q = (const float *)Q + ((k->base + t * T) * heads + h * T) * d, *w = (const float *)p + k->offset + (t * heads + h) * T * T;
                float *dw = (float *)dp + k->offset + (t * heads + h) * T * T, *z = (float *)Z + ((k->base + t * T) * heads + h * T) * d;
                for (long r = 0; r < T; r += STRIP) {
                    const long rows = T - r < STRIP ? T - r : STRIP, far = r + rows;
                    gemm(0, 1, rows, far, d, 1, z + r * d, d, v, d, 0, dw + r * T, T);
                    gemm(1, 0, far, d, rows, 1, w + r * T, T, z + r * d, d, 1, dv, d);
                    for (long j = r; j < far; j++) {
                        const float *a = w + j * T;
                        float *o = dw + j * T, mean = 0;
#pragma omp simd reduction(+ : mean)
                        for (long c = 0; c <= j; c++) mean += a[c] * o[c];
                        EACH for (long c = 0; c <= j; c++) o[c] = a[c] * (o[c] - mean);
                        for (long c = j + 1; c < far; c++) o[c] = 0;
                    }
                    gemm(0, 0, rows, d, far, scale, dw + r * T, T, key, d, 0, z + r * d, d);
                    gemm(1, 0, far, d, rows, scale, dw + r * T, T, q + r * d, d, 1, dk, d);
                }
            }
            memcpy(key, dk, T * d * sizeof *dk), memcpy(v, dv, T * d * sizeof *dv);
        }
        free(dk);
    }
}

/* ---------------------------------------------------------------- between the large products */
void q_middle(float *mid, Some *b, long ldb, float *lack, float *s, const Some *o, long ldo, const Seat *seat, const float *w, long rows, long H, float branch, float eps, int brief)
{
    (void)brief;
    ROWS {
        const float *x = seat[r].x, *y = seat[r].y, *a = (const float *)o + r * ldo;
        float *m = mid + r * H, *l = lack + r * H, *n = (float *)b + r * ldb, q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < H; j++) m[j] = x[j] + branch * a[j], l[j] = m[j] - y[j], q += m[j] * m[j];
        s[r] = q = 1 / sqrtf(q / H + eps);
        EACH for (long j = 0; j < H; j++) n[j] = w[j] * m[j] * q;
    }
}
void q_middle_back(Some *dmid, long ld, const Some *db, long ldb, const float *mid, const float *lack, const float *s, const float *c, const float *w, long rows, long H,
                   float branch, int brief)
{
    (void)brief;
    ROWS {
        const float *g = (const float *)db + r * ldb, *m = mid + r * H, *l = lack + r * H, k = 2 * c[r] / H, e = s[r];
        float *o = (float *)dmid + r * ld, q = 0;
#pragma omp simd reduction(+ : q)
        for (long j = 0; j < H; j++) q += w[j] * g[j] * m[j];
        q *= e * e * e / H;
        EACH for (long j = 0; j < H; j++) o[j] = branch * (k * l[j] + w[j] * g[j] * e - m[j] * q);
    }
}
void q_silu(Some *m, long ldm, const Some *gu, long ld, long rows, long M, int brief)
{
    (void)brief;
    ROWS {
        const float *g = (const float *)gu + r * ld, *u = g + M;
        float *o = (float *)m + r * ldm;
        EACH for (long j = 0; j < M; j++) o[j] = g[j] / (1 + expo(-g[j])) * u[j];
    }
}
void q_silu_back(Some *gu, long ld, const Some *dm, long ldm, long rows, long M, int brief)
{
    (void)brief;
    ROWS {
        float *g = (float *)gu + r * ld, *u = g + M;
        const float *d = (const float *)dm + r * ldm;
        EACH for (long j = 0; j < M; j++) { const float x = g[j], s = 1 / (1 + expo(-x)); g[j] = d[j] * u[j] * s * (1 + x * (1 - s)), u[j] = d[j] * x * s; }
    }
}
void q_miss(Some *dy, long ld, const float *lack, const float *c, long rows, long H, float branch, int brief)
{
    (void)brief;
    ROWS { const float k = 2 * c[r] / H * branch, *l = lack + r * H; float *o = (float *)dy + r * ld; EACH for (long j = 0; j < H; j++) o[j] = k * l[j]; }
}

/* ---------------------------------------------------------------- the adapters */
void q_learn(float *par, float *m, float *v, float *grad, const Piece piece[2 * SEVEN], size_t n, float rate, int step, int brief)
{
    const float a = rate / (1 - pow(0.9, step)), s = 1 / sqrt(1 - pow(0.999, step));
    (void)brief, (void)n;
    for (int k = 0; k < 2 * SEVEN; k++) {
        const Piece *t = piece + k;
        const long rows = t->many / t->cols;
        ROWS {
            float *p = par + t->first + r * t->cols;
            const float *g = t->grad + r * t->gu;
            if (grad) { for (long j = 0; j < t->cols; j++) grad[t->first + r * t->cols + j] = g[j * t->gv]; continue; }
            if (m) {
                float *m1 = m + t->first + r * t->cols, *v1 = v + t->first + r * t->cols;
                EACH for (long j = 0; j < t->cols; j++) {
                    m1[j] = 0.9f * m1[j] + 0.1f * g[j], v1[j] = 0.999f * v1[j] + 0.001f * g[j] * g[j];       /* gv is 1 */
                    p[j] -= a * m1[j] / (sqrtf(v1[j]) * s + 1e-8f);
                }
            }
            for (long j = 0; j < t->cols; j++) ((float *)t->to)[r * t->tu + j * t->tv] = p[j];
            for (long j = 0; t->big && j < t->cols; j++) ((float *)t->big)[r + j * t->ld] = p[j];
        }
    }
}
void q_shorten(Some *to, long ldt, const float *from, long rows, long cols, int brief) { (void)brief; ROWS memcpy((float *)to + r * ldt, from + r * cols, cols * sizeof *from); }

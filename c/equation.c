/* A ridge equation with thousands of unknowns, solved with little more than
 * matrix products:
 *
 *   1. the normal equations (q'q + s) D = q'c;
 *   2. their Cholesky factor, block by block. In 32 bits it is only nearly right;
 *   3. conjugate gradients on the rows themselves, with that factor as a guide,
 *      take the solution to 32-bit accuracy in a few steps;
 *   4. if a smaller rank is wanted, the best map of that rank in the measure of
 *      the same equation (reduced-rank regression). */
#include "equation.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

enum { NB = 256, PIECE = 4096, STEPS = 40, EXTRA = 64, TURNS = 12 };
#define ACROSS _Pragma("omp parallel for schedule(static)")
#define WIDE _Pragma("omp parallel for schedule(static) if (n > 512)")      /* below that the threads would wait more than work */

/* ---------------------------------------------------------------- the rows, a piece at a time */
typedef struct { const float *q, *c; long rows, M, H; float *hq, *hc, *hy; } Rows;

/* out = keep * out + sum over rows of q' (c - q D); without c, of -q' (q D); without D, of q' c */
static void through(const Rows *w, int with_c, const float *D, float keep, float *out)
{
    for (long r = 0, n; r < w->rows; r += n) {
        n = w->rows - r < PIECE ? w->rows - r : PIECE;
        move(w->hq, w->q + r * w->M, n * w->M);
        if (with_c) move(w->hy, w->c + r * w->H, n * w->H);
        if (D) gemm(0, 0, n, w->H, w->M, -1, w->hq, w->M, D, w->H, with_c, w->hy, w->H);
        gemm(1, 0, w->M, w->H, n, 1, w->hq, w->M, w->hy, w->H, r ? 1 : keep, out, w->H);
    }
}

/* ---------------------------------------------------------------- Cholesky factor */
static int small_factor(double *a, double *inverse, long n)     /* a = L L'; gives L^-1 */
{
    for (long j = 0; j < n; j++) {
        for (long k = 0; k < j; k++)
            for (long i = j; i < n; i++) a[i * n + j] -= a[i * n + k] * a[j * n + k];
        if (!(a[j * n + j] > 0)) return 0;
        const double d = 1 / sqrt(a[j * n + j]);
        for (long i = j; i < n; i++) a[i * n + j] *= d;
    }
    memset(inverse, 0, n * n * sizeof *inverse);
    for (long i = 0; i < n; i++) {
        inverse[i * n + i] = 1;
        for (long k = 0; k < i; k++)
            for (long j = 0; j <= k; j++) inverse[i * n + j] -= a[i * n + k] * inverse[k * n + j];
        for (long j = 0; j <= i; j++) inverse[i * n + j] /= a[i * n + i];
    }
    return 1;
}
/* L gets the factor of G + ridge below its diagonal blocks; `inverse` gets those blocks' inverses, n x n at row j */
static int factor(const float *G, float *L, float *inverse, float *t, const float *eye, long M, double ridge)
{
    static double a[NB * NB], v[NB * NB];
    float *h = ram(NB * NB);
    int fine = 1;
    move(L, G, M * M);
    for (long j = 0, n; j < M && fine; j += n) {
        n = M - j < NB ? M - j : NB;
        float *column = L + j * M + j;
        if (j) gemm(0, 1, M - j, n, j, -1, L + j * M, M, L + j * M, M, 1, column, M);
        gemm(0, 0, n, n, n, 1, eye, NB, column, M, 0, t, n);
        move(h, t, n * n);
        for (long i = 0; i < n * n; i++) a[i] = h[i];
        for (long i = 0; i < n; i++) a[i * n + i] += ridge;
        fine = small_factor(a, v, n);
        for (long i = 0; i < n * n; i++) h[i] = v[i];
        move(inverse + j * NB, h, n * n);
        if (fine && M - j > n) {
            gemm(0, 1, M - j - n, n, n, 1, column + n * M, M, inverse + j * NB, n, 0, t, n);
            gemm(0, 0, M - j - n, n, n, 1, t, n, eye, NB, 0, column + n * M, M);
        }
    }
    finish();
    drop(h);
    return fine;
}
static void backsolve(const float *L, const float *inverse, float *Y, float *t, long M, long H)
{
    for (long j = 0, n; j < M; j += n) {
        n = M - j < NB ? M - j : NB;
        if (j) gemm(0, 0, n, H, j, -1, L + j * M, M, Y, H, 1, Y + j * H, H);
        gemm(0, 0, n, H, n, 1, inverse + j * NB, n, Y + j * H, H, 0, t, H);
        move(Y + j * H, t, n * H);
    }
    for (long j = (M - 1) / NB * NB; j >= 0; j -= NB) {
        const long n = M - j < NB ? M - j : NB, below = M - j - n;
        if (below) gemm(1, 0, n, H, below, -1, L + (j + n) * M + j, M, Y + (j + n) * H, H, 1, Y + j * H, H);
        gemm(1, 0, n, H, n, 1, inverse + j * NB, n, Y + j * H, H, 0, t, H);
        move(Y + j * H, t, n * H);
    }
}

/* ---------------------------------------------------------------- the leading directions of a symmetric matrix, in 64 bits */
static void times(double *C, const double *A, const double *B, long m, long k, long n)          /* m x k times k x n */
{
    ACROSS for (long i = 0; i < m; i++) {
        double *c = C + i * n;
        memset(c, 0, n * sizeof *c);
        for (long p = 0; p < k; p++) {
            const double a = A[i * k + p], *b = B + p * n;
#pragma omp simd
            for (long j = 0; j < n; j++) c[j] += a * b[j];
        }
    }
}
static void upright(double *Q, long n, long k)          /* the columns of Q become orthonormal; twice, because once is not exact */
{
    double *g = malloc(k * k * sizeof *g), *v = malloc(k * k * sizeof *v), *t = malloc(n * k * sizeof *t);
    for (int turn = 0; turn < 2; turn++) {
        memset(g, 0, k * k * sizeof *g);
#pragma omp parallel for schedule(static) reduction(+ : g[:k * k])
        for (long r = 0; r < n; r++)
            for (long i = 0; i < k; i++) {
                const double a = Q[r * k + i], *q = Q + r * k;
#pragma omp simd
                for (long j = 0; j <= i; j++) g[i * k + j] += a * q[j];
            }
        double mean = 0;
        for (long i = 0; i < k; i++) mean += g[i * k + i] / k;
        for (long i = 0; i < k; i++) g[i * k + i] += 1e-14 * mean;
        if (!small_factor(g, v, k)) { fprintf(stderr, "the equation has fewer directions than the rank\n"); exit(1); }
        ACROSS for (long r = 0; r < n; r++)
            for (long i = 0; i < k; i++) {
                double s = 0;
#pragma omp simd reduction(+ : s)
                for (long j = 0; j <= i; j++) s += v[i * k + j] * Q[r * k + j];
                t[r * k + i] = s;
            }
        memcpy(Q, t, n * k * sizeof *Q);
    }
    free(g), free(v), free(t);
}
/* all eigenvectors of a symmetric matrix by Jacobi's turns: rows of V, eigenvalues in d */
static void turns(double *A, double *V, double *d, long n)
{
    memset(V, 0, n * n * sizeof *V);
    for (long i = 0; i < n; i++) V[i * n + i] = 1;
    const long half = (n + 1) / 2, m = 2 * half;
    double *cs = malloc(2 * half * sizeof *cs);
    long *who = malloc(m * sizeof *who);
    for (long i = 0; i < m; i++) who[i] = i;
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0, all = 0;
        for (long i = 0; i < n; i++) for (long j = 0; j < n; j++) all += A[i * n + j] * A[i * n + j], off += i != j ? A[i * n + j] * A[i * n + j] : 0;
        if (off <= 1e-26 * all) break;
        for (long round = 0; round < m - 1; round++) {          /* a tournament: in each round every index has one partner */
            WIDE for (long p = 0; p < half; p++) {
                const long i = who[p], j = who[m - 1 - p];
                double c = 1, s = 0;
                if (i < n && j < n && fabs(A[i * n + j]) > 1e-300) {
                    const double x = (A[j * n + j] - A[i * n + i]) / (2 * A[i * n + j]), t = (x < 0 ? -1 : 1) / (fabs(x) + sqrt(x * x + 1));
                    c = 1 / sqrt(t * t + 1), s = t * c;
                }
                cs[2 * p] = c, cs[2 * p + 1] = s;
            }
            WIDE for (long p = 0; p < half; p++) {            /* rows */
                const long i = who[p], j = who[m - 1 - p];
                const double c = cs[2 * p], s = cs[2 * p + 1];
                if (s == 0) continue;
                double *a = A + i * n, *b = A + j * n, *v = V + i * n, *w = V + j * n;
#pragma omp simd
                for (long k = 0; k < n; k++) {
                    const double x = a[k], y = b[k], f = v[k], g = w[k];
                    a[k] = c * x - s * y, b[k] = s * x + c * y, v[k] = c * f - s * g, w[k] = s * f + c * g;
                }
            }
            WIDE for (long k = 0; k < n; k++) {               /* columns */
                double *a = A + k * n;
                for (long p = 0; p < half; p++) {
                    const long i = who[p], j = who[m - 1 - p];
                    const double c = cs[2 * p], s = cs[2 * p + 1];
                    if (s == 0) continue;
                    const double x = a[i], y = a[j];
                    a[i] = c * x - s * y, a[j] = s * x + c * y;
                }
            }
            const long last = who[m - 1];
            for (long i = m - 1; i > 1; i--) who[i] = who[i - 1];
            who[1] = last;
        }
    }
    for (long i = 0; i < n; i++) d[i] = A[i * n + i];
    free(cs), free(who);
}
static void leading(const double *S, long H, long r, double *V)         /* H x r */
{
    const long k = H < r + EXTRA ? H : r + EXTRA;
    double *Q = malloc(H * k * sizeof *Q), *T = malloc(H * k * sizeof *T), *g = malloc(k * k * sizeof *g), *u = malloc(k * k * sizeof *u), *d = malloc(k * sizeof *d);
    unsigned long x = 1;
    for (long i = 0; i < H * k; i++) x = x * 6364136223846793005u + 1442695040888963407u, T[i] = (double)(x >> 11) * 0x1p-53 - 0.5;
    for (int turn = 0; turn < (k == H ? 1 : TURNS); turn++) times(Q, S, T, H, H, k), upright(Q, H, k), memcpy(T, Q, H * k * sizeof *T);
    times(T, S, Q, H, H, k);
    memset(g, 0, k * k * sizeof *g);
    for (long i = 0; i < H; i++) for (long a = 0; a < k; a++) for (long b = 0; b < k; b++) g[a * k + b] += (Q[i * k + a] * T[i * k + b] + T[i * k + a] * Q[i * k + b]) / 2;
    turns(g, u, d, k);
    for (long n = 0; n < r; n++) {
        long best = 0;
        for (long i = 1; i < k; i++) if (d[i] > d[best]) best = i;
        d[best] = -INFINITY;
        ACROSS for (long i = 0; i < H; i++) {
            double s = 0;
            for (long a = 0; a < k; a++) s += Q[i * k + a] * u[best * k + a];
            V[i * r + n] = s;
        }
    }
    free(Q), free(T), free(g), free(u), free(d);
}

/* ---------------------------------------------------------------- */
static void columns(const float *a, const float *b, long M, long H, double *out)        /* a'b, column by column */
{
    memset(out, 0, H * sizeof *out);
#pragma omp parallel for schedule(static) reduction(+ : out[:H])
    for (long i = 0; i < M; i++)
#pragma omp simd
        for (long j = 0; j < H; j++) out[j] += (double)a[i * H + j] * b[i * H + j];
}

int equation(const float *q, const float *c, long rows, long M, long H, double strength, long rank, float *A, float *B,
             double *rest)
{
    Rows w = {q, c, rows, M, H, card(PIECE * M), NULL, card(PIECE * H)};
    float *G = card(M * M), *L = card(M * M), *inverse = card((M / NB + 1) * NB * NB), *t = card((M > H ? M : H) * NB), *eye = card(NB * NB), *Y = card(M * H), *Z = card(M * H);
    float *hG = ram(M * M), *hd = ram(M * H), *hr = ram(M * H), *hz = ram(M * H), *hp = ram(M * H), *hy = ram(M * H);

    for (long r = 0, n; r < rows; r += n) {             /* q'q */
        n = rows - r < PIECE ? rows - r : PIECE;
        move(w.hq, q + r * M, n * M);
        gemm(1, 0, M, M, n, 1, w.hq, M, w.hq, M, r > 0, G, M);
    }
    move(hG, G, M * M);
    double mean = 0;
    for (long i = 0; i < M; i++) mean += (double)hG[i * M + i] / M;
    drop(hG);
    const double ridge = strength * mean;
    float *he = ram(NB * NB);
    for (long i = 0; i < NB * NB; i++) he[i] = i % (NB + 1) == 0;
    move(eye, he, NB * NB), drop(he);
    double lift = ridge;
    while (!factor(G, L, inverse, t, eye, M, lift)) {   /* rounding can hide the smallest directions: then the guide gets a larger ridge */
        lift *= 4;
        if (lift > mean) { fprintf(stderr, "the equation cannot be factorized\n"); exit(1); }
    }

    double *size = malloc(H * sizeof *size), *rz = malloc(H * sizeof *rz), *a = malloc(H * sizeof *a), *s = malloc(H * sizeof *s);
    through(&w, 1, NULL, 0, Y);                         /* q'c */
    move(hr, Y, M * H);
    columns(hr, hr, M, H, size);
    memset(hd, 0, M * H * sizeof *hd);
    int steps = 0;
    for (;; steps++) {                                  /* conjugate gradients for all columns side by side */
        columns(hr, hr, M, H, s);
        *rest = 0;
        for (long j = 0; j < H; j++) if (size[j] > 0 && s[j] / size[j] > *rest * *rest) *rest = sqrt(s[j] / size[j]);
        if (*rest < 1e-7 || steps == STEPS) break;
        move(Z, hr, M * H);
        backsolve(L, inverse, Z, t, M, H);
        move(hz, Z, M * H);
        columns(hr, hz, M, H, s);
        ACROSS for (long i = 0; i < M; i++) for (long j = 0; j < H; j++) hp[i * H + j] = hz[i * H + j] + (steps && rz[j] > 0 ? (float)(s[j] / rz[j]) * hp[i * H + j] : 0);
        memcpy(rz, s, H * sizeof *rz);
        move(Z, hp, M * H);
        through(&w, 0, Z, 0, Y);                        /* -q'q p */
        move(hy, Y, M * H);
        ACROSS for (long i = 0; i < M * H; i++) hy[i] = ridge * hp[i] - hy[i];
        columns(hp, hy, M, H, s);
        for (long j = 0; j < H; j++) a[j] = s[j] > 0 ? rz[j] / s[j] : 0;
        ACROSS for (long i = 0; i < M; i++) for (long j = 0; j < H; j++) hd[i * H + j] += a[j] * hp[i * H + j], hr[i * H + j] -= a[j] * hy[i * H + j];
        if (steps % 8 == 7) {                           /* now and then the residual is computed afresh */
            move(Z, hd, M * H), through(&w, 1, Z, 0, Y), move(hr, Y, M * H);
            ACROSS for (long i = 0; i < M * H; i++) hr[i] -= ridge * hd[i];
        }
    }

    if (rank >= H) {
        memcpy(A, hd, M * H * sizeof *A);
        for (long i = 0; i < H * H; i++) B[i] = i % (H + 1) == 0;
    } else {
        float *S = card(H * H), *hs = ram(H * H);
        move(Z, hd, M * H);
        gemm(1, 0, H, H, M, ridge, Z, H, Z, H, 0, S, H);
        for (long r = 0, n; r < rows; r += n) {
            n = rows - r < PIECE ? rows - r : PIECE;
            move(w.hq, q + r * M, n * M);
            gemm(0, 0, n, H, M, 1, w.hq, M, Z, H, 0, w.hy, H);
            gemm(1, 0, H, H, n, 1, w.hy, H, w.hy, H, 1, S, H);
        }
        move(hs, S, H * H);
        double *wide = malloc(H * H * sizeof *wide), *V = malloc(H * rank * sizeof *V);
        for (long i = 0; i < H * H; i++) wide[i] = hs[i];
        leading(wide, H, rank, V);
        ACROSS for (long i = 0; i < M; i++)
            for (long n = 0; n < rank; n++) {
                double x = 0;
                for (long j = 0; j < H; j++) x += hd[i * H + j] * V[j * rank + n];
                A[i * rank + n] = x;
            }
        for (long n = 0; n < rank; n++) for (long j = 0; j < H; j++) B[n * H + j] = V[j * rank + n];
        free(wide), free(V), drop(S), drop(hs);
    }
    free(size), free(rz), free(a), free(s);
    float *all[] = {w.hq, w.hy, G, L, inverse, t, eye, Y, Z, hd, hr, hz, hp, hy};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) drop(all[i]);
    return steps;
}

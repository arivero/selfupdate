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

enum { NB = CHOLESKY_BLOCK, PIECE = 4096, STEPS = 40, EXTRA = 64, TURNS = 12 };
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
    for (long i = 0; i < n; i++)                        /* row by row: only inner products of neighbouring numbers */
        for (long j = 0; j <= i; j++) {
            double s = a[i * n + j];
            const double *x = a + i * n, *y = a + j * n;
#pragma omp simd reduction(- : s)
            for (long k = 0; k < j; k++) s -= x[k] * y[k];
            if (i > j) a[i * n + j] = s * a[j * n + j];         /* the diagonal holds 1 / L_jj meanwhile */
            else if (!(s > 0)) return 0;
            else a[i * n + i] = 1 / sqrt(s);
        }
    for (long i = 0; i < n; i++) a[i * n + i] = 1 / a[i * n + i];
    memset(inverse, 0, n * n * sizeof *inverse);
    for (long i = 0; i < n; i++) {
        inverse[i * n + i] = 1;
        for (long k = 0; k < i; k++)
            for (long j = 0; j <= k; j++) inverse[i * n + j] -= a[i * n + k] * inverse[k * n + j];
        for (long j = 0; j <= i; j++) inverse[i * n + j] /= a[i * n + i];
    }
    return 1;
}
/* L gets the factor of G + ridge below its diagonal blocks (without G, of what is in L); `inverse` gets those blocks'
 * inverses, n x n at row j */
static int factor(const float *G, float *L, float *inverse, float *near, float *t, const float *eye, long M, double ridge)
{
    static double a[NB * NB], v[NB * NB];
    static float h[NB * NB];
    int fine = 1;
    if (G) move(L, G, M * M);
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
        if (fine && near) {                             /* the diagonal block itself is wanted too */
            for (long i = 0; i < n; i++) for (long c = 0; c < n; c++) near[j * NB + i * n + c] = c <= i ? a[i * n + c] : 0;
            finish(), move(t, near + j * NB, n * n);
            gemm(0, 0, n, n, n, 1, t, n, eye, NB, 0, column, M);
        }
    }
    finish();
    return fine;
}
static void forward_half(const float *L, const float *inverse, float *Y, float *t, long M, long H)
{
    for (long j = 0, n; j < M; j += n) {
        n = M - j < NB ? M - j : NB;
        if (j) gemm(0, 0, n, H, j, -1, L + j * M, M, Y, H, 1, Y + j * H, H);
        gemm(0, 0, n, H, n, 1, inverse + j * NB, n, Y + j * H, H, 0, t, H);
        move(Y + j * H, t, n * H);
    }
}
static void back_half(const float *L, const float *inverse, float *Y, float *t, long M, long H)
{
    for (long j = (M - 1) / NB * NB; j >= 0; j -= NB) {
        const long n = M - j < NB ? M - j : NB, below = M - j - n;
        if (below) gemm(1, 0, n, H, below, -1, L + (j + n) * M + j, M, Y + (j + n) * H, H, 1, Y + j * H, H);
        gemm(1, 0, n, H, n, 1, inverse + j * NB, n, Y + j * H, H, 0, t, H);
        move(Y + j * H, t, n * H);
    }
}

static void backsolve(const float *L, const float *inverse, float *Y, float *t, long M, long H) { forward_half(L, inverse, Y, t, M, H), back_half(L, inverse, Y, t, M, H); }

static float *identity(void)           /* made once and kept */
{
    static float *eye;
    if (eye) return eye;
    float *h = ram(NB * NB);
    eye = card(NB * NB);
    for (long i = 0; i < NB * NB; i++) h[i] = i % (NB + 1) == 0;
    move(eye, h, NB * NB), finish(), drop(h);
    return eye;
}
int cholesky(float *L, float *inverse, float *near, long n, double ridge)
{
    float *t = card(NB * n), *eye = identity();
    const int fine = factor(NULL, L, inverse, near, t, eye, n, ridge);
    finish(), drop(t);
    return fine;
}
void cholesky_half(const float *L, const float *inverse, float *Y, long n, long columns)
{
    float *t = card(NB * columns);
    forward_half(L, inverse, Y, t, n, columns);
    finish(), drop(t);
}
void cholesky_back(const float *L, const float *inverse, float *Y, long n, long columns)
{
    float *t = card(NB * columns);
    back_half(L, inverse, Y, t, n, columns);
    finish(), drop(t);
}
void cholesky_solve(const float *L, const float *inverse, float *Y, long n, long columns)
{
    float *t = card(NB * columns);
    backsolve(L, inverse, Y, t, n, columns);
    finish(), drop(t);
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
#pragma omp parallel for schedule(dynamic)
        for (long i = 0; i < k; i++)
            for (long r = 0; r < n; r++) {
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
void leading(const double *S, long H, long r, double *V)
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
    enum { SHARE = 64 };                /* every thread takes whole columns, so the sums do not depend on their number */
    memset(out, 0, H * sizeof *out);
    ACROSS for (long c = 0; c < H; c += SHARE) {
        const long end = c + SHARE < H ? c + SHARE : H;
        for (long i = 0; i < M; i++)
#pragma omp simd
            for (long j = c; j < end; j++) out[j] += (double)a[i * H + j] * b[i * H + j];
    }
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
    while (!factor(G, L, inverse, NULL, t, eye, M, lift)) {   /* rounding can hide the smallest directions: then the guide gets a larger ridge */
        lift = lift > 0 ? 4 * lift : 1e-7 * mean;
        if (!(lift > 0 && lift <= mean)) { fprintf(stderr, "the equation cannot be factorized\n"); exit(1); }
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

    int nothing = 1;                                    /* the block may lack nothing at all */
    for (long i = 0; i < M * H && nothing; i++) nothing = hd[i] == 0;
    if (rank >= H) {
        memcpy(A, hd, M * H * sizeof *A);
        for (long i = 0; i < H * H; i++) B[i] = i % (H + 1) == 0;
    } else if (nothing) memset(A, 0, M * rank * sizeof *A), memset(B, 0, rank * H * sizeof *B);
    else {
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

/* ---------------------------------------------------------------- experts
 * Written out, every row has E U numbers, most of them zero. For small models that is an ordinary equation, and it is
 * solved as such. For large ones the normal equations would not fit anywhere, and there are two ways around them:
 *
 * few rows     D = q' X, and (q q' + ridge) X = c has only as many unknowns as there are rows. Its factor in 32 bits
 *              guides conjugate gradients, which need q itself only.
 * many rows    conjugate gradients on (q'q + ridge) D = q' c. Each expert's own U x U part, inverted, is the guide. */
typedef struct { const Visits *v; long batches, E, k, U, H; float *hq, *hy, *yx; } Mixture;       /* room for a batch: its q, a short array, a row per visit */

static void fetch(float *to, const float *from, float scale, float *room, size_t n)     /* an array of a batch, in 32 bits on the card */
{
    if (scale) move(room, from, (n + 1) / 2), lengthen(to, room, scale, n);
    else move(to, from, n);
}
#define Q_OF(w, v, to) fetch(to, (v)->q, (v)->qs, (w)->hy, (size_t)(v)->rows * (w)->k * (w)->U)
#define C_OF(w, v, to) fetch(to, (v)->c, (v)->cs, (w)->hy, (size_t)(v)->rows * (w)->H)

/* D = sum over all visits of q' X, where X has a row for every row of every batch (on the card) */
static void collect(const Mixture *w, const float *X, float *D)
{
    zero(D, (size_t)w->E * w->U * w->H);
    long row = 0;
    for (const Visits *v = w->v; v < w->v + w->batches; row += v->rows, v++) {
        Q_OF(w, v, w->hq);
        pick(w->yx, X + row * w->H, v->from, NULL, v->rows * w->k, w->H);
        for (long e = 0; e < w->E; e++) {
            const long at = v->first[e], n = v->first[e + 1] - at;
            if (n) gemm(1, 0, w->U, w->H, n, 1, w->hq + at * w->U, w->U, w->yx + at * w->H, w->H, 1, D + e * w->U * w->H, w->H);
        }
    }
}
/* Y = q D, a row for every row of every batch */
static void apply(const Mixture *w, const float *D, float *Y)
{
    long row = 0;
    for (const Visits *v = w->v; v < w->v + w->batches; row += v->rows, v++) {
        Q_OF(w, v, w->hq);
        for (long e = 0; e < w->E; e++) {
            const long at = v->first[e], n = v->first[e + 1] - at;
            if (n) gemm(0, 0, n, w->H, w->U, 1, w->hq + at * w->U, w->U, D + e * w->U * w->H, w->H, 0, w->yx + at * w->H, w->H);
        }
        gather(Y + row * w->H, w->yx, v->where, NULL, v->rows, w->k, w->H, 0);
    }
}
/* K = q q', below the diagonal: rows that visit the same expert have something in common */
static void overlaps(const Mixture *w, float *K, long N, float *S, float *hq2)
{
    zero(K, (size_t)N * N);
    long r = 0;
    for (const Visits *a = w->v; a < w->v + w->batches; r += a->rows, a++) {
        long s = 0;
        Q_OF(w, a, w->hq);
        for (const Visits *b = w->v; b <= a; s += b->rows, b++) {
            const float *q = w->hq;
            if (b < a) Q_OF(w, b, hq2), q = hq2;
            for (long e = 0; e < w->E; e++) {
                const long i = a->first[e], m = a->first[e + 1] - i, j = b->first[e], n = b->first[e + 1] - j;
                if (!m || !n) continue;
                gemm(0, 1, m, n, w->U, 1, w->hq + i * w->U, w->U, q + j * w->U, w->U, 0, S, n);
                deposit(K + r * N + s, N, S, a->from + i, b->from + j, m, n);
            }
        }
    }
}

static int few_rows(const Mixture *w, long N, double ridge, double limit, int most, float *D, double *rest)
{
    const size_t all = (size_t)N * w->H;
    long rows = 0, crowd = 0;
    for (long b = 0; b < w->batches; b++) {
        if (w->v[b].rows > rows) rows = w->v[b].rows;
        for (long e = 0; e < w->E; e++) if (w->v[b].first[e + 1] - w->v[b].first[e] > crowd) crowd = w->v[b].first[e + 1] - w->v[b].first[e];
    }
    float *K = card((size_t)N * N), *S = card(crowd * crowd), *hq2 = card(rows * w->k * w->U), *inverse = card((N / NB + 1) * NB * NB), *t = card((N > w->H ? N : w->H) * NB), *eye = card(NB * NB), *he = ram(NB * NB);
    for (long i = 0; i < NB * NB; i++) he[i] = i % (NB + 1) == 0;
    move(eye, he, NB * NB), drop(he);
    double lift = ridge;
    for (;;) {
        overlaps(w, K, N, S, hq2);
        if (factor(NULL, K, inverse, NULL, t, eye, N, lift)) break;
        lift = fmax(4 * lift, limit * 1e-7);            /* 32 bits cannot tell the smallest directions from none */
        if (lift > limit) { fprintf(stderr, "the equation of the experts cannot be factorized\n"); exit(1); }
    }
    drop(S), drop(hq2);
    /* X is large where the equation is nearly blind, and D = q' X then loses digits. So D is kept itself, and each round
     * solves for the correction that its true error asks for. */
    const size_t whole = (size_t)w->E * w->U * w->H;
    float *X = card(all), *x = card(all), *R = card(all), *Z = card(all), *P = card(all), *Q = card(all), *T = card(whole);
    zero(X, all), zero(D, whole);
    double size = 0, before = INFINITY;
    int steps = 0;
    for (int round = 0; round < 6; round++) {
        long row = 0;
        apply(w, D, R);
        for (const Visits *v = w->v; v < w->v + w->batches; row += v->rows, v++) {      /* R = c - q D - ridge X */
            C_OF(w, v, Z);
            blend(R + row * w->H, 1, Z, -1, v->rows * w->H);
        }
        blend(R, -ridge, X, 1, all);
        const double start = inner(R, R, all);
        if (!round) size = start;
        *rest = size > 0 ? sqrt(start / size) : 0;
        if (*rest > before) {                           /* the last correction did harm: digits were lost. Take it back */
            blend(D, -1, T, 1, whole), blend(X, -1, x, 1, all);
            *rest = before;
            break;
        }
        if (*rest < 1e-6 || *rest > 0.5 * before || steps >= most) break;
        before = *rest;
        double rz = 0;
        zero(x, all);
        for (int inside = 0; inside < 40 && steps < most; inside++, steps++) {
            if (inner(R, R, all) < 1e-8 * start) break;
            move(Z, R, all);
            backsolve(K, inverse, Z, t, N, w->H);
            const double now = inner(R, Z, all);
            blend(P, 1, Z, inside ? now / rz : 0, all);
            rz = now;
            collect(w, P, T), apply(w, T, Q);
            blend(Q, ridge, P, 1, all);
            const double a = rz / inner(P, Q, all);
            blend(x, a, P, 1, all), blend(R, -a, Q, 1, all);
        }
        collect(w, x, T);
        blend(D, 1, T, 1, whole), blend(X, 1, x, 1, all);
    }
    float *gone[] = {K, inverse, t, eye, X, x, R, Z, P, Q, T};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    return steps;
}

/* One batch after the other, so that nothing as long as all rows is on the card:
 * out += q' (with_c c - q D); returns the sum of the squares in the brackets */
static double residual(const Mixture *w, int with_c, const float *D, float *y, float *c, float *out)
{
    const long E = w->E, U = w->U, H = w->H;
    double sum = 0;
    for (const Visits *v = w->v; v < w->v + w->batches; v++) {
        Q_OF(w, v, w->hq);
        for (long e = 0; e < E; e++) {
            const long at = v->first[e], n = v->first[e + 1] - at;
            if (n) gemm(0, 0, n, H, U, -1, w->hq + at * U, U, D + e * U * H, H, 0, w->yx + at * H, H);
        }
        gather(y, w->yx, v->where, NULL, v->rows, w->k, H, 0);
        if (with_c) C_OF(w, v, c), blend(y, 1, c, 1, v->rows * H), sum += inner(y, y, v->rows * H);
        pick(w->yx, y, v->from, NULL, v->rows * w->k, H);
        for (long e = 0; e < E; e++) {
            const long at = v->first[e], n = v->first[e + 1] - at;
            if (n) gemm(1, 0, U, H, n, 1, w->hq + at * U, U, w->yx + at * H, H, 1, out + e * U * H, H);
        }
    }
    return sum;
}

/* D is where it starts */
static int many_rows(const Mixture *w, long rows, double ridge, double mean, float *G, float *hG, int most, double enough, float *D, double *rest)
{
    const long E = w->E, U = w->U, H = w->H;
    const size_t all = (size_t)E * U * H;
    int bad = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : bad)
    for (long e = 0; e < E; e++) {                      /* (G + ridge)^-1 of each expert */
        float *g = hG + e * U * U;
        double *a = malloc(U * U * sizeof *a), *l = malloc(U * U * sizeof *l), lift = ridge;
        int good;
        do {
            for (long i = 0; i < U * U; i++) a[i] = g[i];
            for (long i = 0; i < U; i++) a[i * U + i] += lift;
            lift = lift > 0 ? 4 * lift : 1e-7 * mean;
        } while (!(good = small_factor(a, l, U)) && lift > 0 && lift < 4 * mean);
        bad += !good;
        for (long i = 0; i < U * U; i++) a[i] = 0;
        for (long r = 0; r < U; r++)
            for (long i = 0; i <= r; i++) {
                const double x = l[r * U + i];
                for (long j = 0; j <= i; j++) a[i * U + j] += x * l[r * U + j];
            }
        for (long i = 0; i < U; i++) for (long j = 0; j <= i; j++) g[i * U + j] = g[j * U + i] = a[i * U + j];
        free(a), free(l);
    }
    if (bad) { fprintf(stderr, "the equation of an expert cannot be factorized\n"); exit(1); }
    move(G, hG, E * U * U);
    float *R = card(all), *Z = card(all), *P = card(all), *Q = card(all), *y = card(rows * H), *c = card(rows * H);
    /* `left` is |c - q D|^2 + ridge |D|^2: every step tells by how much it goes down */
    double ago[10] = {0}, left = ridge * inner(D, D, all), rz = 0;
    zero(R, all);
    left += residual(w, 1, D, y, c, R);
    blend(R, -ridge, D, 1, all);
    const double size = inner(R, R, all);
    int steps = 0;
    for (;; steps++) {                                  /* one step length for all columns: they are one large system */
        *rest = size > 0 ? sqrt(inner(R, R, all) / size) : 0;
        if (*rest < 1e-6 || steps == most) break;
        for (long e = 0; e < E; e++) gemm(0, 0, U, H, U, 1, G + e * U * U, U, R + e * U * H, H, 0, Z + e * U * H, H);
        const double now = inner(R, Z, all);
        blend(P, 1, Z, steps ? now / rz : 0, all);
        rz = now;
        zero(Q, all);
        residual(w, 0, P, y, c, Q);                     /* -q'q P */
        blend(Q, ridge, P, -1, all);
        const double a = rz / inner(P, Q, all);
        blend(D, a, P, 1, all), blend(R, -a, Q, 1, all);
        left -= a * rz;
        if (steps >= 10 && ago[steps % 10] - left < enough * left) { steps++; *rest = sqrt(inner(R, R, all) / size); break; }
        ago[steps % 10] = left;
    }
    float *gone[] = {R, Z, P, Q, y, c};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    return steps;
}

static int written_out(const Visits *v, long batches, long N, long E, long k, long U, long H, double strength, float *D, double *rest)
{
    const long M = E * U;
    long rows = 0, row = 0;
    for (long b = 0; b < batches; b++) if (v[b].rows > rows) rows = v[b].rows;
    float *q = ram(N * M), *c = ram(N * H), *part = ram(rows * k * U), *whole = card(rows * (k * U > H ? k * U : H)), *room = card(rows * k * U / 2 + rows * H + 1), *from = ram(rows * k), *A = ram(M * H), *one = ram(H * H);
    ACROSS for (long r = 0; r < N; r++) memset(q + r * M, 0, M * sizeof *q);
    for (const Visits *b = v; b < v + batches; row += b->rows, b++) {
        fetch(whole, b->q, b->qs, room, b->rows * k * U), move(part, whole, b->rows * k * U), move(from, b->from, b->rows * k);
        fetch(whole, b->c, b->cs, room, b->rows * H), move(c + row * H, whole, b->rows * H);
        finish();
        ACROSS for (long e = 0; e < E; e++)
            for (long i = b->first[e]; i < b->first[e + 1]; i++) memcpy(q + (row + (long)from[i]) * M + e * U, part + i * U, U * sizeof *q);
    }
    const int steps = equation(q, c, N, M, H, strength, H, A, one, rest);
    move(D, A, M * H), finish();
    drop(q), drop(c), drop(part), drop(whole), drop(room), drop(from), drop(A), drop(one);
    return steps;
}

int equation_experts(const Visits *v, long batches, long E, long k, long U, long H, double strength, int most, double enough,
                     float *D, double *rest)
{
    long rows = 0, N = 0;
    for (long b = 0; b < batches; b++) { if (v[b].rows > rows) rows = v[b].rows; N += v[b].rows; }
    const double M = E * U, small = (2 * M * M + 3 * M * H + (double)PIECE * (M + H)) * 4e-9;
    const double few = ((double)N * N + 6.0 * N * H + M * H + rows * k * (U + H)) * 4e-9;
    const int iterate = getenv("EQUATION_ITERATE") != NULL;             /* for the tests: as if the model were large */
    Mixture w = {v, batches, E, k, U, H, card(rows * k * U), card((rows * k * U > rows * H ? rows * k * U : rows * H) / 2 + 1), card(rows * k * H)};
    float *G = card(E * U * U), *hG = ram(E * U * U);
    zero(G, E * U * U);
    for (long b = 0; b < batches; b++) {
        Q_OF(&w, &v[b], w.hq);
        for (long e = 0; e < E; e++) {
            const long at = v[b].first[e], n = v[b].first[e + 1] - at;
            if (n) gemm(1, 0, U, U, n, 1, w.hq + at * U, U, w.hq + at * U, U, 1, G + e * U * U, U);
        }
    }
    move(hG, G, E * U * U);
    double total = 0;                                   /* the diagonal of q'q; that of q q' has the same sum */
    for (long e = 0; e < E; e++) for (long i = 0; i < U; i++) total += (double)hG[(e * U + i) * U + i];
    const double ridge = strength * total / M;
    drop(G), G = NULL;
    int steps = 0;
    *rest = 1;
    zero(D, (size_t)E * U * H);
    if (N < M && few < 0.8 * card_free()) steps = few_rows(&w, N, ridge, total / N, most, D, rest);
    if (*rest > 1e-3) {                                 /* many rows, or the first way got stuck */
        drop(w.hq), drop(w.yx), drop(w.hy), w.hq = w.yx = w.hy = NULL;
        if (M <= 32768 && small < 0.8 * card_free() && !iterate) steps += written_out(v, batches, N, E, k, U, H, strength, D, rest);
        else {
            w.hq = card(rows * k * U), w.yx = card(rows * k * H), w.hy = card((rows * k * U > rows * H ? rows * k * U : rows * H) / 2 + 1), G = card(E * U * U);
            steps += many_rows(&w, rows, ridge, total / M, G, hG, most > steps ? most - steps : 1, enough, D, rest);
        }
    }
    drop(w.hq), drop(w.yx), drop(w.hy), drop(G), drop(hG);
    return steps;
}

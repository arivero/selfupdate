#include "polar.h"
#include "ops.h"

#include <math.h>
#include <stdlib.h>

enum { ROWS = 256 };                    /* so many rows of every input are kept */
struct Polar {
    Block *b;
    long rows;
    float *x[SEVEN], *z, *y, *gram, *square;    /* the inputs; room for x A, for an output, for r x r numbers, and for three sums of squares */
    double frozen[SEVEN], first[SEVEN]; /* the size of W' x / scale, and that of A' x at the start */
};
static double size_of(const float *x, size_t n) { return sqrt(inner(x, x, n)); }

Polar *polar_new(Block *b, Tape *t, const Batch *n, const float *const *x, const float *c)
{
    Polar *p = calloc(1, sizeof *p);
    const float *input[SEVEN] = {t->a, t->a, t->a, t->z, t->b, t->b, t->m};             /* Q K V, O, GATE UP, DOWN */
    const long r = b->rank;
    Batch some = {0, 0, n->start, n->len};
    long wide = 0;
    while (some.texts < n->texts && some.rows + n->len[some.texts] <= t->rows) some.rows += n->len[some.texts++];
    for (long j = 0; x && j < some.texts; j++) move(t->x + n->start[j] * b->width, x[j], n->len[j] * b->width);
    forward(b, t, &some);
    p->b = b, p->rows = some.rows < ROWS ? some.rows : ROWS;
    float *from = card(2 * p->rows), h[2 * ROWS];
    for (long j = 0; j < p->rows; j++) { const long k = (2 * j + 1) * some.rows / (2 * p->rows); h[j] = k, h[p->rows + j] = sqrtf(c[k]); }
    move(from, h, 2 * p->rows), finish();
    for (int i = 0; i < SEVEN; i++) if (b->m[i].out > wide) wide = b->m[i].out;
    p->z = card(p->rows * r), p->y = card(p->rows * wide), p->gram = card(r * r), p->square = card(3);
    for (int i = 0; i < SEVEN; i++) {
        const Matrix *m = &b->m[i];
        if (!m->A) continue;
        p->x[i] = card(p->rows * m->in), pick(p->x[i], input[i], from, from + p->rows, p->rows, m->in);
        gemm(0, 1, p->rows, m->out, m->in, 1, p->x[i], m->in, m->W, m->in, 0, p->y, m->out), p->frozen[i] = size_of(p->y, p->rows * m->out) / b->scale;
        gemm(0, 0, p->rows, r, m->in, 1, p->x[i], m->in, m->A, r, 0, p->z, r), p->first[i] = size_of(p->z, p->rows * r);
    }
    if (p->x[GATE]) {                   /* how far a change of the gate moves what comes out of it, m = silu(g) u, is another matter than the size of g: most of g lies far on the side where silu is flat */
        const long M = b->units, N = p->rows;
        float *g = ram(N * M), *u = ram(N * M), *one = card(N);
        double mm = 0, gg = 0, dd = 0, all = 0;
        for (long j = 0; j < N; j++) g[j] = 1;
        move(one, g, N), finish();
        pick(p->y, t->g, from, one, N, M), move(g, p->y, N * M), finish(), pick(p->y, t->u, from, one, N, M), move(u, p->y, N * M), finish();
        for (long j = 0; j < N; j++) {
            const double w = h[N + j] * h[N + j];
            all += w * M;
            for (long k = j * M; k < (j + 1) * M; k++) {
                const double s = 1 / (1 + exp(-g[k])), m = g[k] * s * u[k], d = (s + g[k] * s * (1 - s)) * u[k];
                mm += w * m * m, gg += w * g[k] * g[k], dd += w * d * d;
            }
        }
        if (gg > 0 && dd > 0) p->frozen[GATE] *= fmin(1, sqrt(mm * all / (gg * dd)));
        drop(one), drop(g), drop(u);
    }
    drop(from);
    return p;
}
void polar_drop(Polar *p)
{
    if (!p) return;
    for (int i = 0; i < SEVEN; i++) if (p->x[i]) drop(p->x[i]);
    drop(p->z), drop(p->y), drop(p->gram), drop(p->square), free(p);
}

/* D becomes its polar factor: the same directions, but all singular values are 1. Each round of Newton and Schulz takes a singular value s to s (3 - s s) / 2, and
 * eight of them bring 1/8, the mean if 64 directions are equally strong, to 0.9999. Very weak directions stay weak. D is long x r, or r x long if it lies. */
static void polar(float *D, float *room, float *G, float *square, long length, long r, int lies)
{
    inner_later(D, D, length * r, square), to_unit(D, square, length * r);
    for (int round = 0; round < 8; round++) {
        if (lies) gemm(0, 1, r, r, length, 1, D, length, D, length, 0, G, r), gemm(0, 0, r, length, r, 1, G, r, D, length, 0, room, length);
        else gemm(1, 0, r, r, length, 1, D, r, D, r, 0, G, r), gemm(0, 0, length, r, r, 1, D, r, G, r, 0, room, r);
        blend(D, -0.5f, room, 1.5f, length * r);
    }
}
void polar_step(Polar *p, double h, double decay)
{
    Block *b = p->b;
    const long r = b->rank, n = p->rows;
    blend(b->mean, 0.1f, b->grad, 0.9f, b->pars), blend(b->grad, 0.9f, b->mean, 0.1f, b->pars);        /* momentum, one step ahead (Nesterov) */
    for (int i = 0; i < SEVEN; i++) {
        const Matrix *m = &b->m[i];
        if (!m->A || p->first[i] < 1e-20 || p->frozen[i] < 1e-20) continue;
        polar(m->dA, b->square, p->gram, p->square, m->in, r, 0), polar(m->dB, b->square, p->gram, p->square, m->out, r, 1);  /* b->square, Adam's second average, is only room here */
        if (decay) stretch(m->A, m->A, 1 - decay * h, m->in * r), stretch(m->B, m->B, 1 - decay * h, m->out * r);
        /* B first: |x A dB| <= |x A| */
        gemm(0, 0, n, r, m->in, 1, p->x[i], m->in, m->A, r, 0, p->z, r);
        inner_later(p->z, p->z, n * r, p->square), step_along(m->B, m->dB, h, p->frozen[i] / p->first[i], p->frozen[i], p->square, 0, NULL, m->out * r);
        /* and A: not more than its own size at the start, not more than four times the first x A, and not more change of the output than h allows */
        gemm(0, 0, n, r, m->in, 1, p->x[i], m->in, m->dA, r, 0, p->z, r), gemm(0, 0, n, m->out, r, 1, p->z, r, m->B, m->out, 0, p->y, m->out);
        inner_later(p->z, p->z, n * r, p->square + 1), inner_later(p->y, p->y, n * m->out, p->square + 2);
        step_along(m->A, m->dA, h, sqrt(m->in / (3.0 * r)), 4 * p->first[i], p->square + 1, p->frozen[i], p->square + 2, m->in * r);
    }
}

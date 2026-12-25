/* One transformer block and the way back through it.
 *
 *     a = norm(x)
 *     q, k, v = a Wq', a Wk', a Wv'        (Qwen3 norms q and k once more)
 *     mid = x + attention(q, k, v) Wo'
 *     b = norm(mid)
 *     y = mid + (silu(b Wgate') * b Wup') Wdown'
 *
 * Every matrix W may have an adapter: x W' + scale (x A) B. Only adapters
 * learn, and only inside this block: x is a constant, so the way back ends at
 * the adapters of q, k and v. That is all the calculus the method needs. */
#include "block.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "ops.h"

/* ---------------------------------------------------------------- room */
size_t attention_size(const Block *b, const Batch *n)
{
    double squares = 0;
    for (long i = 0; i < n->texts; i++) squares += (double)n->len[i] * n->len[i];
    return attention_room(b->heads, squares);
}

Tape *tape_new(const Block *b, long rows, size_t weights, long longest, double theta, int learns)
{
    Tape *t = calloc(1, sizeof *t);
    const long H = b->width, M = b->units, hd = b->heads * b->d, gd = b->groups * b->d;
    t->rows = rows, t->weights = weights, t->longest = longest, t->learns = learns;
    t->x = card(rows * H), t->y = card(rows * H), t->a = card(rows * H), t->mid = card(rows * H), t->b = card(rows * H);
    t->q = card(rows * hd), t->k = card(rows * gd), t->v = card(rows * gd), t->z = card(rows * hd);
    t->Qn = b->normq ? card(rows * hd) : t->q, t->Kn = b->normk ? card(rows * gd) : t->k;
    t->sq = card(rows * b->heads), t->sk = card(rows * b->groups), t->sb = card(rows);
    t->g = card(rows * M), t->u = card(rows * M), t->m = card(rows * M);
    t->p = card(weights), t->pos = card(rows), t->cs = card(longest * b->d);
    if (b->rank)
        for (int i = 0; i < SEVEN; i++) t->low[i] = b->m[i].A ? card(rows * b->rank) : NULL;
    if (learns) {
        t->t = card(rows * b->rank), t->dy = card(rows * H), t->db = card(rows * H), t->dm = card(rows * M);
        t->dz = card(rows * hd), t->dQ = card(rows * hd), t->dK = card(rows * gd), t->dV = card(rows * gd);
        t->dq = b->normq ? card(rows * hd) : t->dQ, t->dk = b->normk ? card(rows * gd) : t->dK;
        t->dp = card(weights), t->target = card(rows * H), t->c = card(rows), t->err = card(rows);
    }
    const long h = b->d / 2;
    float *cs = ram(longest * b->d);
    for (long r = 0; r < longest; r++)
        for (long j = 0; j < h; j++) {
            const double angle = r / pow(theta, (double)j / h);
            cs[r * b->d + j] = cos(angle), cs[r * b->d + h + j] = sin(angle);
        }
    move(t->cs, cs, longest * b->d);
    drop(cs);
    return t;
}
void tape_drop(Tape *t)
{
    if (!t) return;
    if (t->Qn != t->q) drop(t->Qn), drop(t->Kn);
    if (t->dq != t->dQ) drop(t->dq), drop(t->dk);
    float *all[] = {t->x, t->y, t->a, t->q, t->k, t->sq, t->sk, t->v, t->z, t->p, t->mid, t->b, t->sb, t->g, t->u, t->m,
                    t->t, t->dy, t->db, t->dm, t->dz, t->dQ, t->dK, t->dV, t->dp, t->target, t->c, t->err, t->pos, t->cs};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) drop(all[i]);
    for (int i = 0; i < SEVEN; i++) drop(t->low[i]);
    free(t);
}

void adapters_new(Block *b, long rank, float scale, unsigned which)
{
    b->rank = rank, b->scale = scale, b->pars = 0;
    for (int i = 0; i < SEVEN; i++)
        if (which >> i & 1) b->pars += rank * (b->m[i].in + b->m[i].out);
    b->par = card(b->pars), b->grad = card(b->pars), b->mean = card(b->pars), b->square = card(b->pars);
    zero(b->mean, b->pars), zero(b->square, b->pars);
    float *p = b->par, *g = b->grad;
    for (int i = 0; i < SEVEN; i++) {
        Matrix *m = &b->m[i];
        if (!(which >> i & 1)) continue;
        m->A = p, m->dA = g, p += rank * m->in, g += rank * m->in;
        m->B = p, m->dB = g, p += rank * m->out, g += rank * m->out;
    }
}
void adapters_drop(Block *b)
{
    drop(b->par), drop(b->grad), drop(b->mean), drop(b->square);
    b->par = b->grad = b->mean = b->square = NULL, b->pars = 0, b->rank = 0;
    for (int i = 0; i < SEVEN; i++) b->m[i].A = b->m[i].B = b->m[i].dA = b->m[i].dB = NULL;
}

/* ---------------------------------------------------------------- one matrix, there and back */
static void linear(const Block *b, int i, const float *x, long n, float *low, float *y)
{
    const Matrix *m = &b->m[i];
    gemm(0, 1, n, m->out, m->in, 1, x, m->in, m->W, m->in, 0, y, m->out);
    if (m->A) {
        gemm(0, 0, n, b->rank, m->in, 1, x, m->in, m->A, b->rank, 0, low, b->rank);
        gemm(0, 0, n, m->out, b->rank, b->scale, low, b->rank, m->B, m->out, 1, y, m->out);
    }
}
/* dy is the gradient at the output. If dx is given it gets the gradient at the input, added if `more`. */
static void linear_back(const Block *b, int i, const float *x, const float *low, const float *dy, long n, float *t,
                        float *dx, int more)
{
    const Matrix *m = &b->m[i];
    const long r = b->rank;
    if (dx) gemm(0, 0, n, m->in, m->out, 1, dy, m->out, m->W, m->in, more, dx, m->in);
    if (!m->A) return;
    gemm(1, 0, r, m->out, n, b->scale, low, r, dy, m->out, 0, m->dB, m->out);
    gemm(0, 1, n, r, m->out, b->scale, dy, m->out, m->B, m->out, 0, t, r);
    gemm(1, 0, m->in, r, n, 1, x, m->in, t, r, 0, m->dA, r);
    if (dx) gemm(0, 1, n, m->in, r, 1, t, r, m->A, r, 1, dx, m->in);
}

/* ---------------------------------------------------------------- the block */
static void until_attention(const Block *b, Tape *t, const float *pos, long rows)
{
    move(t->pos, pos, rows);
    rms_norm(t->a, NULL, t->x, b->norm1, rows, b->width, b->eps);
    linear(b, Q, t->a, rows, t->low[Q], t->q);
    linear(b, K, t->a, rows, t->low[K], t->k);
    linear(b, V, t->a, rows, t->low[V], t->v);
    if (b->normq) {
        rms_norm(t->Qn, t->sq, t->q, b->normq, rows * b->heads, b->d, b->eps);
        rms_norm(t->Kn, t->sk, t->k, b->normk, rows * b->groups, b->d, b->eps);
    }
    turn(t->Qn, rows, b->heads, b->d, t->pos, t->cs, 0);
    turn(t->Kn, rows, b->groups, b->d, t->pos, t->cs, 0);
}
static void after_attention(const Block *b, Tape *t, long rows)
{
    const long H = b->width;
    linear(b, O, t->z, rows, t->low[O], t->mid);
    add(t->mid, t->x, rows * H);
    rms_norm(t->b, t->sb, t->mid, b->norm2, rows, H, b->eps);
    linear(b, GATE, t->b, rows, t->low[GATE], t->g);
    linear(b, UP, t->b, rows, t->low[UP], t->u);
    silu(t->m, t->g, t->u, rows * b->units);
    linear(b, DOWN, t->m, rows, t->low[DOWN], t->y);
    add(t->y, t->mid, rows * H);
}

void forward(const Block *b, Tape *t, const Batch *n)
{
    if (n->rows > t->rows || attention_size(b, n) > t->weights) { fprintf(stderr, "a batch is larger than its tape\n"); exit(1); }
    float *pos = malloc(n->rows * sizeof *pos);
    for (long i = 0; i < n->texts; i++)
        for (long r = 0; r < n->len[i]; r++) pos[n->start[i] + r] = r;
    until_attention(b, t, pos, n->rows);
    attention(t->z, t->p, t->Qn, t->Kn, t->v, n->texts, n->start, n->len, b->heads, b->groups, b->d);
    after_attention(b, t, n->rows);
    free(pos);
}
void forward_on(const Block *b, Tape *t, float *K, float *V, long rows, long before)
{
    const long gd = b->groups * b->d;
    if (rows > t->rows || before + rows > t->longest) { fprintf(stderr, "a text is longer than its room\n"); exit(1); }
    float *pos = malloc(rows * sizeof *pos);
    for (long r = 0; r < rows; r++) pos[r] = before + r;
    until_attention(b, t, pos, rows);
    move(K + before * gd, t->Kn, rows * gd), move(V + before * gd, t->v, rows * gd);
    attention_on(t->z, t->p, t->Qn, K, V, rows, before, b->heads, b->groups, b->d);
    after_attention(b, t, rows);
    free(pos);
}

/* is there an adapter in one of the matrices before this one? */
static int learns_before(const Block *b, int i)
{
    while (i-- > 0)
        if (b->m[i].A) return 1;
    return 0;
}

void backward(Block *b, Tape *t, const Batch *n)
{
    const long rows = n->rows, H = b->width;
    linear_back(b, DOWN, t->m, t->low[DOWN], t->dy, rows, t->t, learns_before(b, DOWN) ? t->dm : NULL, 0);
    if (!learns_before(b, DOWN)) return;
    silu_back(t->g, t->u, t->dm, rows * b->units);              /* g and u are their own gradients from here on */
    const int more = learns_before(b, GATE);
    linear_back(b, GATE, t->b, t->low[GATE], t->g, rows, t->t, more ? t->db : NULL, 0);
    linear_back(b, UP, t->b, t->low[UP], t->u, rows, t->t, more ? t->db : NULL, 1);
    if (!more) return;
    rms_norm_back(t->dy, t->db, t->mid, t->sb, b->norm2, rows, H, 1);   /* dy is now the gradient of mid */
    linear_back(b, O, t->z, t->low[O], t->dy, rows, t->t, learns_before(b, O) ? t->dz : NULL, 0);
    if (!learns_before(b, O)) return;
    attention_back(t->dQ, t->dK, t->dV, t->dp, t->dz, t->p, t->Qn, t->Kn, t->v, n->texts, n->start, n->len, b->heads,
                   b->groups, b->d);
    turn(t->dQ, rows, b->heads, b->d, t->pos, t->cs, 1);
    turn(t->dK, rows, b->groups, b->d, t->pos, t->cs, 1);
    if (b->normq) {
        rms_norm_back(t->dq, t->dQ, t->q, t->sq, b->normq, rows * b->heads, b->d, 0);
        rms_norm_back(t->dk, t->dK, t->k, t->sk, b->normk, rows * b->groups, b->d, 0);
    }
    linear_back(b, Q, t->a, t->low[Q], t->dq, rows, t->t, NULL, 0);
    linear_back(b, K, t->a, t->low[K], t->dk, rows, t->t, NULL, 0);
    linear_back(b, V, t->a, t->low[V], t->dV, rows, t->t, NULL, 0);
}

/* One transformer block and the way back through it.
 *
 *     a = norm(x)
 *     q, k, v = a Wq', a Wk', a Wv'        (Qwen3 norms q and k once more)
 *     mid = x + attention(q, k, v) Wo'
 *     b = norm(mid)
 *     y = mid + mlp(b),   mlp(b) = (silu(b Wgate') * b Wup') Wdown'
 *
 * With experts, mlp(b) is a mixture: the router b R' picks the few best experts
 * of a token, and a softmax over their scores gives the shares.
 *
 * Every matrix W may have an adapter: x W' + scale (x A) B. Only adapters
 * learn, and only inside this block: x is a constant, so the way back ends at
 * the adapters of q, k and v. That is all the calculus the method needs. */
#include "block.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

/* ---------------------------------------------------------------- room */
size_t attention_size(const Block *b, const Batch *n)
{
    double squares = 0;
    for (long i = 0; i < n->texts; i++) squares += (double)n->len[i] * n->len[i];
    return attention_room(b->heads, squares);
}
long rank_of(const Block *b, int i) { return b->experts && i >= GATE ? b->rank_experts : b->rank + (i == DOWN ? b->extra : 0); }
Block block_widest(const Block *b, long blocks)
{
    Block w = b[0];
    w.extra = 0;
    for (long L = 0; L < blocks; L++) for (int i = 0; i < SEVEN; i++) if (b[L].m[i].A) {
        const long r = rank_of(b + L, i);
        w.m[i].A = b[L].m[i].A, w.rank = r > w.rank ? r : w.rank;
    }
    w.rank_experts = w.rank;
    return w;
}

/* Room for so many attention weights, and for their gradient. The gradient takes the place of the three arrays of the MLP if there is room behind those of the attention. */
void tape_attention(Tape *t, const Block *b, size_t weights)
{
    if (t->dp_too) drop(t->dp);
    drop(t->p), t->p = card(weights), t->weights = weights, t->dp_too = 0;
    if (!t->learns) return;
    const size_t gd = b->groups * b->d, visits = b->experts ? t->rows * b->active : t->rows;
    t->dp_too = t->own || t->dV + t->rows * gd + weights > t->g + 3 * visits * b->units, t->dp = t->dp_too ? card(weights) : t->dV + t->rows * gd;
}
Tape *tape_new(const Block *b, long rows, size_t weights, long longest, double theta, int learns)
{
    Tape *t = calloc(1, sizeof *t);
    const long H = b->width, M = b->units, hd = b->heads * b->d, gd = b->groups * b->d, visits = b->experts ? rows * b->active : rows;
    t->rows = rows, t->longest = longest, t->learns = learns;
    t->x = card(rows * H), t->y = card(rows * H), t->a = card(rows * H), t->mid = card(rows * H), t->b = card(rows * H);
    t->q = card(rows * hd), t->k = card(rows * gd), t->v = card(rows * gd), t->z = card(rows * hd);
    t->Qn = b->normq ? card(rows * hd) : t->q, t->Kn = b->normk ? card(rows * gd) : t->k;
    t->sq = card(rows * b->heads), t->sk = card(rows * b->groups), t->sb = card(rows);
    t->g = card(3 * visits * M), t->u = t->g + visits * M, t->m = t->u + visits * M;
    t->pos = card(rows), t->cs = card(longest * b->d);
    for (int i = 0; i < SEVEN; i++) t->low[i] = b->m[i].A ? card((i >= GATE ? visits : rows) * rank_of(b, i)) : NULL;
    if (b->experts) {
        t->s = card(rows * b->experts), t->hs = ram(rows * b->experts), t->hv = ram(2 * visits);
        t->from = card(visits), t->share = card(visits), t->where = card(visits), t->mix = card(visits);
        t->bx = card(visits * H), t->yx = card(visits * H);
        t->first = malloc((b->experts + 1) * sizeof *t->first);
        if (learns) t->dmix = card(visits), t->dbx = card(visits * H);
    }
    if (learns) {
        long most = 0;
        for (int i = 0; i < SEVEN; i++) {
            const long n = (i >= GATE ? visits : rows) * rank_of(b, i);
            if (b->m[i].A && n > most) most = n;
        }
        t->t = card(most), t->dy = card(rows * H), t->db = card(rows * H);
        t->target = card(rows * H), t->c = card(rows), t->err = card(rows);
        /* The gradient of m takes the place of m, for that of the last matrix is made first. When the way back has left the MLP, its three arrays are free for the attention. */
        const size_t wide = b->normq ? 2 : 1, needs = rows * ((1 + wide) * hd + (1 + wide) * gd), free_there = 3 * visits * M;
        t->dm = t->m;
        t->own = needs <= free_there ? NULL : card(needs), t->dz = t->own ? t->own : t->g;
        t->dQ = t->dz + rows * hd, t->dq = b->normq ? t->dQ + rows * hd : t->dQ, t->dK = t->dq + rows * hd, t->dk = b->normk ? t->dK + rows * gd : t->dK, t->dV = t->dk + rows * gd;
    }
    tape_attention(t, b, weights);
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
    if (t->dp_too) drop(t->dp);
    float *all[] = {t->x, t->y, t->a, t->q, t->k, t->sq, t->sk, t->v, t->z, t->p, t->mid, t->b, t->sb, t->g,
                    t->t, t->dy, t->db, t->own, t->target, t->c, t->err, t->pos, t->cs,
                    t->s, t->hs, t->from, t->share, t->where, t->mix, t->dmix, t->hv, t->bx, t->yx, t->dbx};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) drop(all[i]);
    for (int i = 0; i < SEVEN; i++) drop(t->low[i]);
    drop(t->brief), drop(t->rest);
    free(t->first), free(t);
}

void adapters_new(Block *b, long rank, long rank_experts, float scale, unsigned which)
{
    b->rank = rank, b->rank_experts = rank_experts, b->scale = scale, b->pars = 0;
    for (int i = 0; i < SEVEN; i++)
        if (which >> i & 1) b->pars += rank_of(b, i) * (b->m[i].in + b->m[i].out) * (b->experts && i >= GATE ? b->experts : 1);
    b->par = card(b->pars), b->grad = card(b->pars), b->mean = card(b->pars), b->square = card(b->pars);
    zero(b->mean, b->pars), zero(b->square, b->pars);
    float *p = b->par, *g = b->grad;
    for (int i = 0; i < SEVEN; i++) {           /* all A of a matrix, one expert after the other, then all B */
        Matrix *m = &b->m[i];
        const long n = rank_of(b, i) * (b->experts && i >= GATE ? b->experts : 1);
        if (!(which >> i & 1)) continue;
        m->A = p, m->dA = g, p += n * m->in, g += n * m->in;
        m->B = p, m->dB = g, p += n * m->out, g += n * m->out;
    }
}
void adapters_drop(Block *b)
{
    drop(b->par), drop(b->grad), drop(b->mean), drop(b->square);
    b->par = b->grad = b->mean = b->square = NULL, b->pars = 0, b->rank = b->rank_experts = 0;
    for (int i = 0; i < SEVEN; i++) b->m[i].A = b->m[i].B = b->m[i].dA = b->m[i].dB = NULL;
}
static size_t brief_room(const Block *b, const Tape *t);
void matrices_learn(Block *b, Tape *t, unsigned which, int brief_too)
{
    size_t most = 0;
    block_full(b), t->halves = 0, t->brief_of = NULL;
    if (brief_too) block_brief(b, t);
    if (brief_too && !t->rest) t->rest = card(brief_room(b, t));
    for (int i = 0; i < SEVEN; i++) {
        const size_t n = (size_t)b->m[i].in * b->m[i].out;
        if (!(which >> i & 1)) continue;
        b->m[i].mean = card(n), b->m[i].square = card(n), zero(b->m[i].mean, n), zero(b->m[i].square, n);
        if (n > most) most = n;
    }
    t->slope = card(most);
}
void matrices_done(Block *b, Tape *t)
{
    for (int i = 0; i < SEVEN; i++) drop(b->m[i].mean), drop(b->m[i].square), b->m[i].mean = b->m[i].square = NULL;
    drop(t->slope), t->slope = NULL;
    block_full(b), t->brief_of = NULL;
}
Matrix expert(const Block *b, int i, long e)
{
    Matrix m = b->m[i];
    const long r = rank_of(b, i);
    if (m.W) m.W += e * m.in * m.out;
    if (m.S) m.S += e * m.in * m.out / 2;
    if (m.code) m.code += e * m.in * m.out / 8, m.step += e * m.in * m.out / 64;
    if (m.A) m.A += e * r * m.in, m.B += e * r * m.out, m.dA += e * r * m.in, m.dB += e * r * m.out;
    return m;
}

/* ---------------------------------------------------------------- one matrix, there and back */
static size_t brief_room(const Block *b, const Tape *t)                 /* for the widest input or output of a product */
{
    const long visits = t->rows * (b->experts ? b->active : 1), hd = b->heads * b->d, most = b->units > hd ? b->units : hd;
    return (visits * (most > b->width ? most : b->width) + 1) / 2;
}
void block_brief(Block *b, Tape *t)
{
    if (!t->brief) t->brief = card(brief_room(b, t));
    for (int i = 0; i < SEVEN; i++) {
        Matrix *m = &b->m[i];
        const size_t n = (size_t)m->in * m->out * (b->experts && i >= GATE ? b->experts : 1);
        if (!m->S) m->S = card((n + 1) / 2), brief(m->S, m->W, n);
    }
    t->halves = 0, t->brief_of = NULL;
}
int block_halves(Block *b, Tape *t)
{
    for (int i = 0; i < SEVEN; i++)
        if (!b->m[i].W || !is_brief(b->m[i].W, (size_t)b->m[i].in * b->m[i].out * (b->experts && i >= GATE ? b->experts : 1))) return 0;
    block_brief(b, t);
    if (!t->rest) t->rest = card(brief_room(b, t));
    return t->halves = 1;
}
void block_full(Block *b) { for (int i = 0; i < SEVEN; i++) drop(b->m[i].S), b->m[i].S = NULL; }

static void linear(const Matrix *m, long r, float scale, const float *x, long n, float *low, float *y, Tape *t)
{
    if (m->S) {
        if (t->brief_of != x) {         /* Q, K and V take the same, and so do GATE and UP */
            if (t->halves) halves(t->brief, t->rest, x, n * m->in);
            else brief(t->brief, x, n * m->in);
            t->brief_of = x;
        }
        gemm_brief(0, 1, n, m->out, m->in, 1, t->brief, m->in, m->S, m->in, 0, y, m->out);
        if (t->halves) gemm_brief(0, 1, n, m->out, m->in, 1, t->rest, m->in, m->S, m->in, 1, y, m->out);
    } else if (m->code) {
        const float *code = m->code, *step = m->step;
        const size_t all = (size_t)m->in * m->out;
        if (m->visit) move(m->visit, code, all / 8), move(m->visit + all / 8, step, all / 64), code = m->visit, step = code + all / 8;
        thin(y, x, n, code, step, m->out, m->in, m->room);
    }
    else gemm(0, 1, n, m->out, m->in, 1, x, m->in, m->W, m->in, 0, y, m->out);
    if (m->A) {
        gemm(0, 0, n, r, m->in, 1, x, m->in, m->A, r, 0, low, r);
        gemm(0, 0, n, m->out, r, scale, low, r, m->B, m->out, 1, y, m->out);
    }
    if (m->few) {
        gemm(0, 1, n, m->few, m->in, 1, x, m->in, m->E, m->in, 0, m->mid, m->few);
        gemm(0, 0, n, m->out, m->few, 1, m->mid, m->few, m->F, m->out, 1, y, m->out);
    }
}
/* dy is the gradient at the output. If dx is given it gets the gradient at the input, added if `more`. */
static void linear_back(const Matrix *m, long r, float scale, const float *x, const float *low, const float *dy, long n,
                        Tape *tape, float *dx, int more)
{
    float *t = tape->t;
    if (m->A) {                         /* the gradients first: dx may take the place of x */
        gemm(1, 0, r, m->out, n, scale, low, r, dy, m->out, 0, m->dB, m->out);
        gemm(0, 1, n, r, m->out, scale, dy, m->out, m->B, m->out, 0, t, r);
        gemm(1, 0, m->in, r, n, 1, x, m->in, t, r, 0, m->dA, r);
    }
    if (m->mean && m->S) {
        brief(tape->brief, dy, n * m->out), brief(tape->rest, x, n * m->in), tape->brief_of = NULL;
        gemm_brief(1, 0, m->out, m->in, n, 1, tape->brief, m->out, tape->rest, m->in, 0, tape->slope, m->in);
    } else if (m->mean) gemm(1, 0, m->out, m->in, n, 1, dy, m->out, x, m->in, 0, tape->slope, m->in);
    if (dx && m->S) {
        if (tape->halves) halves(tape->brief, tape->rest, dy, n * m->out);
        else brief(tape->brief, dy, n * m->out);
        tape->brief_of = NULL;
        gemm_brief(0, 0, n, m->in, m->out, 1, tape->brief, m->out, m->S, m->in, more, dx, m->in);
        if (tape->halves) gemm_brief(0, 0, n, m->in, m->out, 1, tape->rest, m->out, m->S, m->in, 1, dx, m->in);
    } else if (dx) gemm(0, 0, n, m->in, m->out, 1, dy, m->out, m->W, m->in, more, dx, m->in);
    if (dx && m->A) gemm(0, 1, n, m->in, r, 1, t, r, m->A, r, 1, dx, m->in);
    if (m->mean) {                      /* nothing needs its old numbers any more */
        adam(m->W, m->mean, m->square, tape->slope, (size_t)m->in * m->out, tape->rate, tape->step);
        if (m->S) brief(m->S, m->W, (size_t)m->in * m->out);
    }
}
#define THERE(i, x, n, y) linear(&b->m[i], rank_of(b, i), b->scale, x, n, t->low[i], y, t)
#define BACK(i, x, dy, n, dx, more) linear_back(&b->m[i], rank_of(b, i), b->scale, x, t->low[i], dy, n, t, dx, more)

/* ---------------------------------------------------------------- experts */
#define VISITED(e, at, n) for (long e = 0, at, n; e < b->experts; e++) if (at = t->first[e], (n = t->first[e + 1] - at) > 0)

/* who works on what: the best experts of each token, their shares, and all visits sorted by expert */
static void route(const Block *b, Tape *t, long rows)
{
    const long E = b->experts, k = b->active, H = b->width;
    gemm(0, 1, rows, E, H, 1, t->b, H, b->router, H, 0, t->s, E);
    move(t->hs, t->s, rows * E);
    float *share = t->hv, *place = t->hv + rows * k;            /* per token: shares, and which experts */
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) {
        const float *s = t->hs + r * E;
        float *w = share + r * k, *e = place + r * k, sum = 0;
        for (long i = 0; i < k; i++) {
            long best = -1;
            for (long j = 0; j < E; j++) {
                int taken = 0;
                for (long l = 0; l < i; l++) taken |= (long)e[l] == j;
                if (!taken && (best < 0 || s[j] > s[best])) best = j;
            }
            e[i] = best;
            sum += w[i] = expf(s[best] - s[(long)e[0]]);
        }
        for (long i = 0; i < k; i++) w[i] /= sum;
    }
    memset(t->first, 0, (E + 1) * sizeof *t->first);
    for (long v = 0; v < rows * k; v++) t->first[(long)place[v] + 1]++;
    for (long e = 0; e < E; e++) t->first[e + 1] += t->first[e];
    for (long v = 0; t->count && v < rows * k; v++) t->count[(t->label ? t->label[v / k] : 0) * E + (long)place[v]]++;
    long *next = malloc(E * sizeof *next);
    memcpy(next, t->first, E * sizeof *next);
    float *from = ram(rows * k), *by_visit = ram(rows * k);
    for (long v = 0; v < rows * k; v++) {
        const long at = next[(long)place[v]]++;
        from[at] = v / k, by_visit[at] = share[v], place[v] = at;
    }
    move(t->from, from, rows * k), move(t->share, by_visit, rows * k), move(t->where, place, rows * k), move(t->mix, share, rows * k);
    drop(from), drop(by_visit), free(next);
}
#define LOW(i) (t->low[i] ? t->low[i] + at * r : NULL)               /* what the adapters have between their factors, if there are any */
static void experts_there(const Block *b, Tape *t, long rows)
{
    const long H = b->width, M = b->units, r = b->rank_experts, k = b->active;
    route(b, t, rows);
    pick(t->bx, t->b, t->from, NULL, rows * k, H);
    VISITED(e, at, n) {
        const Matrix g = expert(b, GATE, e), u = expert(b, UP, e);
        linear(&g, r, b->scale, t->bx + at * H, n, LOW(GATE), t->g + at * M, t);
        linear(&u, r, b->scale, t->bx + at * H, n, LOW(UP), t->u + at * M, t);
    }
    silu(t->m, t->g, t->u, rows * k * M);
    VISITED(e, at, n) {
        const Matrix d = expert(b, DOWN, e);
        linear(&d, r, b->scale, t->m + at * M, n, LOW(DOWN), t->yx + at * H, t);
    }
    gather(t->y, t->yx, t->where, t->mix, rows, k, H, 0);
}
/* dy is the gradient of the mixture; db gets that of the state in front of it unless `more` is 0 */
static void experts_back(const Block *b, Tape *t, long rows, const float *dy, int more)
{
    const long H = b->width, M = b->units, E = b->experts, r = b->rank_experts, k = b->active;
    if (more) agree(t->dmix, t->yx, dy, t->where, rows, k, H);
    pick(t->yx, dy, t->from, t->share, rows * k, H);            /* yx is now the gradient of each expert's output */
    VISITED(e, at, n) {
        const Matrix d = expert(b, DOWN, e);
        linear_back(&d, r, b->scale, t->m + at * M, LOW(DOWN), t->yx + at * H, n, t, t->dm + at * M, 0);
    }
    silu_back(t->g, t->u, t->dm, rows * k * M);
    VISITED(e, at, n) {
        const Matrix g = expert(b, GATE, e), u = expert(b, UP, e);
        linear_back(&g, r, b->scale, t->bx + at * H, LOW(GATE), t->g + at * M, n, t, more ? t->dbx + at * H : NULL, 0);
        linear_back(&u, r, b->scale, t->bx + at * H, LOW(UP), t->u + at * M, n, t, more ? t->dbx + at * H : NULL, 1);
    }
    if (!more) return;
    gather(t->db, t->dbx, t->where, NULL, rows, k, H, 0);
    /* the shares depend on the state too, through the router */
    float *share = t->hv, *place = t->hv + rows * k, *d = ram(rows * k);
    move(d, t->dmix, rows * k), move(share, t->mix, rows * k), move(place, t->where, rows * k);
    long *who = malloc(rows * k * sizeof *who);
    for (long e = 0; e < E; e++) for (long v = t->first[e]; v < t->first[e + 1]; v++) who[v] = e;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < rows; i++) {
        float *ds = t->hs + i * E, mean = 0;
        memset(ds, 0, E * sizeof *ds);
        for (long j = i * k; j < (i + 1) * k; j++) mean += share[j] * d[j];
        for (long j = i * k; j < (i + 1) * k; j++) ds[who[(long)place[j]]] = share[j] * (d[j] - mean);
    }
    move(t->s, t->hs, rows * E);
    gemm(0, 0, rows, H, E, 1, t->s, E, b->router, H, 1, t->db, H);
    finish(), drop(d), free(who);
}

/* ---------------------------------------------------------------- the block */
static void until_attention(const Block *b, Tape *t, const float *pos, long rows)
{
    move(t->pos, pos, rows);
    rms_norm(t->a, NULL, t->x, b->norm1, rows, b->width, b->eps);
    THERE(Q, t->a, rows, t->q), THERE(K, t->a, rows, t->k), THERE(V, t->a, rows, t->v);
    if (b->bias[Q]) add_row(t->q, b->bias[Q], rows, b->heads * b->d), add_row(t->k, b->bias[K], rows, b->groups * b->d), add_row(t->v, b->bias[V], rows, b->groups * b->d);
    if (b->normq) {
        rms_norm(t->Qn, t->sq, t->q, b->normq, rows * b->heads, b->d, b->eps);
        rms_norm(t->Kn, t->sk, t->k, b->normk, rows * b->groups, b->d, b->eps);
    }
    turn(t->Qn, rows, b->heads, b->d, t->pos, t->cs, 0);
    turn(t->Kn, rows, b->groups, b->d, t->pos, t->cs, 0);
}
static void until_mlp(const Block *b, Tape *t, long rows)
{
    const long H = b->width;
    THERE(O, t->z, rows, t->mid);
    if (b->branch != 1) stretch(t->mid, t->mid, b->branch, rows * H);
    add(t->mid, t->x, rows * H);
    rms_norm(t->b, t->sb, t->mid, b->norm2, rows, H, b->eps);
}
static void mlp_there(const Block *b, Tape *t, long rows)
{
    const long H = b->width;
    if (b->experts) experts_there(b, t, rows);
    else {
        THERE(GATE, t->b, rows, t->g), THERE(UP, t->b, rows, t->u);
        silu(t->m, t->g, t->u, rows * b->units);
        THERE(DOWN, t->m, rows, t->y);
    }
    if (b->branch != 1) stretch(t->y, t->y, b->branch, rows * H);
    add(t->y, t->mid, rows * H);
}
static void after_attention(const Block *b, Tape *t, long rows) { until_mlp(b, t, rows), mlp_there(b, t, rows); }

static void forward_some(const Block *b, Tape *t, const Batch *n, int whole)
{
    if (n->rows > t->rows || attention_size(b, n) > t->weights) { fprintf(stderr, "a batch is larger than its tape\n"); exit(1); }
    t->brief_of = NULL;                                 /* the arrays have new contents */
    float *pos = malloc(n->rows * sizeof *pos);
    for (long i = 0; i < n->texts; i++)
        for (long r = 0; r < n->len[i]; r++) pos[n->start[i] + r] = r;
    until_attention(b, t, pos, n->rows);
    attention(t->z, t->p, t->Qn, t->Kn, t->v, n->texts, n->start, n->len, b->heads, b->groups, b->d, b->focus);
    if (whole) after_attention(b, t, n->rows);
    else until_mlp(b, t, n->rows);
    free(pos);
}
void forward(const Block *b, Tape *t, const Batch *n) { forward_some(b, t, n, 1); }
void forward_to_mlp(const Block *b, Tape *t, const Batch *n) { forward_some(b, t, n, 0); }
void forward_from_middle(const Block *b, Tape *t, long rows)
{
    t->brief_of = NULL;
    rms_norm(t->b, t->sb, t->mid, b->norm2, rows, b->width, b->eps), mlp_there(b, t, rows);
}
void forward_on(const Block *b, Tape *t, float *K, float *V, long rows, long before)
{
    const long gd = b->groups * b->d;
    if (rows > t->rows || before + rows > t->longest) { fprintf(stderr, "a text is longer than its room\n"); exit(1); }
    float *pos = malloc(rows * sizeof *pos);
    for (long r = 0; r < rows; r++) pos[r] = before + r;
    until_attention(b, t, pos, rows);
    move(K + before * gd, t->Kn, rows * gd), move(V + before * gd, t->v, rows * gd);
    attention_on(t->z, t->p, t->Qn, K, V, rows, before, b->heads, b->groups, b->d, b->focus);
    after_attention(b, t, rows);
    free(pos);
}

void forward_each(const Block *b, Tape *t, float *K, float *V, long room, long texts, const long *before)
{
    float *pos = calloc(texts + 1, sizeof *pos);
    for (long i = 0; i < texts; i++) pos[i] = before[i];
    until_attention(b, t, pos, texts);
    attention_each(t->z, t->p, t->Qn, t->Kn, t->v, K, V, t->pos, room, texts, b->heads, b->groups, b->d, b->focus);
    after_attention(b, t, texts);
    free(pos);
}

/* does one of the matrices before this one learn? */
static int learns_before(const Block *b, int i)
{
    while (i-- > 0)
        if (b->m[i].A || b->m[i].mean) return 1;
    return 0;
}

void backward(Block *b, Tape *t, const Batch *n)
{
    const long rows = n->rows, H = b->width;
    const int more = learns_before(b, GATE);
    const float *dy = t->dy;
    if (b->branch != 1) stretch(t->db, t->dy, b->branch, rows * H), dy = t->db;
    if (b->experts) zero(b->grad, b->pars), experts_back(b, t, rows, dy, more);      /* some experts may have had no visit */
    else {
        BACK(DOWN, t->m, dy, rows, learns_before(b, DOWN) ? t->dm : NULL, 0);
        if (!learns_before(b, DOWN)) return;
        silu_back(t->g, t->u, t->dm, rows * b->units);          /* g and u are their own gradients from here on */
        BACK(GATE, t->b, t->g, rows, more ? t->db : NULL, 0);
        BACK(UP, t->b, t->u, rows, more ? t->db : NULL, 1);
    }
    if (!more) return;
    rms_norm_back(t->dy, t->db, t->mid, t->sb, b->norm2, rows, H, 1);   /* dy is now the gradient of mid */
    if (b->branch != 1) stretch(t->dy, t->dy, b->branch, rows * H);
    BACK(O, t->z, t->dy, rows, learns_before(b, O) ? t->dz : NULL, 0);
    if (!learns_before(b, O)) return;
    attention_back(t->dQ, t->dK, t->dV, t->dp, t->dz, t->p, t->Qn, t->Kn, t->v, n->texts, n->start, n->len, b->heads,
                   b->groups, b->d, b->focus);
    turn(t->dQ, rows, b->heads, b->d, t->pos, t->cs, 1);
    turn(t->dK, rows, b->groups, b->d, t->pos, t->cs, 1);
    if (b->normq) {
        rms_norm_back(t->dq, t->dQ, t->q, t->sq, b->normq, rows * b->heads, b->d, 0);
        rms_norm_back(t->dk, t->dK, t->k, t->sk, b->normk, rows * b->groups, b->d, 0);
    }
    BACK(Q, t->a, t->dq, rows, NULL, 0), BACK(K, t->a, t->dk, rows, NULL, 0), BACK(V, t->a, t->dV, rows, NULL, 0);
}

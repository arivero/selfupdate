#include "quick.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

/* Matrices that take the same input, as one: y = x W' + t B with t = scale x A. Q, K and V are such a group, O, GATE and UP, and DOWN. */
typedef struct {
    long in, out, r;                    /* r: the ranks of its adapters together */
    int parts;                          /* so many matrices, all with the same rank, */
    long wide[3];                       /* and the outputs of each */
    float *A, *B;                       /* r x in and r x out. B has zeros where a matrix has nothing to do with another one's adapter */
    float *dA, *dB;                     /* in x r and r x out, in 32 bits */
    float *M;                           /* [W B'; A' 0], so that [x t] [W B']' is y, and [dy s] [W; A'] the gradient at x. Not for Q, K and V */
    long ld;                            /* the length of its rows */
} Group;
enum { QKV, OUT, MLP, LAST, GROUPS };

struct Quick {
    Block *b;
    int way, brief, halves;             /* brief: arrays of type Some hold bfloat16; halves: see large() */
    size_t cells, weights;              /* the room for rows and weights of the attention */
    long rows, ldk, ldz, ldo, ldb, ldg, ldm;            /* how far the rows of known, z, o, b, gu and m are apart: behind the states is room for t or s */
    Group g[GROUPS];
    float *W3;                          /* [Wq; Wk; Wv] */
    float *bias;                        /* [bq bk bv], NULL if the block has none */
    const float *cs;
    float *a, *more, *s3, *qp, *kp, *vp, *zp, *S, *p, *dp, *z, *o, *b_, *gu, *m, *mid, *lack, *s, *far, *hi, *lo;       /* more: what the adapters of Q, K and V give */
    float *news;                        /* on the card: seats, lengths and what each row counts */
    char *wrote;                        /* the same here */
    float *all[64];                     /* every array on the card, */
    int arrays;                         /* and how many there are */
    Piece piece[2 * SEVEN];
};
#define NUMBERS(n) (q->brief ? ((n) + 1) / 2 : (n))                                             /* so many places of a float array do n numbers take */
#define AT(p, i) ((float *)((char *)(p) + (size_t)(i) * (q->brief ? 2 : 4)))                    /* number i of an array of type Some */
#define SHORT_AT(p, i) ((float *)((char *)(p) + (size_t)(i) * 2))                               /* and of one that holds bfloat16 in any case */
#define NEWS(texts, rows) ((rows) * sizeof(Seat) + (texts) * sizeof(unsigned) + 2 * (rows) * sizeof(float))

int quick_can(const Block *b, int way)
{
    int all = !b->experts && q_ready(way, b->d);
    for (int i = 0; i < SEVEN; i++) all = all && b->m[i].A && b->m[i].W && !b->m[i].few;
    return all;
}
static float *full(Quick *q, size_t n) { return zero(q->all[q->arrays] = card(n), n), q->all[q->arrays++]; }   /* room for n numbers of 32 bits */
static float *some(Quick *q, size_t n) { return full(q, NUMBERS(n)); }

Quick *quick_new(Block *b, const Tape *t, int way, long rows, size_t weights)
{
    Quick *q = calloc(1, sizeof *q);
    const long H = b->width, M = b->units, hd = b->heads * b->d, gd = b->groups * b->d, r = rank_of(b, Q), rd = rank_of(b, DOWN), n = q->rows = rows, cells = q->cells = 1.15 * n / q_similar() + 1;
    q->b = b, q->way = way, q->brief = way == BRIEF, q->cs = t->cs, q->halves = way == EXACT;
    for (int i = O; i < SEVEN; i++) q->halves = q->halves && is_brief(b->m[i].W, b->m[i].in * b->m[i].out);
    const long twice = q->halves ? 2 : 1;                                                       /* A and B in two halves, too */
    q->g[QKV] = (Group){.in = H, .out = hd + 2 * gd, .r = 3 * r, .parts = 3, .wide = {hd, gd, gd}}, q->g[OUT] = (Group){.in = hd, .out = H, .r = r, .parts = 1, .wide = {H}};
    q->g[MLP] = (Group){.in = H, .out = 2 * M, .r = 2 * r, .parts = 2, .wide = {M, M}}, q->g[LAST] = (Group){.in = M, .out = H, .r = rd, .parts = 1, .wide = {H}};
    for (int k = 0; k < GROUPS; k++) {
        Group *g = &q->g[k];
        g->A = some(q, g->r * g->in), g->B = some(q, g->r * g->out), g->dA = full(q, g->in * g->r), g->dB = full(q, g->r * g->out), g->ld = g->in + twice * g->r;
        if (k != QKV) g->M = q->halves ? full(q, ((g->out + 2 * g->r) * g->ld + 1) / 2) : some(q, (g->out + g->r) * g->ld);
    }
    /* where each matrix has its place in its group: from which adapter and which output on */
    static const int of[SEVEN] = {QKV, QKV, QKV, OUT, MLP, MLP, LAST};
    const long rank[SEVEN] = {0, r, 2 * r, 0, 0, r, 0}, out[SEVEN] = {0, hd, hd + gd, 0, 0, M, 0};
    q->W3 = some(q, q->g[QKV].out * H);
    if (b->bias[Q]) q->bias = full(q, hd + 2 * gd), move(q->bias, b->bias[Q], hd), move(q->bias + hd, b->bias[K], gd), move(q->bias + hd + gd, b->bias[V], gd);
    for (int i = 0; i < SEVEN; i++) {
        const Matrix *m = &b->m[i];
        const Group *g = &q->g[of[i]];
        const long k = rank_of(b, i);
        if (i < O) q_shorten(AT(q->W3, out[i] * H), H, m->W, m->out, H, q->brief);
        else q_shorten(q->halves ? SHORT_AT(g->M, out[i] * g->ld) : AT(g->M, out[i] * g->ld), g->ld, m->W, m->out, m->in, q->brief || q->halves);
#define BIG(at) (i < O ? NULL : q->halves ? SHORT_AT(g->M, at) : AT(g->M, at))
        q->piece[2 * i] = (Piece){.first = m->A - b->par, .many = m->in * k, .cols = k, .grad = g->dA + rank[i], .gu = g->r, .gv = 1,
                                  .to = AT(g->A, rank[i] * g->in), .tu = 1, .tv = g->in, .big = BIG((g->out + rank[i]) * g->ld), .ld = g->ld, .second = q->halves ? g->r * g->ld : 0};
        q->piece[2 * i + 1] = (Piece){.first = m->B - b->par, .many = k * m->out, .cols = m->out, .grad = g->dB + rank[i] * g->out + out[i], .gu = g->out, .gv = 1,
                                      .to = AT(g->B, rank[i] * g->out + out[i]), .tu = g->out, .tv = 1, .big = BIG(out[i] * g->ld + g->in + rank[i]), .ld = g->ld, .second = q->halves ? g->r : 0};
    }
    if (b->still) {                                                                         /* a factor that does not learn: each of its rows gets the same row of zeros for its gradient */
        float *zeros = full(q, r + rd + hd + M + H);
        for (int k = 0; k < 2 * SEVEN; k++) if (b->still >> (k / 2 + (k % 2 ? 8 : 0)) & 1) q->piece[k].grad = zeros, q->piece[k].gu = 0, q->piece[k].gv = 1;
    }
    q->ldk = H + hd + 2 * gd, q->ldz = hd + r, q->ldo = H + rd, q->ldb = H + 2 * r, q->ldg = 2 * M + 2 * r, q->ldm = M + rd;
    q->a = some(q, n * (H + 3 * r)), q->more = some(q, n * q->g[QKV].out), q->s3 = some(q, n * 3 * r);
    q->qp = some(q, cells * hd), q->zp = some(q, cells * hd), q->kp = some(q, cells * gd), q->vp = some(q, cells * gd);
    q->weights = 1.25 * weights;                                                             /* with some room for heights that suit the card */
    q->S = full(q, q->weights), q->p = some(q, q->weights), q->dp = some(q, q->weights);
    q->z = some(q, n * q->ldz), q->o = some(q, n * q->ldo), q->b_ = some(q, n * q->ldb), q->m = some(q, n * q->ldm);
    q->gu = some(q, n * (q->ldg > q->g[QKV].out ? q->ldg : q->g[QKV].out));                     /* later it has room for dq, dk and dv */
    q->mid = full(q, n * H), q->lack = full(q, n * H), q->s = full(q, n), q->far = full(q, n);
    if (q->halves) q->hi = full(q, n * (M + 2 * r)), q->lo = full(q, n * (M + 2 * r));          /* the widest are 2 M + 4 r short numbers */
    q->news = full(q, NEWS(n, n) / sizeof(float) + 1), q->wrote = malloc(NEWS(n, n));
    q_learn(b->par, NULL, NULL, NULL, q->piece, b->pars, 0, 1, q->brief);
    return q;
}
void quick_drop(Quick *q)
{
    if (!q) return;
    finish();
    while (q->arrays) drop(q->all[--q->arrays]);
    free(q->wrote), free(q);
}

/* ---------------------------------------------------------------- products
 * C = alpha op(A) op(B) + beta C for arrays of type Some; in_full: C has 32 bits in any case */
static void product(const Quick *q, int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda, const float *B, long ldb, float beta, float *C, long ldc, int in_full)
{
    q_product(q->way, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, in_full, 1);
}
/* Y = alpha X M' + beta Y for the first g->out rows of M, or on the way back X M for its first g->in columns. X has states and, behind them, what the adapters add.
 *
 * In 32 bits this can be done by halves. Published weights are in bfloat16 already. So if X is the sum of two arrays in bfloat16, hi and lo, two brief products
 * give the same result up to the error of 32-bit sums, and they take much less time than one product in 32 bits. A and B come in
 * two halves as well; lo does not need the small ones. */
static void large(const Quick *q, const Group *g, int back, long rows, float alpha, const float *X, long ldx, float beta, float *Y, long ldy, int in_full)
{
    const long from = back ? g->out : g->in, to = back ? g->in : g->out, wide = from + 2 * g->r;
    if (!q->halves) { product(q, 0, !back, rows, to, from + g->r, alpha, X, ldx, g->M, g->ld, beta, Y, ldy, in_full); return; }
    q_halves(q->hi, q->lo, wide, X, ldx, rows, from, g->r);
    q_product(BRIEF, 0, !back, rows, to, wide, alpha, q->hi, wide, 0, g->M, g->ld, 0, beta, Y, ldy, 0, 1, 1);
    q_product(BRIEF, 0, !back, rows, to, wide - g->r, alpha, q->lo, wide, 0, g->M, g->ld, 0, 1, Y, ldy, 0, 1, 1);
}
/* what the adapters make of x goes behind it: t = scale x A */
static void behind(const Quick *q, const Group *g, long rows, float *x, long ldx) { product(q, 0, 1, rows, g->r, g->in, q->b->scale, x, ldx, g->A, g->in, 0, AT(x, g->in), ldx, 0); }
#define EACH_PART(g) for (long i = 0, at = 0, r = (g)->r / (g)->parts, wide; i < (g)->parts && (wide = (g)->wide[i]); at += wide, i++)
/* The gradients of A and B from dy, the gradient at the output, and s = scale dy B' goes behind that (or to s, if given) */
static void learned(const Quick *q, const Group *g, long rows, const float *x, long ldx, float *dy, long ldy, float *s, long lds)
{
    if (!s) s = AT(dy, g->out), lds = ldy;
    EACH_PART(g) {
        product(q, 1, 0, r, wide, rows, 1, AT(x, g->in + i * r), ldx, AT(dy, at), ldy, 0, g->dB + i * r * g->out + at, g->out, 1);
        product(q, 0, 1, rows, r, wide, q->b->scale, AT(dy, at), ldy, AT(g->B, i * r * g->out + at), g->out, 0, AT(s, i * r), lds, 0);
    }
    product(q, 1, 0, g->in, g->r, rows, 1, x, ldx, s, lds, 0, g->dA, g->r, 1);
}

/* ---------------------------------------------------------------- what stays the same in all steps */
size_t quick_known_size(const Quick *q, long rows) { return NUMBERS((size_t)rows * q->ldk); }
const float *quick_known_of(const Quick *q, const float *known, long row) { return AT(known, row * q->ldk); }
void quick_know(Quick *q, float *known, const float *x, long rows)
{
    const Block *b = q->b;
    const long H = b->width;
    for (long at = 0, n; at < rows; at += n) {
        n = rows - at < q->rows ? rows - at : q->rows;
        float *k = AT(known, at * q->ldk);
        move(q->mid, x + at * H, n * H);
        rms_norm(q->lack, NULL, q->mid, b->norm1, n, H, b->eps);
        q_shorten(k, q->ldk, q->lack, n, H, q->brief);
        if (q->bias) q_rows(AT(k, H), q->ldk, q->bias, n, q->g[QKV].out, q->brief);
        product(q, 0, 1, n, q->g[QKV].out, H, 1, k, q->ldk, q->W3, H, q->bias ? 1 : 0, AT(k, H), q->ldk, 0);
    }
}

/* ---------------------------------------------------------------- one step */
static int longer(const void *a, const void *b)
{
    const long *x = a, *y = b;
    return x[0] != y[0] ? (x[0] < y[0]) - (x[0] > y[0]) : (x[1] > y[1]) - (x[1] < y[1]);
}
/* Texts of similar length go side by side through the attention, the longest first. Gives 0 if there is no room for even heights. */
static long packs_of(const Quick *q, long (*order)[2], long texts, int even, Pack *pack)
{
    long packs = 0;
    size_t base = 0, offset = 0;
    for (long i = 0, k; i < texts; i = k, packs++) {
        const long high = even ? q_even(order[i][0]) : order[i][0];
        for (k = i; k < texts && order[k][0] >= q_similar() * order[i][0]; k++) ;
        pack[packs] = (Pack){i, k - i, high, base, offset};
        base += (k - i) * high, offset += (size_t)(k - i) * q->b->heads * high * high;
    }
    return !even || (base <= q->cells && offset <= q->weights) ? packs : 0;
}
/* where each text is, for q_triangles; 0 if there are too many of them, or no room */
static int spans(const Quick *q, Texts *all, long (*order)[2], const Batch *n, const Pack *pack, long packs)
{
    size_t used = 0;
    if (n->texts > TEXTS_AT_ONCE || q->ldz % 2) return 0;
    for (const Pack *k = pack; k < pack + packs; k++)
        for (long i = k->first; i < k->first + k->texts; i++) {
            const long rows = order[i][0];
            all->text[i] = (Span){rows, n->start[order[i][1]], k->base + (i - k->first) * k->high, k->high, used};
            used += (size_t)q->b->heads * rows * (rows + rows % 2);
        }
    return used <= q->weights;
}
void quick_step(Quick *q, const Batch *n, const float *const *x, const float *const *y, const float *const *known, const float *c, const float *most, float *err)
{
    const Block *b = q->b;
    const Group *g = q->g;
    const long rows = n->rows, H = b->width, M = b->units, d = b->d, heads = b->heads, groups = b->groups, hd = heads * d, gd = groups * d, out = g[QKV].out;
    const int brief = q->brief;
    /* who sits where */
    long order[n->texts][2], packs;
    Pack pack[n->texts];
    Seat *seat = (Seat *)q->wrote;
    unsigned *len = (unsigned *)(seat + rows);
    if (rows > q->rows) { fprintf(stderr, "a batch is larger than its room\n"); exit(1); }
    for (long i = 0; i < n->texts; i++) order[i][0] = n->len[i], order[i][1] = i;
    qsort(order, n->texts, sizeof *order, longer);
    if (!(packs = packs_of(q, order, n->texts, 1, pack))) packs = packs_of(q, order, n->texts, 0, pack);
    for (const Pack *k = pack; k < pack + packs; k++)
        for (long i = k->first; i < k->first + k->texts; i++) {
            const long text = order[i][1];
            len[i] = order[i][0];
            for (long j = 0; j < order[i][0]; j++)
                seat[n->start[text] + j] = (Seat){x[text] + j * H, y[text] + j * H, AT(known[text], j * q->ldk), k->base + (i - k->first) * k->high, k->high, j, i};
        }
    memcpy(len + n->texts, c, rows * sizeof *c);
    if (most) memcpy((float *)(len + n->texts) + rows, most, rows * sizeof *most);
    q_send(q->news, q->wrote, NEWS(n->texts, rows));
    seat = (Seat *)q->news, len = (unsigned *)(seat + rows), c = (float *)(len + n->texts);     /* now those on the card */
    if (most) most = c + rows;

    /* there: Q, K, V and the attention */
    q_gather(q->a, H + g[QKV].r, seat, rows, H, brief);
    behind(q, &g[QKV], rows, q->a, H + g[QKV].r);
    EACH_PART(&g[QKV]) product(q, 0, 0, rows, wide, r, 1, AT(q->a, H + i * r), H + g[QKV].r, AT(g[QKV].B, i * r * out + at), out, 0, AT(q->more, at), out, 0);
    q_enter(q->qp, seat, rows, H, q->more, out, b->normq, q->cs, heads, d, b->eps, brief);
    q_enter(q->kp, seat, rows, H + hd, AT(q->more, hd), out, b->normk, q->cs, groups, d, b->eps, brief);
    q_enter(q->vp, seat, rows, H + hd + gd, AT(q->more, hd + gd), out, NULL, NULL, groups, d, b->eps, brief);
    Texts all = {q->qp, q->kp, q->vp, q->z, q->zp, q->p, q->dp, q->ldz, heads, groups, b->focus, {{0}}};
    const int own = brief && spans(q, &all, order, n, pack, packs) && q_triangles(&all, n->texts, order[0][0], d, 0);
    if (!own) {
        q_attend(q->way, pack, packs, len, q->S, q->p, q->qp, q->kp, q->vp, q->zp, heads, groups, d, b->focus);
        q_carry(q->z, q->ldz, q->zp, seat, rows, heads, d, 0, brief);
    }
    behind(q, &g[OUT], rows, q->z, q->ldz), large(q, &g[OUT], 0, rows, 1, q->z, q->ldz, 0, q->o, q->ldo, 0);
    /* the residual sum, and the MLP. lack is mid - y first, and then the block's output less y */
    q_middle(q->mid, q->b_, q->ldb, q->lack, q->s, q->o, q->ldo, seat, b->norm2, rows, H, b->branch, b->eps, brief);
    behind(q, &g[MLP], rows, q->b_, q->ldb), large(q, &g[MLP], 0, rows, 1, q->b_, q->ldb, 0, q->gu, q->ldg, 0);
    q_silu(q->m, q->ldm, q->gu, q->ldg, rows, M, brief);
    behind(q, &g[LAST], rows, q->m, q->ldm), large(q, &g[LAST], 0, rows, b->branch, q->m, q->ldm, 1, q->lack, H, 1);
    if (err || most) apart(err ? err : q->far, q->lack, NULL, rows, H);
    if (most) bound((float *)c, err ? err : q->far, most, rows);

    /* and back: the gradient at a product's input takes the place of the input itself, which nobody needs any more */
    float *dy = q->o, *dq = q->gu;
    q_miss(dy, q->ldo, q->lack, c, rows, H, b->branch, brief);
    learned(q, &g[LAST], rows, q->m, q->ldm, dy, q->ldo, NULL, 0), large(q, &g[LAST], 1, rows, 1, dy, q->ldo, 0, q->m, q->ldm, 0);
    q_silu_back(q->gu, q->ldg, q->m, q->ldm, rows, M, brief);
    learned(q, &g[MLP], rows, q->b_, q->ldb, q->gu, q->ldg, NULL, 0), large(q, &g[MLP], 1, rows, 1, q->gu, q->ldg, 0, q->b_, q->ldb, 0);
    q_middle_back(dy, q->ldo, q->b_, q->ldb, q->mid, q->lack, q->s, c, b->norm2, rows, H, b->branch, brief);
    learned(q, &g[OUT], rows, q->z, q->ldz, dy, q->ldo, NULL, 0), large(q, &g[OUT], 1, rows, 1, dy, q->ldo, 0, q->z, q->ldz, 0);
    if (own) q_triangles(&all, n->texts, order[0][0], d, 1);
    else {
        q_carry(q->z, q->ldz, q->zp, seat, rows, heads, d, 1, brief);
        q_attend_back(q->way, pack, packs, len, q->S, q->p, q->dp, q->qp, q->kp, q->vp, q->zp, heads, groups, d, b->focus);
    }                                                                                          /* zp, kp and vp are now dQ, dK and dV */
    q_enter_back(dq, out, q->zp, seat, rows, H, q->more, out, b->normq, q->cs, heads, d, b->eps, brief);
    q_enter_back(AT(dq, hd), out, q->kp, seat, rows, H + hd, AT(q->more, hd), out, b->normk, q->cs, groups, d, b->eps, brief);
    q_enter_back(AT(dq, hd + gd), out, q->vp, seat, rows, H + hd + gd, AT(q->more, hd + gd), out, NULL, NULL, groups, d, b->eps, brief);
    learned(q, &g[QKV], rows, q->a, H + g[QKV].r, dq, out, q->s3, g[QKV].r);
}
void quick_refresh(Quick *q) { q_learn(q->b->par, NULL, NULL, NULL, q->piece, q->b->pars, 0, 1, q->brief); }
void quick_adam(Quick *q, float rate, int step) { q_learn(q->b->par, q->b->mean, q->b->square, NULL, q->piece, q->b->pars, rate, step, q->brief); }
void quick_gradients(Quick *q) { q_learn(q->b->par, NULL, NULL, q->b->grad, q->piece, q->b->pars, 0, 1, q->brief); }

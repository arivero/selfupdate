/* States of whole texts, and what the model reads out of the last ones. */
#include "states.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ops.h"

/* ---------------------------------------------------------------- states: one row of numbers for every token of every text */
States states_new(long texts, const long *len, long width, int on_card)
{
    States s = {.texts = texts, .start = malloc((texts + 1) * sizeof(long)), .len = malloc((texts + 1) * sizeof(long))};
    for (long i = 0; i < texts; i++) s.start[i] = s.rows, s.len[i] = len[i], s.rows += len[i];
    s.h = (on_card ? card : ram)((size_t)s.rows * width);
    return s;
}
States states_short(long texts, const long *len, long width)
{
    if (width % 2) { fprintf(stderr, "states of %ld numbers cannot be kept in the short form\n", width); exit(1); }
    States s = {.texts = texts, .start = malloc((texts + 1) * sizeof(long)), .len = malloc((texts + 1) * sizeof(long)), .half = 1};
    for (long i = 0; i < texts; i++) s.start[i] = s.rows, s.len[i] = len[i], s.rows += len[i];
    s.h = ram((size_t)s.rows * (width / 2 + 1));
    return s;
}
/* Short states travel to the card and back as they are and change their form there, so they need half of the time on the way. */
static float *halfway(size_t n)
{
    static float *room;
    static size_t have;
    if (n > have) drop(room), room = card(have = n);
    return room;
}
void states_out(const States *s, long row, float *x, long rows, long width)
{
    const size_t wide = s->half ? width / 2 + 1 : width;
    const float *y = s->h + row * wide;
    if (!s->half) { move(x, y, rows * wide); return; }
    if (is_card(x)) {
        const float *there = is_card(y) ? y : halfway(rows * wide);
        if (there != y) move((float *)there, y, rows * wide);
        lengthen_rows(x, there, rows, width);
        return;
    }
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) {
        const float *from = y + r * wide;
        const _Float16 *h = (const _Float16 *)(from + 1);
        for (long j = 0; j < width; j++) x[r * width + j] = from[0] * h[j];
    }
}
void states_in(States *s, long row, const float *x, long rows, long width)
{
    const size_t wide = s->half ? width / 2 + 1 : width;
    float *y = s->h + row * wide;
    if (!s->half) { move(y, x, rows * wide); return; }
    if (is_card(x)) {
        float *there = is_card(y) ? y : halfway(rows * wide);
        shorten_rows(there, x, rows, width);
        if (there != y) move(y, there, rows * wide);
        return;
    }
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) {                   /* as shorten_rows() does it on the card */
        const float *a = x + r * width;
        float *to = y + r * wide, high = 0;
        _Float16 *h = (_Float16 *)(to + 1);
        for (long j = 0; j < width; j++) high = fabsf(a[j]) > high ? fabsf(a[j]) : high;
        to[0] = high > 0 && high < INFINITY ? ldexpf(1, ilogbf(high) - 14) : 1;
        for (long j = 0; j < width; j++) h[j] = a[j] / to[0];
    }
}
void states_copy(States *to, long at, const States *from, long row, long rows, long width)
{
    if (to->half != from->half) { fprintf(stderr, "states of two forms\n"); exit(1); }
    const size_t wide = to->half ? width / 2 + 1 : width;
    move(to->h + at * wide, from->h + row * wide, rows * wide);
}
States states_file(long texts, const long *len, long width, const char *folder)
{
    States s = {.texts = texts, .start = malloc((texts + 1) * sizeof(long)), .len = malloc((texts + 1) * sizeof(long))};
    for (long i = 0; i < texts; i++) s.start[i] = s.rows, s.len[i] = len[i], s.rows += len[i];
    const size_t bytes = (size_t)s.rows * width * sizeof(float);
    char *name = malloc(strlen(folder) + 32);
    sprintf(name, "%s/states_XXXXXX", folder);
    const int f = mkstemp(name);
    if (f < 0 || unlink(name) || posix_fallocate(f, 0, bytes)) { fprintf(stderr, "no room for %.1f GB of states in %s\n", bytes * 1e-9, folder); exit(1); }
    s.h = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    if (s.h == MAP_FAILED) { perror(name); exit(1); }
    close(f), free(name);
    return s;
}
void embed(const Model *m, States *s, long text, const int *ids, const long *rows)
{
    const Tensor *e = model_tensor(m, "model.embed_tokens.weight");
    const long n = s->len[text], H = m->width;
    float *x = malloc(n * H * sizeof *x);
    for (long r = 0; r < n; r++) tensor_read(e, ids[rows ? rows[r] : r] * H, H, x + r * H);
    if (m->lift != 1) for (long i = 0; i < n * H; i++) x[i] *= m->lift;
    states_in(s, s->start[text], x, n, H);
    free(x);
}
long next_batch(const Block *b, const Tape *t, const States *s, long i, long *start, Batch *n)
{
    double squares = 0;
    long k = i;
    n->rows = 0;
    for (; k < s->texts; k++) {
        const double q = (double)s->len[k] * s->len[k];
        if (n->rows + s->len[k] > t->rows || attention_room(b->heads, squares + q) > t->weights) break;
        start[k - i] = n->rows, n->rows += s->len[k], squares += q;
    }
    if (k == i) { fprintf(stderr, "a text of %ld tokens is longer than its room\n", s->len[i]); exit(1); }
    n->texts = k - i, n->start = start, n->len = s->len + i;
    return n->texts;
}
static int quick;
void climb_quickly(int on) { quick = on; }
void climb(const Block *b, Tape *t, States *s)
{
    const long H = b->width;
    fast(quick);
    long *start = malloc((s->texts + 1) * sizeof *start);
    const int *label = t->label;
    Batch n;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(b, t, s, i, start, &n);
        states_out(s, s->start[i], t->x, n.rows, H);
        t->label = label ? label + s->start[i] : NULL;
        forward(b, t, &n);
        states_in(s, s->start[i], t->y, n.rows, H);
    }
    fast(0);
    t->label = label;
    free(start);
}
/* t->sk becomes the weights of the rows of a batch as inputs of Q, K and V; t->sb has their weights as outputs */
static void add_readers(const Block *b, Tape *t, const Batch *n)
{
    move(t->sk, t->sb, n->rows), read_by(t->sk, t->p, t->sb, n->texts, n->start, n->len, b->heads, b->d);
}
void uses(const Block *b, Tape *t, const States *s, const float *w, float *const used[4])
{
    const long H = b->width;
    long *start = malloc((s->texts + 1) * sizeof *start);
    Batch n;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(b, t, s, i, start, &n);
        states_out(s, s->start[i], t->x, n.rows, H);
        forward(b, t, &n);
        move(t->sb, w + s->start[i], n.rows);
        add_readers(b, t, &n);
        squares(used[0], t->a, t->sk, NULL, n.rows, H), squares(used[1], t->z, t->sb, NULL, n.rows, b->heads * b->d);
        if (b->experts) squares(used[2], t->bx, t->sb, t->from, n.rows * b->active, H), squares(used[3], t->m, t->sb, t->from, n.rows * b->active, b->units);
        else squares(used[2], t->b, t->sb, NULL, n.rows, H), squares(used[3], t->m, t->sb, NULL, n.rows, b->units);
    }
    finish(), free(start);
}
void grams(const Block *b, Tape *t, const States *s, const States *y, const float *w, float *const used[4], float *const gram[4], float *lack)
{
    const long H = b->width;
    long *start = malloc((s->texts + 1) * sizeof *start);
    float *root = ram(t->rows);
    Batch n;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(b, t, s, i, start, &n);
        const long from = s->start[i];
        states_out(s, from, t->x, n.rows, H);
        fast(quick);                                    /* also for the sums: with so many rows the rounding of single factors averages out, far below the ridge that is added to them */
        if (gram[3] || lack) forward(b, t, &n);
        else forward_to_mlp(b, t, &n);                  /* the last matrix's inputs are not asked for */
        struct { float *x; long n; } in[4] = {{t->a, H}, {t->z, b->heads * b->d}, {t->b, H}, {t->m, b->units}};
        move(t->sb, w + from, n.rows);
        if (gram[0]) add_readers(b, t, &n), move(root, t->sk, n.rows), finish();
        for (int k = 0; k < 4 && used; k++) if (gram[k]) squares(used[k], in[k].x, k ? t->sb : t->sk, NULL, n.rows, in[k].n);
        if (gram[0]) { for (long r = 0; r < n.rows; r++) root[r] = sqrtf(root[r]); move(t->sk, root, n.rows), finish(); }
        for (long r = 0; r < n.rows; r++) root[r] = sqrtf(w[from + r]);
        move(t->sb, root, n.rows);
        for (int k = 0; k < 4; k++) {
            if (!gram[k]) continue;
            weigh(in[k].x, in[k].x, NULL, k ? t->sb : t->sk, n.rows, in[k].n);
            gemm(1, 0, in[k].n, in[k].n, n.rows, 1, in[k].x, in[k].n, in[k].x, in[k].n, 1, gram[k], in[k].n);
        }
        if (!lack) continue;
        states_out(y, from, t->x, n.rows, H), weigh(t->y, t->x, t->y, t->sb, n.rows, H);
        gemm(1, 0, b->units, H, n.rows, 1 / b->branch, t->m, b->units, t->y, H, 1, lack, H);
    }
    fast(0), finish(), drop(root), free(start);
}
void sizes(Tape *t, const States *a, const States *b, long H, float *out)       /* per row: mean square of a, or of a - b */
{
    for (long r = 0, n; r < a->rows; r += n) {
        n = a->rows - r < t->rows ? a->rows - r : t->rows;
        states_out(a, r, t->x, n, H);
        if (b) states_out(b, r, t->y, n, H);
        apart(t->sb, t->x, b ? t->y : NULL, n, H);
        move(out + r, t->sb, n);
    }
}
static int up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
float *importance(Tape *t, const States *y, long H) { return importance_of(t, y, H, NULL); }
float *importance_of(Tape *t, const States *y, long H, const char *aside)      /* every token counts by its error relative to its own size */
{
    float *w = malloc((y->rows + 1) * sizeof *w), *s = malloc((y->rows + 1) * sizeof *s);
    long n = 0;
    sizes(t, y, NULL, H, w);
    for (long r = 0; r < y->rows; r++) if (!aside || !aside[r]) s[n++] = w[r];
    qsort(s, n, sizeof *s, up);
    const float low = n ? fmaxf(1e-3f * s[(n - 1) / 2], 1e-12f) : 1;
    for (long r = 0; r < y->rows; r++) w[r] = 1 / fmaxf(w[r], low);
    free(s);
    return w;
}


/* ---------------------------------------------------------------- reading out
 * The scores of all tokens of the vocabulary are computed for a piece of the rows and a slice of the vocabulary at
 * a time, so neither the scores nor the matrix are ever whole on the card. */
void read_out(const Model *m, float *const *states, int sets, long rows, const int *next, int *const *choice, float *const *logp, float *apart)
{
    enum { PIECE = 1024, SLICE = 16384 };
    const long H = m->width, V = m->tokens;
    const Tensor *head = m->tied ? NULL : model_find(m, "lm_head.weight");
    if (!head) head = model_tensor(m, "model.embed_tokens.weight");
    if (!rows) return;
    float *w = ram(SLICE * H), *W = card(SLICE * H), *score = card(PIECE * (size_t)SLICE), *score2 = sets > 1 ? card(PIECE * (size_t)SLICE) : NULL;
    float *stat[2][3], *b = ram(rows);                  /* highest score, its place, and the sum of exp(score - highest) */
    tensor_read(model_tensor(m, "model.norm.weight"), 0, H, w), move(W, w, H);
    for (int s = 0; s < sets; s++) {
        rms_norm(states[s], NULL, states[s], W, rows, H, m->eps);
        for (int i = 0; i < 3; i++) stat[s][i] = card(rows);
        for (long r = 0; r < rows; r++) b[r] = -1e30f;
        move(stat[s][0], b, rows), zero(stat[s][1], rows), zero(stat[s][2], rows);
    }
    finish();
    float *kl = apart ? card(rows) : NULL;
    if (kl) zero(kl, rows);
    for (int pass = 0; pass < (kl ? 2 : 1); pass++)
        for (long v = 0; v < V; v += SLICE) {
            const long k = V - v < SLICE ? V - v : SLICE;
            tensor_read(head, v * H, k * H, w), move(W, w, k * H);
            for (long r = 0; r < rows; r += PIECE) {
                const long n = rows - r < PIECE ? rows - r : PIECE;
                for (int s = 0; s < sets; s++) {
                    float *to = s ? score2 : score;
                    gemm(0, 1, n, k, H, 1 / m->cool, states[s] + r * H, H, W, H, 0, to, k);
                    if (!pass) tally(stat[s][0] + r, stat[s][1] + r, stat[s][2] + r, to, n, k, v);
                }
                if (pass) diverge(kl + r, score, stat[0][0] + r, stat[0][2] + r, score2, stat[1][0] + r, stat[1][2] + r, n, k);
            }
        }
    for (int s = 0; s < sets; s++) {
        move(b, stat[s][1], rows), finish();
        for (long r = 0; r < rows; r++) choice[s][r] = b[r];
    }
    for (int s = 0; next && s < sets; s++) {
        float *t = ram(PIECE * H), *place = card(PIECE), *hp = ram(PIECE), *high = ram(rows), *sum = ram(rows);
        for (long r = 0; r < PIECE; r++) hp[r] = r;
        move(place, hp, PIECE), move(high, stat[s][0], rows), move(sum, stat[s][2], rows), finish();
        for (long r = 0; r < rows; r += PIECE) {
            const long n = rows - r < PIECE ? rows - r : PIECE;
            for (long i = 0; i < n; i++) tensor_read(head, next[r + i] * H, H, t + i * H);
            move(W, t, n * H);
            agree(score, W, states[s] + r * H, place, n, 1, H);
            move(b + r, score, n), finish();
            for (long i = r; i < r + n; i++) logp[s][i] = b[i] / m->cool - high[i] - logf(sum[i]);
        }
        drop(t), drop(place), drop(hp), drop(high), drop(sum);
    }
    if (kl) move(apart, kl, rows);
    for (int s = 0; s < sets; s++) for (int i = 0; i < 3; i++) drop(stat[s][i]);
    drop(w), drop(W), drop(score), drop(score2), drop(b), drop(kl);
}

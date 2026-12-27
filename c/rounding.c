/* Weights with few digits. See rounding.h. */
#include "rounding.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "equation.h"
#include "ops.h"

enum { G = 32 };                        /* so many weights share a scale */
#define TEXT(x) #x
#define SUM(s) _Pragma(TEXT(omp simd reduction(+ : s)))
const int INPUT[SEVEN] = {0, 0, 0, 1, 2, 2, 3};

/* A group: whole numbers q from 0 to 2^bits - 1 and a scale, x = (q - half) scale. With `use` 19 scales are tried, and the one
 * with the smallest error counts, where every weight's error is multiplied by its column's use. */
static float round_group(const float *x, const float *use, int n, int bits, unsigned char *q)
{
    const int half = 1 << (bits - 1), top = 2 * half - 1;
    float far = 0, most = 0;
    for (int j = 0; j < n; j++) if (fabsf(x[j]) > far) far = fabsf(x[j]), most = x[j];
    if (!far) { memset(q, half, n); return 0; }
    float best = -1, pick = -half / most, scale = most / -half;
    for (int s = use ? -9 : 0; s <= (use ? 9 : 0) && use; s++) {
        const float id = -(half + 0.1f * s) / most;
        float xq = 0, qq = 0;
        for (int j = 0; j < n; j++) {
            float k = floorf(x[j] * id + 0.5f);
            k = k < -half ? -half : k > half - 1 ? half - 1 : k;
            xq += use[j] * x[j] * k, qq += use[j] * k * k;
        }
        if (qq > 0 && xq * xq > best * qq) best = xq * xq / qq, pick = id, scale = xq / qq;
    }
    for (int j = 0; j < n; j++) {
        const int k = (int)floorf(x[j] * pick + (half + 0.5f));
        q[j] = k < 0 ? 0 : k > top ? top : k;
    }
    return (float)(_Float16)scale;
}

/* The error e of a row costs |e L|^2, where L L' is the inputs' x'x. In column j of e L only the errors from j on have a part, so
 * the last column can be settled first. p is what the later groups bring into this one's columns, l[j][k] = L[k][j]. Each weight
 * goes to the number that comes closest to undoing the sum so far. Gives the scale; e becomes the errors of this group. */
static float round_after(const float *x, const float *p, float l[G][G], int bits, unsigned char *q, float *e)
{
    const int half = 1 << (bits - 1);
    float far = 0, most = 0, best = INFINITY, scale = 0;
    for (int j = G - 1; j >= 0; j--) {                  /* where the group would go if it did not have to be rounded */
        float s = p[j];
        SUM(s) for (int k = j + 1; k < G; k++) s += e[k] * l[j][k];
        e[j] = -s / l[j][j];
        if (fabsf(x[j] - e[j]) > far) most = x[j] - e[j], far = fabsf(most);
    }
    memset(q, half, G), memcpy(e, x, G * sizeof *e);
    for (int i = -9; i <= 9 && far > 0; i++) {
        const float step = (float)(_Float16)(-most / (half + 0.1f * i));
        float cost = 0, now[G];
        unsigned char n[G];
        for (int j = G - 1; j >= 0 && step && cost < best; j--) {
            float s = p[j];
            SUM(s) for (int k = j + 1; k < G; k++) s += now[k] * l[j][k];
            float to = floorf((x[j] + s / l[j][j]) / step + 0.5f);
            to = to < -half ? -half : to > half - 1 ? half - 1 : to;
            n[j] = to + half, now[j] = x[j] - to * step;
            s += now[j] * l[j][j], cost += s * s;
        }
        if (step && cost < best) best = cost, scale = step, memcpy(q, n, G), memcpy(e, now, sizeof now);
    }
    return scale;
}
static void write_group(float *w, const unsigned char *q, float scale, int n, int bits, unsigned *code, _Float16 *step)
{
    for (int j = 0; j < n; j++) w[j] = (q[j] - (1 << (bits - 1))) * scale;
    if (!code) return;
    *step = scale;
    for (int k = 0; k < 4; k++) {
        code[k] = 0;
        for (int j = 0; j < 8; j++) code[k] |= (unsigned)q[8 * k + j] << 4 * j;
    }
}
void round_matrix(float *w, long rows, long n, int bits, const float *use, const float *L, const float *near, unsigned *code, _Float16 *step)
{
    round_in_order(w, rows, n, bits, use, L, near, NULL, code, step);
}
void round_in_order(float *w, long rows, long n, int bits, const float *use, const float *L, const float *near, const int *order, unsigned *code, _Float16 *step)
{
    if (!L) {
#pragma omp parallel for schedule(static)
        for (long r = 0; r < rows; r++)
            for (long i = 0; i < n; i += G) {
                unsigned char q[G];
                const long g = (r * n + i) / G;
                const int k = n - i < G ? n - i : G;
                const float s = round_group(w + r * n + i, use ? use + i : NULL, k, bits, q);
                write_group(w + r * n + i, q, s, k, bits, code ? code + 4 * g : NULL, step ? step + g : NULL);
            }
        return;
    }
    /* On a card everything stays there until all groups are done. A processor takes the groups one by one in the rest of the loop. */
    const size_t all = (size_t)rows * n;
    float *E = card(all), *P = card(G * rows), *p = ram(G * rows), *e = ram(G * rows), *factor = ram(n * G), *W = card(all), *l_there = card(n * G), *C = code ? card(all / 8) : NULL, *S = card(all / 64 + 1);
    for (long a = 0; a < n; a += G) {
        const long block = a / CHOLESKY_BLOCK * CHOLESKY_BLOCK, wide = n - block < CHOLESKY_BLOCK ? n - block : CHOLESKY_BLOCK;
        for (long j = 0; j < G; j++) for (long k = 0; k < G; k++) factor[(a + j) * G + k] = k < j ? 0 : near[block * CHOLESKY_BLOCK + (a - block + k) * wide + a - block + j];
    }
    move(W, w, all), move(l_there, factor, n * G);
    int there = 0;
    for (long a = n - G; a >= 0; a -= G) {
        const long at = order ? order[a / G] * G : a;   /* the group's place in the matrix; a is its place in L */
        const long later = n - a - G;
        if (later) gemm(1, 0, G, rows, later, 1, L + (a + G) * n + a, n, E + (a + G) * rows, rows, 0, P, rows);
        else zero(P, G * rows);
        if ((there = round_columns(W, E + a * rows, P, l_there + a * G, rows, n, at, bits, C, S))) continue;
        move(p, P, G * rows), finish();
        float l[G][G];
        memcpy(l, factor + a * G, sizeof l);
#pragma omp parallel for schedule(static)
        for (long r = 0; r < rows; r++) {
            unsigned char q[G];
            float before[G], err[G];
            for (int j = 0; j < G; j++) before[j] = p[j * rows + r];
            const long g = (r * n + at) / G;
            const float s = round_after(w + r * n + at, before, l, bits, q, err);
            write_group(w + r * n + at, q, s, G, bits, code ? code + 4 * g : NULL, step ? step + g : NULL);
            for (int j = 0; j < G; j++) e[j * rows + r] = err[j];
        }
        move(E + a * rows, e, G * rows), finish();
    }
    if (there) {
        move(w, W, all);
        if (code) move((float *)code, C, all / 8);
        if (step) move((float *)step, S, all / 64);
        finish();
    }
    drop(E), drop(P), drop(p), drop(e), drop(factor), drop(W), drop(l_there), drop(C), drop(S);
}

static void check_packing(const Matrix *m)
{
    if (m->in % G || m->in * m->out % 64) { fprintf(stderr, "a matrix with rows of %ld weights cannot be packed\n", m->in); exit(1); }
}
void block_pack(Block *b, float *buffer, float *room, FILE *from, float *visit)
{
    for (int i = 0; i < SEVEN; i++) {
        Matrix *m = &b->m[i];
        const long one = m->in * m->out, n = b->experts && i >= GATE ? b->experts : 1;
        check_packing(m);
        if (visit && n > 1) { fprintf(stderr, "experts cannot wait in main memory yet\n"); exit(1); }
        m->code = (visit ? ram : card)(n * one / 8), m->step = (visit ? ram : card)(n * one / 64), m->room = room, m->visit = visit;
        float *code = ram(one / 8), *step = ram(one / 64);
        for (long e = 0; e < n; e++) {
            if (!from) move(buffer, m->W + e * one, one), finish(), round_matrix(buffer, m->out, m->in, 4, NULL, NULL, NULL, (unsigned *)code, (_Float16 *)step);
            else if (fread(code, 4, one / 8, from) != (size_t)one / 8 || fread(step, 4, one / 64, from) != (size_t)one / 64) { fprintf(stderr, "the packed file is too short for this model\n"); exit(1); }
            move(m->code + e * one / 8, code, one / 8), move(m->step + e * one / 64, step, one / 64), finish();
        }
        drop(code), drop(step), drop(m->W), m->W = NULL;
    }
}
void block_unpack(Block *b, FILE *from)
{
    for (int i = 0; i < SEVEN; i++) {
        const long one = b->m[i].in * b->m[i].out;
        float *code = ram(one / 8), *step = ram(one / 64), *c = card(one / 8), *s = card(one / 64);
        for (long e = 0; e < (b->experts && i >= GATE ? b->experts : 1); e++) {
            if (fread(code, 4, one / 8, from) != (size_t)one / 8 || fread(step, 4, one / 64, from) != (size_t)one / 64) { fprintf(stderr, "the packed file is too short\n"); exit(1); }
            move(c, code, one / 8), move(s, step, one / 64), unpack(b->m[i].W + e * one, c, s, one / G), finish();
        }
        drop(code), drop(step), drop(c), drop(s);
    }
}
/* The factor of x'x + ridge, whose own numbers are in `copy` too. If digits are lost the ridge grows; beyond the mean of the
 * diagonal we give up. */
static int factor_of(float *L, const float *copy, float *inverse, float *near, long n, double ridge, double mean)
{
    while (ridge > 0 && !cholesky(L, inverse, near, n, ridge)) {
        if (!(ridge <= mean)) return 0;
        move(L, copy, n * n), ridge *= 5;
    }
    return ridge > 0;
}
/* What a group of columns gets wrong can only be made up for by the groups that follow. So the group with the largest input comes first, which is the last place
 * of the factor. That matters if a single input is huge, as the first word's is in many models. */
void order_groups(int *order, const float *d, long n)
{
    float *most = malloc(n / G * sizeof *most);
    for (long g = 0; g < n / G; g++) {
        most[g] = 0;
        for (long j = g * G; j < (g + 1) * G; j++) if (d[j] > most[g]) most[g] = d[j];
        long k = g;
        for (; k > 0 && most[order[k - 1]] > most[g]; k--) order[k] = order[k - 1];
        order[k] = g;
    }
    free(most);
}
/* The sums x'x in that order, from the card to main memory. They come in rows of 32, for a second copy of all of them would be too large. */
void sums_in_order(float *to, const float *sums, const int *order, long n)
{
    float *rows = ram(G * n);
    for (long i = 0; i < n / G; i++) {
        move(rows, sums + (size_t)order[i] * G * n, G * n), finish();
#pragma omp parallel for schedule(static)
        for (long r = 0; r < G; r++) for (long g = 0; g < n / G; g++) memcpy(to + ((size_t)i * G + r) * n + g * G, rows + r * n + order[g] * G, G * sizeof *to);
    }
    drop(rows);
}
double block_round(Block *b, int bits, float *room, Care *care, int first, int last, FILE *to)
{
    double cut = 0, all = 0;
    for (int i = first; i <= last; i++) {
        const long in = b->m[i].in, out = b->m[i].out, one = in * out;
        const int kind = INPUT[i];
        float *use = NULL, *code = NULL, *step = NULL, *L = care ? care->gram[kind] : NULL, *near = NULL;
        if (to) check_packing(&b->m[i]), code = ram(one / 8), step = ram(one / 64);
        static float *kept[4], *turned[4];              /* the factors' diagonal blocks (in main memory), and their inverses (on the card) */
        static int *order[4];                           /* of the groups of columns in the factors */
        float *fit = NULL;
        if (L) {
            if (!care->factored[kind]) {
                double mean = 0;                        /* of the diagonal of x'x */
                float *d = malloc(in * sizeof *d), *copy = malloc((size_t)in * in * sizeof *copy);
                move(copy, L, in * in), finish();
                for (long j = 0; j < in; j++) d[j] = copy[j * in + j], mean += d[j] / in;
                drop(kept[kind]), drop(turned[kind]), kept[kind] = ram(in * CHOLESKY_BLOCK), turned[kind] = card(in * CHOLESKY_BLOCK);
                if (i == DOWN && care->lack && factor_of(L, copy, turned[kind], kept[kind], in, care->ridge * mean, mean)) {       /* (x'x + ridge) D = x' lack */
                    fit = ram(one);
                    cholesky_solve(L, turned[kind], care->lack, in, out), move(fit, care->lack, one);
                }
                if (i == DOWN && care->lack) move(L, copy, in * in), finish();      /* the sums again, in the place of their factor or of what a failed one left */
                order[kind] = realloc(order[kind], in / G * sizeof(int)), order_groups(order[kind], d, in);
                sums_in_order(copy, L, order[kind], in), move(L, copy, in * in), finish(), free(d);
                care->factored[kind] = factor_of(L, copy, turned[kind], kept[kind], in, care->damp * mean, mean) ? 1 : -1;
                free(copy);
            }
            near = kept[kind];
            if (care->factored[kind] < 0) L = NULL;
        }
        if (care && !L) {                               /* a column that is hardly used still counts a little */
            use = ram(in), move(use, care->used[kind], in), finish();
            double mean = 0;
            for (long j = 0; j < in; j++) mean += use[j] / in;
            for (long j = 0; j < in; j++) use[j] = mean > 0 ? use[j] / mean + 0.01f : 1;
        }
        for (long e = 0; e < (b->experts && i >= GATE ? b->experts : 1); e++) {
            float *W = b->m[i].W + e * one, *was = ram(one);
            move(room, W, one), finish();
            if (fit) {
#pragma omp parallel for schedule(static)
                for (long o = 0; o < out; o++) for (long j = 0; j < in; j++) room[o * in + j] += fit[j * out + o];
            }
            memcpy(was, room, one * sizeof *was);
            round_in_order(room, out, in, bits, use, L, near, L ? order[kind] : NULL, (unsigned *)code, (_Float16 *)step);
            if (to && (fwrite(code, 4, one / 8, to) != (size_t)one / 8 || fwrite(step, 4, one / 64, to) != (size_t)one / 64)) { fprintf(stderr, "the disk is full\n"); exit(1); }
#pragma omp parallel for schedule(static) reduction(+ : cut, all)
            for (long j = 0; j < one; j++) cut += (double)(room[j] - was[j]) * (room[j] - was[j]), all += (double)was[j] * was[j];
            move(W, room, one), finish(), drop(was);
        }
        drop(use), drop(code), drop(step), drop(fit);
    }
    return all > 0 ? cut / all : 0;
}

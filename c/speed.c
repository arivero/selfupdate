/* How fast is a training step on this machine? One block with random weights in the shape of a known model, 24 texts, 3,160 tokens, adapters of rank 64.
 *
 * usage: speed [SHAPE [SECONDS]]        SHAPE: 135M (SmolLM2), 0.6B, 1.7B, 4B, 14B or 32B (Qwen3); SECONDS for each number, 2 if not given
 *
 * On a processor it goes from one thread to all of them. Under load many processors lower their clock after some seconds: then only long measurements tell
 * what a real run gets. On a card it shows the three kinds of products. */
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ops.h"
#include "quick.h"

enum { TEXTS = 24, RANK = 64 };
static const struct { const char *name; long H, M, heads, groups, d; int norm; } SHAPE[] = {{"135M", 576, 1536, 9, 3, 64, 0}, {"0.6B", 1024, 3072, 16, 8, 128, 1}, {"1.7B", 2048, 6144, 16, 8, 128, 1},
    {"4B", 2560, 9728, 32, 8, 128, 1}, {"14B", 5120, 17408, 40, 8, 128, 1}, {"32B", 5120, 25600, 64, 8, 128, 1}};
static const long LEN[TEXTS] = {131, 160, 185, 137, 172, 148, 146, 149, 86, 130, 126, 163, 96, 75, 77, 154, 128, 128, 128, 128, 128, 128, 128, 128};   /* those of a real lesson */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* n random numbers between -s and s that bfloat16 can hold, as in published weights */
static float *dice(size_t n, float s)
{
    float *r = ram(n), *c = card(n);
    unsigned long x = 88172645463325252ul + n;
    for (size_t i = 0; i < n; i++) {
        union { float f; unsigned u; } v;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17, v.f = s * ((x >> 40) / 8388608.f - 1), v.u &= 0xffff0000u, r[i] = v.f;
    }
    zero(c, n), move(c, r, n), finish(), drop(r);
    return c;
}
/* seconds for a step: the mean over at least `seconds` */
static double step(Quick *q, Block *b, Tape *t, const Batch *n, const float *const *x, const float *const *y, const float *const *known, const float *c, double seconds)
{
    double at = 0;
    long many = -1;
    for (; many < 1 || now() - at < seconds; many++) {
        if (!many) finish(), at = now();                        /* the first step warms up */
        if (q) quick_step(q, n, x, y, known, c, NULL, NULL), quick_adam(q, 0, 1);
        else {
            for (long i = 0; i < n->texts; i++) move(t->x + n->start[i] * b->width, x[i], n->len[i] * b->width), move(t->target + n->start[i] * b->width, y[i], n->len[i] * b->width);
            move(t->c, c, n->rows), forward(b, t, n), miss(t->dy, t->err, t->y, t->target, t->c, n->rows, b->width), backward(b, t, n), adam(b->par, b->mean, b->square, b->grad, b->pars, 0, 1);
        }
    }
    finish();
    return (now() - at) / many;
}

int main(int argc, char **argv)
{
    unsigned s = 0;
    const double seconds = argc > 2 ? atof(argv[2]) : 2;
    while (argc > 1 && s < sizeof SHAPE / sizeof *SHAPE && strcmp(SHAPE[s].name, argv[1])) s++;
    if (s == sizeof SHAPE / sizeof *SHAPE) { fprintf(stderr, "usage: speed [135M|0.6B|1.7B|4B|14B|32B [SECONDS]]\n"); return 2; }
    Block b = {.width = SHAPE[s].H, .units = SHAPE[s].M, .heads = SHAPE[s].heads, .groups = SHAPE[s].groups, .d = SHAPE[s].d, .eps = 1e-6f, .focus = 1 / sqrtf(SHAPE[s].d), .branch = 1};
    const long H = b.width, M = b.units, hd = b.heads * b.d, gd = b.groups * b.d, in[SEVEN] = {H, H, H, hd, H, H, M}, out[SEVEN] = {hd, gd, gd, H, M, M, H};
    double weights = 0;
    b.norm1 = dice(H, 1), b.norm2 = dice(H, 1);
    if (SHAPE[s].norm) b.normq = dice(b.d, 1), b.normk = dice(b.d, 1);
    for (int i = 0; i < SEVEN; i++) b.m[i].in = in[i], b.m[i].out = out[i], b.m[i].W = dice(in[i] * out[i], 1 / sqrtf(in[i])), weights += (i < O ? 1 : 2) * (double)in[i] * out[i];
    adapters_new(&b, RANK, 0, 2, 127);
    float *a = dice(b.pars, 0.02f);
    move(b.par, a, b.pars), drop(a);

    long start[TEXTS], len[TEXTS], rows = 0;
    for (int i = 0; i < TEXTS; i++) len[i] = LEN[i], start[i] = rows, rows += len[i];
    const Batch n = {TEXTS, rows, start, len};
    Tape *t = tape_new(&b, rows, attention_size(&b, &n), 256, 1e6, 1);
    float *x = dice(rows * H, 1), *y = dice(rows * H, 1), *c = ram(rows);
    const float *xs[TEXTS], *ys[TEXTS], *ks[TEXTS];
    for (long r = 0; r < rows; r++) c[r] = 1.f / rows;
    for (int i = 0; i < TEXTS; i++) xs[i] = x + start[i] * H, ys[i] = y + start[i] * H;
    printf("%s, a block of %s: %ld tokens in a step, %.2f billion multiplications with the weights by the book\n", ops_name(), SHAPE[s].name, rows, rows * weights * 1e-9);
    printf("%-34s %14s %14s\n", "", "by the book", "quick step");
    int threads = 1, most = 1;
#ifdef _OPENMP
    most = omp_get_max_threads();
#endif
    const int processor = !quick_can(&b, BRIEF);
    for (int k = 0; k < 3 || processor; k++) {
        const int way = processor ? EXACT : k;
        char what[64];
        if (processor) snprintf(what, sizeof what, "%d thread%s", threads, threads > 1 ? "s" : "");
        else snprintf(what, sizeof what, "%s", k == EXACT ? "32 bits" : k == TF32 ? "TF32" : "bfloat16");
#ifdef _OPENMP
        if (processor) omp_set_num_threads(threads);
#endif
        fast(way != EXACT);
        if (way == BRIEF) block_brief(&b, t);
        const double book = step(NULL, &b, t, &n, xs, ys, NULL, c, seconds);
        if (way == BRIEF) block_full(&b);
        Quick *q = quick_new(&b, t, way, t->rows, t->weights);
        float *known = card(quick_known_size(q, rows));
        quick_know(q, known, x, rows);
        for (int i = 0; i < TEXTS; i++) ks[i] = quick_known_of(q, known, start[i]);
        const double quick = step(q, &b, t, &n, xs, ys, ks, c, seconds);
        printf("%-34s %11.1f ms %11.1f ms\n", what, 1e3 * book, 1e3 * quick), fflush(stdout);
        quick_drop(q), drop(known);
        if (processor && threads == most) break;
        threads = 2 * threads < most ? 2 * threads : most;
    }
    return 0;
}

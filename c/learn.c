/* A memory that grows while the model talks. See learn.h. */
#include "learn.h"

#include <ctype.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "equation.h"
#include "load.h"
#include "ops.h"
#include "states.h"

enum { WINDOW = 128, LONGEST = 1024, TOKENS = 3500, ONE = 256, LATER = 4 };      /* ONE: so many rows of Y remain of one fact; its tokens are more, but most of them say the same. LATER: so many facts may come before all of Y is squeezed again */
/* a fact with its questions: the tokens of the student's texts and of the teacher's, which has `more` tokens after the first `head` */
typedef struct { long n, head, more, common, *len, *begin; int **student, **teacher; char *fact, **question; double weight; } Told;      /* question i counts from begin[i] on: before that it is like all others of this fact, or like one of another fact */
/* P = V'R'R V + all (1 - V'V) - Y'Y, a matrix of M x M. The first part holds V, orthonormal rows: the directions that ordinary text uses most. R'R is the inverse of its sums there, and in all other
 * directions `all` stands for it. The other parts are the rows of Y, from what was told. */
typedef struct { float *Y; long rows; } Part;
typedef struct { long M; Part *part; int parts; float *R; double all; } Guard;
/* A block has two halves, and one matrix of each can change: the one through which the attention gives its result, and the last one of the MLP. The student's state behind each half shall become the
 * teacher's. So each half has a guard and an equation of its own, and the MLP's equation begins with what the attention's has achieved. */
enum { ATTENTION, MLP, HALVES };
typedef struct {
    int at;                             /* the matrix: O or DOWN */
    int learns;
    long M, protect;                    /* so many numbers enter it; so many rows has a guard's first part */
    Guard *guard;                       /* one for each block: on the card, or in main memory with room for one part */
    long *held;                         /* the rows of E and F that each block uses */
    float **E, **F;                     /* the changes E'F, F with orthonormal rows */
} Half;
struct Learner {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    Half half[HALVES];
    float *room, *corner, *mid;         /* room for one part of a guard, and for one R, if they wait in main memory */
    long rows, few;                     /* so many tokens pass through a block together, and stand in one equation; the rows of E and F */
    double weight, heavy, hold, focus;
    int **text;                         /* what shall stay as it is: pieces of ordinary text, then requests with the model's own answers, or with a lesson that it was taught */
    long texts, *len, *skip;            /* the first `skip` tokens are the same in all requests of a file and do not count; */
    double *counts;                     /* so much does each of the others count */
    long facts, kept;                   /* the first `kept` of them are no facts but texts that the model shall go on saying as it does without the memory */
    Told *told;
    int **stay;                         /* texts on which the change of every block is zero, so that the model goes through them exactly as without it */
    long stays, *stay_len, *stay_skip, still;       /* the first `skip` tokens are like those of an earlier one; `still` tokens are left in all */
};

/* LEARN_CLOCK=1: where the time of a nap goes. It waits for the card at every step, so the whole takes a little longer. */
enum { STAGES = 12 };
static struct { int on; double at, sum[STAGES]; const char *name[STAGES]; } watch;
static void stage(int i, const char *name)
{
    if (!watch.on) return;
    finish();
    const double now = omp_get_wtime();
    if (i >= 0) watch.sum[i] += now - watch.at, watch.name[i] = name;
    watch.at = now;
}
static void tell_times(const char *whose)
{
    if (!watch.on) return;
    fprintf(stderr, "%s seconds:", whose);
    for (int i = 0; i < STAGES; i++) if (watch.name[i]) fprintf(stderr, " %s %.1f,", watch.name[i], watch.sum[i]), watch.sum[i] = 0, watch.name[i] = NULL;
    fputc('\n', stderr);
}
static void fail(const char *s, const char *of) { fprintf(stderr, s, of), fputc('\n', stderr), exit(1); }
static int learns(const Learner *l, int a) { return l->half[a].learns; }
void learner_focus(Learner *l, double power) { l->focus = power; }
void learner_on(Learner *l, int on)
{
    for (int a = 0; a < HALVES; a++) for (long L = 0; learns(l, a) && L < l->m->blocks; L++) l->b[L].m[l->half[a].at].few = on ? l->half[a].held[L] : 0;
}

/* ---------------------------------------------------------------- many rows by a few
 * The best few directions of a matrix are found by multiplying a few random rows with it again and again. */
static unsigned long chance;            /* begins anew with every equation, so that a nap depends on the facts only and not on what was told before */
static float *by_chance(size_t n)
{
    float *h = ram(n), *there = card(n);
    for (size_t i = 0; i < n; i++) chance = chance * 6364136223846793005u + 1442695040888963407u, h[i] = (float)(chance >> 40) * 0x1p-24f - 0.5f;
    move(there, h, n), finish(), drop(h);
    return there;
}
static void identity(float *to, long n)
{
    float *h = ram(n * n);
    for (long i = 0; i < n * n; i++) h[i] = i % (n + 1) == 0;
    move(to, h, n * n), finish(), drop(h);
}
/* The rows of V (r x n) become orthonormal, after three turns: in the first the weakest ones still get lost in rounding. On the way one turn is enough. */
static void orthonormal(float *V, long r, long n, int turns)
{
    float *S = card(r * r), *inverse = card(r * CHOLESKY_BLOCK);
    for (int turn = 0; turn < turns; turn++) {
        const double all = inner(V, V, r * n);
        if (!(all > 0)) break;                          /* nothing there */
        double ridge = turn ? 1e-7 : 3e-7 * all;
        for (int fine = 0; !fine; ridge *= 10) {
            if (!(ridge <= all)) fail("the directions of the memory%s cannot be told apart", "");
            gemm(0, 1, r, r, n, 1, V, n, V, n, 0, S, r), fine = cholesky(S, inverse, NULL, r, ridge);
        }
        cholesky_half(S, inverse, V, r, n);
    }
    drop(S), drop(inverse);
}
/* the r orthonormal rows F that catch most of the symmetric n x n matrix S */
static float *largest_of(const float *S, long n, long r)
{
    enum { TURNS = 4 };
    float *F, *E;
    if (r == n) return F = card(n * n), identity(F, n), F;
    F = by_chance(r * n), E = card(r * n);
    for (int turn = 0; turn < TURNS; turn++) {
        gemm(0, 0, r, n, n, 1, F, n, S, n, 0, E, n), orthonormal(E, r, n, turn == TURNS - 1 ? 3 : 1);
        float *swap = E;
        E = F, F = swap;
    }
    drop(E);
    return F;
}

/* ---------------------------------------------------------------- what is protected */
static const float *at_hand(const Learner *l, const Guard *g, int i)
{
    const Part *p = &g->part[i];
    if (is_card(p->Y)) return p->Y;
    move(l->room, p->Y, p->rows * g->M);
    return l->room;
}
static void put(Learner *l, Guard *g, float *Y, long rows)              /* one more part, from an array on the card */
{
    const size_t n = rows * g->M;
    if (l->room) { float *h = ram(n); move(h, Y, n), finish(), drop(Y), Y = h; }
    g->part = realloc(g->part, (g->parts + 1) * sizeof *g->part), g->part[g->parts++] = (Part){Y, rows};
}
static void forget(Guard *g, int from) { while (g->parts > from) drop(g->part[--g->parts].Y); }
/* KP = K P and C = K P K' for n rows K; and R -= K Y'Z for the parts of Y from `from` on, if there are Z for them. What ordinary text uses most is up to a million times stronger than the rest, and P is as much smaller there. So the two are taken
 * apart, and what is added up is never a small difference of large numbers. */
static void through(const Learner *l, const Guard *g, const float *K, long n, float *KP, float *C, float *R_, const float *const *Z, int from)
{
    const long M = g->M, k = g->part[0].rows;
    float *a = card(n * k), *more = card(n * k);
    const float *Y = at_hand(l, g, 0), *R = g->R;
    move(KP, K, n * M), zero(a, n * k);
    for (int turn = 0; turn < 2; turn++) {              /* K = a V + the rest; twice, because once is not exact */
        gemm(0, 1, n, k, M, 1, KP, M, Y, M, 0, more, k), gemm(0, 0, n, M, k, -1, more, k, Y, M, 1, KP, M);
        add(a, more, n * k);
    }
    if (!is_card(R)) move(l->corner, R, k * k), R = l->corner;
    gemm(0, 1, n, n, M, g->all, KP, M, KP, M, 0, C, n);
    gemm(0, 1, n, k, k, 1, a, k, R, k, 0, more, k), gemm(0, 1, n, n, k, 1, more, k, more, k, 1, C, n);
    gemm(0, 0, n, k, k, 1, more, k, R, k, 0, a, k), gemm(0, 0, n, M, k, 1, a, k, Y, M, g->all, KP, M);
    drop(a), drop(more);
    for (int i = 1; i < g->parts; i++) {
        const long r = g->part[i].rows;
        float *T = card(n * r);
        Y = at_hand(l, g, i);
        gemm(0, 1, n, r, M, 1, K, M, Y, M, 0, T, r), gemm(0, 0, n, M, r, -1, T, r, Y, M, 1, KP, M), gemm(0, 1, n, n, r, -1, T, r, T, r, 1, C, n);
        if (R_ && i >= from) { const long H = l->m->width; const float *z = Z[i - from]; if (!is_card(z)) move(l->room, z, r * H), z = l->room; gemm(0, 0, n, H, r, -1, T, r, z, H, 1, R_, H); }
        drop(T);
    }
}
/* From now on these rows are protected, too, and each counts `hold` times: P -= P K' (1 / hold + K P K')^-1 K P */
static void protect(Learner *l, Guard *g, const float *KP, const float *C, long n, double hold)
{
    const long M = g->M;
    float *S = card(n * n), *inverse = card(n * CHOLESKY_BLOCK), *Y = card(n * M);
    move(S, C, n * n), move(Y, KP, n * M);
    if (!cholesky(S, inverse, NULL, n, 1 / hold)) fail("what was told cannot be protected%s", "");
    cholesky_half(S, inverse, Y, n, M);
    drop(S), drop(inverse), put(l, g, Y, n);
}
/* k orthonormal rows F that catch as much as they can of the symmetric matrix G, or without one of Y'Y in the parts from `from` on, and F times that matrix */
static float *strongest(const Learner *l, long M, const float *G, const Guard *g, int from, long k, float **times)
{
    float *E = card(k * M), *F;
    if (k == M) F = card(M * M), identity(F, M);
    else F = by_chance(k * M);
    for (int turn = k == M ? 2 : 0;; turn++) {
        if (G) gemm(0, 0, k, M, M, 1, F, M, G, M, 0, E, M);
        else zero(E, k * M);
        for (int i = from; !G && i < g->parts; i++) {
            const long r = g->part[i].rows;
            const float *Y = at_hand(l, g, i);
            float *T = card(k * r);
            gemm(0, 1, k, r, M, 1, F, M, Y, M, 0, T, r), gemm(0, 0, k, M, r, 1, T, r, Y, M, 1, E, M);
            drop(T);
        }
        if (turn == 2) break;
        orthonormal(E, k, M, turn == 1 ? 3 : 1);
        float *swap = E;
        E = F, F = swap;
    }
    *times = E;
    return F;
}
/* E = F G for a symmetric matrix G, and E F' = L L': E becomes L^-1 E, k rows with E'E nearly G where F has caught it, and nowhere more than G. */
static void standing_for(const float *F, float *E, long k, long M)
{
    float *T = card(k * k), *inverse = card(k * CHOLESKY_BLOCK);
    const double mean = inner(E, F, k * M) / k;
    double ridge = 1e-6 * mean;
    for (int fine = 0; !fine; ridge *= 10) {
        if (!(mean > 0) || !(ridge <= mean)) fail("what was told cannot be put together%s", "");
        gemm(0, 1, k, k, M, 1, E, M, F, M, 0, T, k), fine = cholesky(T, inverse, NULL, k, ridge);
    }
    cholesky_half(T, inverse, E, k, M), drop(T), drop(inverse);
}
static long rows_from(const Guard *g, int from)
{
    long n = 0;
    for (int i = from; i < g->parts; i++) n += g->part[i].rows;
    return n;
}
/* The parts of Y from `from` on get at most k rows together. If they have more, the best so many take their place. */
static void squeeze(Learner *l, Guard *g, int from, long k)
{
    const long M = g->M, n = rows_from(g, from);
    if (k > M) k = M;
    if (n <= k) return;
    float *E, *F = strongest(l, M, NULL, g, from, k, &E);
    standing_for(F, E, k, M), drop(F), forget(g, from), put(l, g, E, k);
}

/* ---------------------------------------------------------------- the beginning: ordinary text */
static int larger(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
/* mean squares of states become 1 / them, and none counts more than 1,000 times as much as the middle one */
static void against_size(float *size, long n)
{
    float *s = malloc((n + 1) * sizeof *s);
    memcpy(s, size, n * sizeof *s), qsort(s, n, sizeof *s, larger);
    const float low = n ? fmaxf(1e-3f * s[(n - 1) / 2], 1e-12f) : 1;
    for (long i = 0; i < n; i++) size[i] = 1 / fmaxf(size[i], low);
    free(s);
}
/* It goes through the untouched block L, and the sums of what enters the two matrices come to G. Every token counts against the size of its state behind the same half. Gives the mean diagonals. */
static void ordinary(const Learner *l, long L, States *keep, States *next, float *const G[HALVES], double mean[HALVES])
{
    const long H = l->m->width, rows = keep->rows;
    Tape *t = l->tape;
    Block plain = l->b[L];
    plain.m[O].few = plain.m[DOWN].few = 0;
    float *size[HALVES] = {ram(rows), ram(rows)}, *root = ram(t->rows);
    long *start = malloc((keep->texts + 1) * sizeof *start);
    Batch n;
    fast(1);
    for (long i = 0; i < keep->texts; i += n.texts) {
        next_batch(&plain, t, keep, i, start, &n);
        const long from = keep->start[i];
        move(t->x, keep->h + from * H, n.rows * H), forward(&plain, t, &n), move(next->h + from * H, t->y, n.rows * H);
        apart(t->sb, t->mid, NULL, n.rows, H), move(size[ATTENTION] + from, t->sb, n.rows), apart(t->sb, t->y, NULL, n.rows, H), move(size[MLP] + from, t->sb, n.rows);
    }
    finish();
    for (int a = 0; a < HALVES; a++) {
        against_size(size[a], rows), zero(G[a], l->half[a].M * l->half[a].M), mean[a] = 0;
        for (long i = 0; i < l->texts; i++) for (long r = 0; r < l->len[i]; r++) { float *w = &size[a][keep->start[i] + r]; *w = r < l->skip[i] ? 0 : sqrt(*w * l->counts[i]); }
    }
    for (long i = 0; i < keep->texts; i += n.texts) {
        next_batch(&plain, t, keep, i, start, &n);
        const long from = keep->start[i];
        move(t->x, keep->h + from * H, n.rows * H), forward(&plain, t, &n);
        for (int a = 0; a < HALVES; a++) {
            const long M = l->half[a].M;
            const float *in = a == ATTENTION ? t->z : t->m;
            finish(), memcpy(root, size[a] + from, n.rows * sizeof *root), move(t->sb, root, n.rows), weigh(t->u, in, NULL, t->sb, n.rows, M);
            gemm(1, 0, M, M, n.rows, 1, t->u, M, t->u, M, 1, G[a], M), mean[a] += inner(t->u, t->u, n.rows * M) / M;
        }
    }
    fast(0), finish(), drop(size[ATTENTION]), drop(size[MLP]), drop(root), free(start);
    const States swap = *keep;
    *keep = *next, *next = swap;
}
static void ordinary_states(const Learner *l, States *keep, States *next)
{
    *keep = states_new(l->texts, l->len, l->m->width, !l->room), *next = states_new(l->texts, l->len, l->m->width, !l->room);
    for (long i = 0; i < l->texts; i++) embed(l->m, keep, i, l->text[i], NULL);
}
static int *joined(const int *a, long na, const int *b, long nb)
{
    int *c = malloc((na + nb + 1) * sizeof *c);
    memcpy(c, a, na * sizeof *c), memcpy(c + na, b, nb * sizeof *c);
    return c;
}
/* the tokens of a question and its answer, as they follow the system's text */
static int *spoken(const Learner *l, const char *question, const char *answer, long *n)
{
    char *q = malloc(strlen(question) + 256);
    int *a, *b;
    const long nq = tokenizer_ids(l->t, q, sprintf(q, "%s%s%s", l->m->user, question, l->m->answer), &a), na = tokenizer_ids(l->t, answer, strlen(answer), &b);
    int *all = joined(a, nq, b, na);
    free(q), free(a), free(b), *n = nq + na;
    return all;
}
static void one_more(Learner *l, int *ids, long n)
{
    const size_t all = l->texts + 1;
    l->text = realloc(l->text, all * sizeof *l->text), l->len = realloc(l->len, all * sizeof *l->len), l->skip = realloc(l->skip, all * sizeof *l->skip), l->counts = realloc(l->counts, all * sizeof *l->counts);
    l->text[l->texts] = ids, l->len[l->texts] = n, l->skip[l->texts] = 0, l->counts[l->texts++] = 0;
}
/* pieces from end to end of the last 250,000 characters of a file, as in sweep */
static void plain_text(Learner *l, const char *name, long pieces)
{
    size_t bytes;
    char *s = file_read(name, &bytes), *from;
    if (!s) fail("cannot read %s", name);
    from = s + bytes;
    for (long c = 0; from > s && c < 250000; c += (*from & 0xc0) != 0x80) from--;
    char *text = model_chat(l->m, from);
    int *ids;
    const long n = tokenizer_ids(l->t, text, strlen(text), &ids) / WINDOW;
    if (n < pieces) fail("%s is too short", name);
    for (long k = 0; k < pieces; k++) one_more(l, joined(ids + k * n / pieces * WINDOW, WINDOW, NULL, 0), WINDOW);
    free(ids), free(text), free(s);
}
/* Texts from `first` on together count `times` as much as l->weight says. */
static void share(Learner *l, long first, long skip, double times)
{
    long rows = 0;
    for (long i = first; i < l->texts; i++) rows += l->len[i] - skip;
    for (long i = first; i < l->texts; i++) l->skip[i] = skip, l->counts[i] = times * l->weight * TOKENS / (rows > 0 ? rows : 1);
}
/* the lines {"request": "...", "answer": "..."} of a file, as say --requests prints them, and their system prompts, if somebody wants them (NULL where there is none). A name FILE.jsonl:10 sets *times to 10. */
static long lines_of(const char *given, double *times, char ***question, char ***answer, char ***system)
{
    char *name = strdup(given), *end = strstr(name, ".jsonl");
    long n = 0;
    if (end && end[6] == ':') *times = atof(end + 7), end[6] = 0;
    char *file = file_read(name, NULL);
    if (!file) fail("cannot read %s", name);
    for (char *line = strtok(file, "\n"); line; line = strtok(NULL, "\n")) {
        const Json *j = strchr(line, '{') ? json_parse(line) : NULL, *q = json_get(j, "request"), *a = json_get(j, "answer"), *own = json_get(j, "system");
        if (!q || !a) continue;
        if (system) *system = realloc(*system, (n + 1) * sizeof **system), (*system)[n] = own ? own->text : NULL;
        *question = realloc(*question, (n + 1) * sizeof **question), *answer = realloc(*answer, (n + 1) * sizeof **answer), (*question)[n] = q->text, (*answer)[n++] = a->text;
    }
    if (!n) fail("%s has no lines with a request and an answer", name);
    free(name);
    return n;
}
static long system_ids(const Learner *l, const char *system, int **head)
{
    char *s = malloc(strlen(l->m->system) + strlen(system) + 1);
    const long n = tokenizer_ids(l->t, s, sprintf(s, "%s%s", l->m->system, system), head);
    free(s);
    return n;
}
/* the model's own answers, or a lesson. With FILE.jsonl:10 they count 10 times. */
static void own_answers(Learner *l, const char *given, const char *system)
{
    const long first = l->texts;
    double times = 1;
    char **question = NULL, **answer = NULL;
    int *head;
    long common = 0;
    const long nh = system_ids(l, system, &head), lines = lines_of(given, &times, &question, &answer, NULL);
    for (long i = 0; i < lines; i++) {
        long n, same = 0;
        int *rest = spoken(l, question[i], answer[i], &n);
        n = nh + n < LONGEST ? n : LONGEST - nh, one_more(l, joined(head, nh, rest, n), nh + n), free(rest);
        const long last = l->texts - 1;
        while (last > first && same < l->len[last] && same < l->len[first] && l->text[last][same] == l->text[first][same]) same++;
        if (last > first) common = last == first + 1 || same < common ? same : common;
    }
    share(l, first, common, times), free(head), free(question), free(answer);
}
static double others;
void learner_leaves(double GB) { others = GB; }
/* What one lesson of single facts takes for a while beside what the learner always holds, in GB: K and K P, targets and changes, the small equations, and for `still` words that stay their activations in both halves, what P makes of them, and two small matrices */
static double lesson_needs(double rows, double k, double M1, double M2, double H, double n)
{
    const double M = M1 > M2 ? M1 : M2;
    return 4e-9 * (rows * (4 * M + 3 * H + 3 * rows) + H * H + 2 * k * M + 4 * k * k + n * (M1 + M2 + M + H + 2 * k + 2 * n + rows));
}
void learner_needs(const Model *m, long protect, long few, long still, int where, double *first, double *later)
{
    const double n = still, H = m->width, M2 = m->units, M1 = m->heads * m->d, M = M1 > M2 ? M1 : M2, k = protect < M ? protect : M, f = few < H ? few : H, rows = 1024;
    const double always = rows * (5 * H + 2 * (m->heads + m->groups) * m->d + 3 * M2) + attention_room(m->heads, (double)LONGEST * LONGEST) + (k > rows ? k : rows) * M + k * k + m->blocks * f * ((where & 1 ? M1 + H : 0) + (where & 2 ? M2 + H : 0));
    *first = 4e-9 * (always + M1 * M1 + M2 * M2 + 4 * k * M + 3 * k * k), *later = 4e-9 * always + lesson_needs(rows, k, M1, M2, H, n);
}
/* The file of a beginning: this, then the state of one token of the ordinary text behind the last block, by which one sees whether the weights are the same, and for each half of each block `all`, V and R */
typedef struct { char what[8]; long blocks, heads, units, width, protect, texts, tokens; double weight, counted; } Begun;
static Begun what_begins(const Learner *l)
{
    const Model *m = l->m;
    Begun h = {.what = "begun 6", .blocks = m->blocks, .heads = l->half[ATTENTION].M, .units = m->units, .width = m->width, .protect = l->half[MLP].protect, .texts = l->texts, .weight = l->weight};
    for (long i = 0; i < l->texts; i++) h.tokens += l->len[i], h.counted += (i + 1) * l->counts[i] * (l->len[i] - l->skip[i]);           /* a number that changes with everything that is protected and how much it counts */
    return h;
}
/* From the sums G over ordinary text: V, R and `all` */
static void begin(Learner *l, const Half *h, Guard *g, const float *G, double mean)
{
    const long M = h->M, k = h->protect;
    const double ridge = 1e-3 * mean;
    float *E, *V = strongest(l, M, G, NULL, 0, k, &E), *T = card(k * k), *inverse = card(k * CHOLESKY_BLOCK), *R = card(k * k);
    const double rest = k < M ? (mean * M - inner(E, V, k * M)) / (M - k) : 0;
    g->M = M, g->all = 1 / (ridge + (rest > 0 ? rest : 0));       /* all other directions count alike */
    identity(R, k), gemm(0, 1, k, k, M, 1, E, M, V, M, 0, T, k);
    if (!cholesky(T, inverse, NULL, k, ridge)) fail("the ordinary text gives no equation%s", "");
    cholesky_half(T, inverse, R, k, k), drop(E), drop(T), drop(inverse), put(l, g, V, k);
    g->R = R;
    if (l->room) g->R = ram(k * k), move(g->R, R, k * k), finish(), drop(R);
}
static int begun_before(Learner *l, const char *name)
{
    const Model *m = l->m;
    const long H = m->width, one = WINDOW;
    FILE *f = name ? fopen(name, "rb") : NULL;
    if (!f) return 0;
    Begun h, now = what_begins(l);
    float *last = ram(H), *have = ram(H);
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(&h, &now, sizeof h) || fread(last, 4, H, f) != (size_t)H) fail("%s was made for another model, by an earlier version, or with another --protect or --learn", name);
    States s = states_new(1, &one, H, 0);
    embed(m, &s, 0, l->text[0], NULL);
    for (long L = 0; L < m->blocks; L++) {
        for (int a = 0; a < HALVES; a++) {
            const Half *half = &l->half[a];
            Guard *g = &half->guard[L];
            const size_t n = half->protect * half->M, corner = half->protect * half->protect;
            if (!half->learns) { if (fseek(f, sizeof(double) + 4 * (n + corner), SEEK_CUR)) fail("%s ends too early", name); continue; }
            float *Y = ram(n), *R = ram(corner), *there = card(n);
            g->M = half->M;
            if (fread(&g->all, sizeof(double), 1, f) != 1 || fread(Y, 4, n, f) != n || fread(R, 4, corner, f) != corner) fail("%s ends too early", name);
            if (l->room) g->R = R;
            else g->R = card(corner), move(g->R, R, corner), finish(), drop(R);
            move(there, Y, n), finish(), put(l, g, there, half->protect), drop(Y);
        }
        climb(&l->b[L], l->tape, &s);
    }
    double off = 0, size = 0;
    move(have, s.h + (WINDOW - 1) * H, H), finish();
    for (long i = 0; i < H; i++) off += (have[i] - last[i]) * (have[i] - last[i]), size += last[i] * last[i];
    if (!(off < 1e-2 * size)) fail("%s was made for other weights or another text", name);
    fclose(f), drop(s.h), drop(last), drop(have);
    return 1;
}
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long pieces, double weight, double heavy, double hold, long protected, long few, int where, const char *begun)
{
    const long H = m->width, blocks = m->blocks;
    if (m->experts) fail("%s", "a model with experts cannot be told anything yet");
    if (!(where & 3)) fail("%s", "a memory needs the attention, the MLP or both");
    if (m->heads * m->d > m->units) fail("%s", "the attention of this model is wider than its MLP, and that is not provided for");
    Learner *l = calloc(1, sizeof *l);
    *l = (Learner){.m = m, .t = t, .b = b, .weight = weight, .heavy = heavy, .hold = hold, .few = few < H ? few : H};
    long most_M = 0, most_k = 0;
    double guards = 0;
    for (int a = 0; a < HALVES; a++) {
        const long M = a == ATTENTION ? m->heads * m->d : m->units, k = protected < M ? protected : M;
        l->half[a] = (Half){.at = a == ATTENTION ? O : DOWN, .learns = where >> a & 1, .M = M, .protect = k, .guard = calloc(blocks, sizeof(Guard)), .held = calloc(blocks, sizeof(long)),
                            .E = calloc(blocks, sizeof(float *)), .F = calloc(blocks, sizeof(float *))};
        most_M = M > most_M ? M : most_M, most_k = k > most_k ? k : most_k, guards += l->half[a].learns * 2.0 * blocks * k * M;
    }
    const double mine = card_free() - others;
    l->rows = 2048 * (5 * H + 2 * (m->heads + m->groups) * m->d + 3 * m->units) * 4e-9 < 0.15 * mine ? 2048 : 1024;
    if (getenv("LEARN_ROWS")) l->rows = atol(getenv("LEARN_ROWS"));           /* for the test: many small batches must give what one large one gives */
    const Block widest = block_widest(b, blocks);
    l->tape = tape_new(&widest, l->rows, attention_room(m->heads, (double)LONGEST * LONGEST), LONGEST, m->theta, 0);
    int plain = 0;
    for (int f = 0; f < files; f++) plain += !strstr(file[f], ".jsonl");
    for (int f = 0; f < files; f++) if (!strstr(file[f], ".jsonl")) plain_text(l, file[f], pieces / plain);
    if (!l->texts) fail("%s", "--learn needs a file of plain text, too");
    share(l, 0, 0, 1);
    for (int f = 0; f < files; f++) if (strstr(file[f], ".jsonl")) own_answers(l, file[f], "You are a helpful assistant.");
    climb_quickly(1);                                   /* whole texts pass through the blocks with brief factors, as in sweep; what goes into the equations is computed in full */
    l->mid = card((size_t)l->rows * l->few);
    for (int a = 0; a < HALVES; a++) for (long L = 0; learns(l, a) && L < blocks; L++) {
        Half *h = &l->half[a];
        Matrix *w = &b[L].m[h->at];
        h->E[L] = w->E = card(l->few * h->M), h->F[L] = w->F = card(l->few * H), w->mid = l->mid, w->few = 0;
    }
    /* the guards stay on the card if there is room for them; if not, the waiting states leave the card, too (the variable is for the tests) */
    if (getenv("LEARN_IN_MAIN_MEMORY") || (guards + (double)most_M * most_M) * 4e-9 > 0.75 * (card_free() - others)) l->room = card((most_k > l->rows ? most_k : l->rows) * most_M), l->corner = card(most_k * most_k);
    if (begun_before(l, begun)) return l;
    FILE *to = NULL;
    char *part = begun ? strcat(strcpy(malloc(strlen(begun) + 6), begun), ".part") : NULL;
    if (part) {
        const Begun h = what_begins(l);
        to = fopen(part, "wb");
        if (!to || fwrite(&h, sizeof h, 1, to) != 1 || fseek(to, 4 * H, SEEK_CUR)) fail("cannot write %s", part);
    }
    States keep, next;
    ordinary_states(l, &keep, &next);
    float *G[HALVES] = {card(l->half[ATTENTION].M * l->half[ATTENTION].M), card(l->half[MLP].M * l->half[MLP].M)}, *Y = part ? ram(most_k * most_M) : NULL;
    for (long L = 0; L < blocks; L++) {
        double mean[HALVES];
        ordinary(l, L, &keep, &next, G, mean);
        for (int a = 0; a < HALVES; a++) {
            const Half *h = &l->half[a];
            const size_t n = h->protect * h->M, corner = h->protect * h->protect;
            Guard for_file = {0}, *g = h->learns ? &h->guard[L] : &for_file;
            if (!h->learns && !to) continue;            /* the file holds both halves, so that it fits every choice */
            begin(l, h, g, G[a], mean[a]);
            if (to) {
                move(Y, g->part[0].Y, n), finish();
                int fine = fwrite(&g->all, sizeof(double), 1, to) == 1 && fwrite(Y, 4, n, to) == n;
                move(Y, g->R, corner), finish(), fine &= fwrite(Y, 4, corner, to) == corner;
                if (!fine) fail("cannot write %s", part);
            }
            if (!h->learns) forget(g, 0), free(g->part), drop(g->R);
        }
    }
    if (to) {
        float *last = ram(H);
        move(last, keep.h + (WINDOW - 1) * H, H), finish();
        if (fseek(to, sizeof(Begun), SEEK_SET) || fwrite(last, 4, H, to) != (size_t)H || fclose(to) || rename(part, begun)) fail("cannot write %s", begun);
        drop(last), free(part);
    }
    drop(G[ATTENTION]), drop(G[MLP]), drop(Y), drop(keep.h), drop(next.h);
    return l;
}

/* ---------------------------------------------------------------- being told something */
/* the states of facts first ... last - 1. teacher and student: behind the blocks so far, at first the tokens' own vectors; middle: the student behind the attention of the block at work; goal: where the
 * teacher is behind each half of it, at the student's tokens */
typedef struct { States teacher, student, middle, goal[HALVES]; long *begin, *head, *more; double *counts; char *along; } Lesson;
static Lesson lesson_of(const Learner *l, long first, long last)
{
    const long H = l->m->width;
    Lesson s = {0};
    long n = 0, at = 0;
    for (long f = first; f < last; f++) n += l->told[f].n;
    long *len = calloc(n + 1, sizeof *len), *tall = calloc(n + 1, sizeof *tall);
    s.begin = calloc(n + 1, sizeof(long)), s.head = calloc(n + 1, sizeof(long)), s.more = calloc(n + 1, sizeof(long)), s.counts = calloc(n + 1, sizeof(double)), s.along = calloc(n + 1, 1);
    double rows = 0;
    for (long f = first; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++) {
        const Told *k = &l->told[f];
        len[at] = k->len[i], tall[at] = len[at] + k->more, s.begin[at] = k->begin[i], s.head[at] = k->head, s.more[at] = k->more, s.counts[at] = l->heavy * k->weight, s.along[at] = f < l->kept, rows += tall[at] + 4 * len[at];
    }
    const int here = !l->room && 4e-9 * rows * H < 0.25 * card_free();         /* they are on the card if they take less than a quarter of what is left there */
    s.teacher = states_new(n, tall, H, here), s.student = states_new(n, len, H, here), s.middle = states_new(n, len, H, here), at = 0;
    for (int a = 0; a < HALVES; a++) if (learns(l, a)) s.goal[a] = states_new(n, len, H, here);
    for (long f = first; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++) embed(l->m, &s.teacher, at, l->told[f].teacher[i], NULL), embed(l->m, &s.student, at, l->told[f].student[i], NULL);
    free(len), free(tall);
    return s;
}
static void lesson_drop(Lesson *s)
{
    States *all[] = {&s->teacher, &s->student, &s->middle, &s->goal[ATTENTION], &s->goal[MLP]};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) drop(all[i]->h), free(all[i]->start), free(all[i]->len);
    free(s->begin), free(s->head), free(s->more), free(s->counts), free(s->along);
}
/* The teacher climbs through the untouched block. What it has behind each half, at the tokens that the student has, too, is what the student shall come to. */
static void set_goals(const Learner *l, const Block *plain, Lesson *s)
{
    const long H = l->m->width;
    Tape *t = l->tape;
    long *start = malloc((s->teacher.texts + 1) * sizeof *start);
    Batch n;
    fast(1);
    for (long i = 0; i < s->teacher.texts; i += n.texts) {
        next_batch(plain, t, &s->teacher, i, start, &n);
        float *h = s->teacher.h + s->teacher.start[i] * H;
        move(t->x, h, n.rows * H), forward(plain, t, &n);
        for (int a = 0; a < HALVES; a++) for (long x = 0; learns(l, a) && x < n.texts; x++) {
            const long at = i + x, head = s->head[at], more = s->more[at];
            const float *from = (a == ATTENTION ? t->mid : t->y) + n.start[x] * H;
            float *to = s->goal[a].h + s->goal[a].start[at] * H;
            move(to, from, head * H), move(to + head * H, from + (head + more) * H, (n.len[x] - head - more) * H);
        }
        move(h, t->y, n.rows * H);
    }
    fast(0), free(start);
}
/* One batch of the student goes through a half of the block: from the states before the block to those behind the attention, or from there to those behind the block. Gives what has entered the matrix that can
 * change; *y is what comes out. */
static const float *enter(const Learner *l, const Block *b, int a, const Lesson *s, long i, long *start, Batch *n, float **y)
{
    const long H = l->m->width;
    Tape *t = l->tape;
    next_batch(b, t, &s->student, i, start, n);
    const long from = s->student.start[i];
    if (a == ATTENTION) return move(t->x, s->student.h + from * H, n->rows * H), forward_to_mlp(b, t, n), *y = t->mid, t->z;
    return move(t->mid, s->middle.h + from * H, n->rows * H), forward_from_middle(b, t, n->rows), *y = t->y, t->m;
}
static float *leaves_to(Lesson *s, int a) { return (a == ATTENTION ? s->middle : s->student).h; }
/* the whole student goes through one half of the block */
static void pass(const Learner *l, const Block *b, int a, Lesson *s)
{
    const long H = l->m->width;
    long *start = malloc((s->student.texts + 1) * sizeof *start);
    Batch n;
    float *y;
    fast(1);
    for (long i = 0; i < s->student.texts; i += n.texts) enter(l, b, a, s, i, start, &n, &y), move(leaves_to(s, a) + s->student.start[i] * H, y, n.rows * H);
    fast(0), free(start);
}

/* How much each row of a half's equation counts, its root: against the size of the state, and nothing for the first tokens, where the student cannot know which question it is.
 * With `focus` a told word also counts by how far the student (with the change of block b so far) is from the teacher there, relative to the mean of all told words and to this power: where they agree the fact decides nothing. The
 * weight of all told words together stays the same. It is measured behind this half of this block and has nothing to do with the words that come out. Texts that are only taught along shall not move and keep their weight. */
static float *roots(const Learner *l, const Block *b, Lesson *s, int a)
{
    const long H = l->m->width;
    const States *x = &s->student;
    float *w = importance(l->tape, &s->goal[a], H);
    if (l->focus > 0) {
        float *far = malloc((x->rows + 1) * sizeof *far);
        double sum = 0, all = 0;
        long n = 0;
        States now = s->goal[a];
        pass(l, b, a, s), now.h = leaves_to(s, a), sizes(l->tape, &now, &s->goal[a], H, far);       /* the student's next states stand there; they are made again with the change */
        for (long i = 0; i < x->texts; i++) for (long r = x->start[i] + s->begin[i]; !s->along[i] && r < x->start[i] + x->len[i]; r++) sum += far[r] *= w[r], n++;
        const double mean = n ? sum / n : 0;
        for (long i = 0; i < x->texts && mean > 0; i++) for (long r = x->start[i] + s->begin[i]; !s->along[i] && r < x->start[i] + x->len[i]; r++) far[r] = pow(fmin(fmax(far[r] / mean, 0.05), 20), l->focus), all += far[r];
        for (long i = 0; i < x->texts && mean > 0; i++) for (long r = x->start[i] + s->begin[i]; !s->along[i] && r < x->start[i] + x->len[i]; r++) w[r] *= far[r] * n / all;
        free(far);
    }
    for (long i = 0; i < x->texts; i++) for (long r = 0; r < x->len[i]; r++) { float *y = &w[x->start[i] + r]; *y = r < s->begin[i] ? 0 : sqrt(*y * s->counts[i]); }
    return w;
}
/* ---------------------------------------------------------------- what stays exactly as it is
 * The change of a matrix gives zero for a word if x D = 0 for what enters the matrix there. If that holds for all words of a text and in all blocks, then nothing shifts for this text: the first block
 * gives what it gave, so the second one gets what it got, and so on. X are these rows x as the model has them without any change. Of all changes with X D = 0 the best one is
 *     D - Q X' (X Q X')^-1 X D,     Q the inverse of the matrix of the equation that D solves.
 * Every word takes one of the directions of each matrix, so this is for lessons and not for libraries. */
static void still(const Learner *l, const Block *plain, States *s, float *const X[HALVES])       /* the texts go on through the untouched block */
{
    const long H = l->m->width;
    Tape *t = l->tape;
    Batch n;
    long *start = malloc((s->texts + 1) * sizeof *start), at = 0;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(plain, t, s, i, start, &n);
        float *h = s->h + s->start[i] * H;
        move(t->x, h, n.rows * H), forward(plain, t, &n), move(h, t->y, n.rows * H);
        for (long x = 0; x < n.texts; x++) {
            const long skip = l->stay_skip[i + x], count = n.len[x] - skip, from = n.start[x] + skip, M1 = l->half[ATTENTION].M, M2 = l->half[MLP].M;
            if (count <= 0) continue;
            if (X[ATTENTION]) move(X[ATTENTION] + at * M1, t->z + from * M1, count * M1);
            if (X[MLP]) move(X[MLP] + at * M2, t->m + from * M2, count * M2);
            at += count;
        }
    }
    float *w = importance(t, s, H), *root = ram(at), *there = card(at);
    at = 0;
    for (long i = 0; i < s->texts; i++) for (long r = l->stay_skip[i]; r < s->len[i]; r++) root[at++] = sqrtf(w[s->start[i] + r]);
    move(there, root, at);
    for (int a = 0; a < HALVES; a++) if (X[a]) weigh(X[a], X[a], NULL, there, at, l->half[a].M);
    finish(), drop(there), drop(root), free(w), free(start);
}
/* the factor of X Q X', n x n, with as small a ridge as it needs; mean: of its diagonal */
static float *solid(float *S, long n, double mean)
{
    float *inverse = card(n * CHOLESKY_BLOCK), *copy = card(n * n);
    move(copy, S, n * n);
    for (double ridge = 1e-6 * mean; !cholesky(S, inverse, NULL, n, ridge); ridge *= 10) {
        if (!(ridge < 1e-2 * mean)) fail("the texts of --keep cannot be told apart%s", "");
        move(S, copy, n * n);
    }
    drop(copy);
    return inverse;
}
static States still_states(const Learner *l, float *X[HALVES])
{
    States s = states_new(l->stays, l->stay_len, l->m->width, !l->room);
    for (long i = 0; i < l->stays; i++) embed(l->m, &s, i, l->stay[i], NULL);
    for (int a = 0; a < HALVES; a++) X[a] = learns(l, a) ? card(l->still * l->half[a].M) : NULL;
    return s;
}

/* y, what comes out of a half without a change, and what the change gives for the activations K go to `to` */
static void with_change(const Block *b, const Half *h, const float *K, const float *y, float *to, long rows)
{
    const Matrix *w = &b->m[h->at];
    if (to != y) move(to, y, rows * w->out);
    if (!w->few) return;
    gemm(0, 1, rows, w->few, w->in, 1, K, w->in, w->E, w->in, 0, w->mid, w->few);
    gemm(0, 0, rows, w->out, w->few, b->branch, w->mid, w->few, w->F, w->out, 1, to, w->out);
}
/* What a change with the rows E is worth to an equation with this guard: E P^-1 E', few x few. P = P1 - Y'Y with P1 = V'R'R V + all (1 - V'V), and so
 *     P^-1 = P1^-1 + P1^-1 Y' (1 - Y P1^-1 Y')^-1 Y P1^-1.
 * It is calculated anew each time, because the guard has been squeezed since the change was made. */
static float *worth(const Learner *l, const Guard *g, const float *E, long few)
{
    const long M = g->M, k = g->part[0].rows;
    const long n = rows_from(g, 1), N = few + n;
    long at = few;
    float *B = card(N * M), *a = card(N * k), *RR = card(k * k), *inverse = card(k * CHOLESKY_BLOCK), *back = card(k * k), *U = card(N * k), *worth = card(few * few);
    move(B, E, few * M);
    for (int i = 1; i < g->parts; i++) move(B + at * M, at_hand(l, g, i), g->part[i].rows * M), at += g->part[i].rows;
    const float *R = g->R;
    if (!is_card(R)) move(l->corner, R, k * k), R = l->corner;
    gemm(0, 1, k, k, k, 1, R, k, R, k, 0, RR, k);       /* R has zeros above its diagonal, so it is the factor of R R' itself; back becomes R^-1 */
    if (!cholesky(RR, inverse, NULL, k, 0)) fail("what is protected cannot be turned round%s", "");
    identity(back, k), cholesky_half(RR, inverse, back, k, k), drop(RR), drop(inverse);
    const float *V = at_hand(l, g, 0);
    gemm(0, 1, N, k, M, 1, B, M, V, M, 0, a, k), gemm(0, 0, N, M, k, -1, a, k, V, M, 1, B, M);          /* B = a V + the rest */
    gemm(0, 0, N, k, k, 1, a, k, back, k, 0, U, k), drop(a), drop(back);
    gemm(0, 1, few, few, k, 1, U, k, U, k, 0, worth, few), gemm(0, 1, few, few, M, 1 / g->all, B, M, B, M, 1, worth, few);
    if (n) {
        float *C = card(n * n), *J = card(n * few), *turned = card(n * CHOLESKY_BLOCK);
        identity(C, n), gemm(0, 1, n, n, k, -1, U + few * k, k, U + few * k, k, 1, C, n), gemm(0, 1, n, n, M, -1 / g->all, B + few * M, M, B + few * M, M, 1, C, n);
        gemm(0, 1, n, few, k, 1, U + few * k, k, U, k, 0, J, few), gemm(0, 1, n, few, M, 1 / g->all, B + few * M, M, B, M, 1, J, few);
        if (!cholesky(C, turned, NULL, n, 1e-6)) fail("the memory of earlier facts cannot be valued%s", "");
        cholesky_half(C, turned, J, n, few), gemm(1, 0, few, few, n, 1, J, few, J, few, 1, worth, few), drop(C), drop(J), drop(turned);
    }
    drop(B), drop(U);
    return worth;
}
/* the pieces of one equation: the guard with them, the factors Z, S (see below), and room for one of them */
typedef struct { Guard now, raw; int shared; float **Z, *S, *K, *KP, *R, *C, *A, *inverse; long pieces, told, had; } Pieces;
/* One more piece, k rows in p->K with what they lack in p->R. keep: its rows are needed later. */
static void piece(Learner *l, const Half *h, long L, Pieces *p, long k, int keep)
{
    const long H = l->m->width, M = h->M;
    if (p->had) {                                       /* what these rows ask of the whole change: what they lack, and what the earlier change gives them already */
        float *half = card(k * p->had), *whole = card(k * H);
        move(whole, p->R, k * H), gemm(0, 1, k, p->had, M, 1, p->K, M, h->E[L], M, 0, half, p->had), gemm(0, 0, k, H, p->had, 1, half, p->had, h->F[L], H, 1, whole, H);
        gemm(1, 0, H, H, k, 1, whole, H, whole, H, 1, p->S, H), drop(half), drop(whole);
    } else gemm(1, 0, H, H, k, 1, p->R, H, p->R, H, 1, p->S, H);
    through(l, &p->now, p->K, k, p->KP, p->C, p->R, (const float *const *)p->Z, p->shared), move(p->A, p->C, k * k);
    if (!cholesky(p->A, p->inverse, NULL, k, 1)) fail("the equation of what was told cannot be solved%s", "");
    float *z = card(k * H), *Y = card(k * M);
    move(z, p->R, k * H), cholesky_half(p->A, p->inverse, z, k, H), gemm(1, 0, H, H, k, -1, z, H, z, H, 1, p->S, H);
    move(Y, p->KP, k * M), cholesky_half(p->A, p->inverse, Y, k, M);
    if (keep) {
        float *copy = card(k * M);
        move(copy, p->K, k * M), put(l, &p->raw, copy, k);
    }
    if (l->room) { float *away = ram(k * H); move(away, z, k * H), finish(), drop(z), z = away; }           /* with many facts they would fill the card */
    p->now.part = realloc(p->now.part, (p->now.parts + 1) * sizeof *p->now.part), put(l, &p->now, Y, k);
    p->Z = realloc(p->Z, (p->pieces + 1) * sizeof *p->Z), p->Z[p->pieces++] = z, p->told += k;
}
/* Facts first ... last - 1 go into one equation for each half of each block, from the bottom to the top. Its rows K may come in several pieces, and R is what they lack. With L L' = 1 + K P K',
 *     Y = L^-1 K P     (which also joins the guard),     Z = L^-1 (R - what the pieces before have given already)
 * the change that solves the equation is the sum of Y'Z over all pieces. It has as many directions as there are rows, and only the best `few` can stay. The best are those without which the
 * equation is solved worst: the largest of S = D0' P^-1 D0 + sum of (R + K D0)'(R + K D0) - Z'Z, an H x H matrix, with the change D0 of earlier facts. So the change is cut at once, and all that
 * follows learns on what is left. */
static long write_down(Learner *l, long first, long last)
{
    const Model *m = l->m;
    const long H = m->width, most = l->rows, most_M = l->half[ATTENTION].M > l->half[MLP].M ? l->half[ATTENTION].M : l->half[MLP].M, nx = l->still;
    Tape *t = l->tape;
    chance = 1;
    card_since();
    Lesson s = lesson_of(l, first, last);
    const long texts = s.student.texts;
    long *start = malloc((texts + 1) * sizeof *start), rows = 0;
    for (long i = 0; i < texts; i++) rows += s.student.len[i] > s.begin[i] ? s.student.len[i] - s.begin[i] : 0;
    float *K = card(most * most_M), *KP = card(most * most_M), *R = card(most * H), *C = card(most * most), *A = card(most * most), *inverse = card(most * CHOLESKY_BLOCK), *y = card(most * H), *S = card(H * H), *X[HALVES] = {0};
    States lesson = nx ? still_states(l, X) : (States){0};
    watch.on = getenv("LEARN_CLOCK") != NULL, stage(-1, NULL);
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        plain.m[O].few = plain.m[DOWN].few = 0;
        set_goals(l, &plain, &s), stage(0, "the teacher");
        if (nx) still(l, &plain, &lesson, X), stage(1, "what stays");
        for (int a = 0; a < HALVES; a++) {
            const Half *h = &l->half[a];
            const long M = h->M;
            if (!h->learns || !rows || nx >= M) { pass(l, h->learns ? b : &plain, a, &s); continue; }
            /* p.now: these facts count once, as in one equation; later: `hold` times. p.raw: all their rows as they are, if they come in several pieces */
            Guard *later = &h->guard[L];
            Pieces p = {.now = *later, .raw = {.M = M}, .shared = later->parts, .S = S, .K = K, .KP = KP, .R = R, .C = C, .A = A, .inverse = inverse, .had = h->held[L]};
            p.now.part = malloc((later->parts + 1) * sizeof *p.now.part), memcpy(p.now.part, later->part, later->parts * sizeof *p.now.part);
            zero(S, H * H);
            if (p.had) {                                /* what the change of earlier facts is worth */
                float *half = card(p.had * H), *value = worth(l, later, h->E[L], p.had);
                gemm(0, 0, p.had, H, p.had, 1, value, p.had, h->F[L], H, 0, half, H), gemm(1, 0, H, H, p.had, 1, h->F[L], H, half, H, 0, S, H), drop(half), drop(value), stage(2, "the value of earlier facts");
            }
            float *w = roots(l, b, &s, a), *out;
            const float *in = NULL;
            Batch n;
            for (long i = 0; i < texts; i += n.texts) {
                in = enter(l, &plain, a, &s, i, start, &n, &out);
                const long from = s.student.start[i];
                long k = 0;
                move(y, out, n.rows * H), with_change(b, h, in, y, out, n.rows);
                move(t->sb, w + from, n.rows), move(t->x, s.goal[a].h + from * H, n.rows * H);
                weigh(t->u, in, NULL, t->sb, n.rows, M), weigh(t->y, t->x, out, t->sb, n.rows, H);
                for (long x = 0; x < n.texts; x++) {    /* the first tokens stay out */
                    const long count = n.len[x] - s.begin[i + x], place = n.start[x] + s.begin[i + x];
                    if (count > 0) move(K + k * M, t->u + place * M, count * M), move(R + k * H, t->y + place * H, count * H), k += count;
                }
                if (k) stretch(R, R, 1 / b->branch, k * H), piece(l, h, L, &p, k, n.texts < texts);
            }
            if (!p.raw.parts && p.told && l->hold > 0) protect(l, later, KP, C, p.told, l->hold);           /* it was one piece, and its products are still there */
            stage(3, "the student and its equation");
            float *XQ = NULL, *C2 = NULL, *C2i = NULL;
            if (nx) {                                   /* what the whole change would do to the texts that stay is taken out of it */
                float *G = card(nx * H);
                XQ = card(nx * M), C2 = card(nx * nx), zero(G, nx * H), through(l, &p.now, X[a], nx, XQ, C2, G, (const float *const *)p.Z, p.shared), C2i = solid(C2, nx, inner(X[a], XQ, nx * M) / nx);
                cholesky_half(C2, C2i, G, nx, H), gemm(1, 0, H, H, nx, -1, G, H, G, H, 1, S, H), drop(G);
            }
            /* the change, cut to its best rows: E = F (E'F of before + sum of Y'Z)' */
            const long all = p.had + p.told, few = all < l->few ? all : l->few;
            float *F = largest_of(S, H, few), *E = card(few * M), *T = card(few * (most > l->few ? most : l->few));
            zero(E, few * M);
            if (p.had) gemm(0, 1, few, p.had, H, 1, F, H, h->F[L], H, 0, T, p.had), gemm(0, 0, few, M, p.had, 1, T, p.had, h->E[L], M, 1, E, M);
            for (long i = 0; i < p.pieces; i++) {
                const long k = p.now.part[p.shared + i].rows;
                const float *z = p.Z[i];
                if (!is_card(z)) move(l->room, z, k * H), z = l->room;
                gemm(0, 1, few, k, H, 1, F, H, z, H, 0, T, k), gemm(0, 0, few, M, k, 1, T, k, at_hand(l, &p.now, p.shared + i), M, 1, E, M);
            }
            for (int turn = 0; nx && turn < 2; turn++) {            /* twice, because once is not exact */
                float *T2 = card(nx * few);
                gemm(0, 1, nx, few, M, 1, X[a], M, E, M, 0, T2, few), cholesky_solve(C2, C2i, T2, nx, few), gemm(1, 0, few, M, nx, -1, T2, few, XQ, M, 1, E, M), drop(T2);
            }
            move(h->E[L], E, few * M), move(h->F[L], F, few * H), h->held[L] = b->m[h->at].few = few;
            drop(E), drop(F), drop(T), drop(XQ), drop(C2), drop(C2i);
            stage(4, "the change");
            for (long i = 0; i < p.pieces; i++) drop(p.Z[i]);
            free(p.Z);
            if (p.raw.parts && l->hold > 0) squeeze(l, &p.raw, 0, h->protect);
            for (int i = 0; i < p.raw.parts && l->hold > 0; i++)
                for (long r = 0, k; r < p.raw.part[i].rows; r += k) {
                    k = p.raw.part[i].rows - r < most ? p.raw.part[i].rows - r : most;
                    move(K, p.raw.part[i].Y + r * M, k * M), through(l, later, K, k, KP, C, NULL, NULL, 0), protect(l, later, KP, C, k, l->hold);
                }
            forget(&p.raw, 0), free(p.raw.part), forget(&p.now, p.shared), free(p.now.part);
            if (last == first + 1) squeeze(l, later, p.shared, ONE);
            if (rows_from(later, 1) > h->protect + (last == first + 1 ? LATER * ONE : 0)) squeeze(l, later, 1, h->protect);         /* after single facts not every time, because it takes longer than the fact itself */
            free(w), stage(5, "protection for later");
            if (n.texts == texts) with_change(b, h, in, y, out, n.rows), move(leaves_to(&s, a), out, n.rows * H);          /* all texts were in one batch: what entered the matrix is still there */
            else pass(l, b, a, &s);
            stage(6, "the student goes on");
        }
    }
    tell_times("these facts'");
    const double took = card_since();
    if (watch.on) fprintf(stderr, "these facts took %.3f GB of the card for a while, %.3f were expected\n", took, lesson_needs(most, l->half[MLP].protect, l->half[ATTENTION].M, l->half[MLP].M, H, nx));
    finish();
    float *gone[] = {K, KP, R, C, A, inverse, y, S, X[ATTENTION], X[MLP], lesson.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    lesson_drop(&s), free(start);
    return rows;
}
/* The same for all facts, with sums over their rows instead of the rows themselves: (1 / P + K'K) D = K'R. Its size does not depend on how many facts there are. It needs room on the card for
 * M x M and M x H numbers. With 1 / P + K'K = L L' and Z = L^-1 K'R, what each direction is worth is again S = Z'Z. */
static double write_all_needs(const Learner *l)
{
    double most = 0, all = 0;
    for (int a = 0; a < HALVES; a++) if (learns(l, a)) {
        const double H = l->m->width, M = l->half[a].M, k = l->half[a].protect, n = l->still, keeps = n * (2 * M + n + H), later = 3 * k * M + 4 * k * k, needs = M * M + M * H + 2 * H * H + (keeps > later ? keeps : later) + l->few * (M + H) + l->rows * (2 * M + l->rows) + M * CHOLESKY_BLOCK;
        most = needs > most ? needs : most, all += n * M;
    }
    return 4e-9 * (most + all) + 0.1;
}
/* A += the inverse of what a guard's first part says, V'L L'V + (1 - V'V) / all with L = R^-1, but for the 1 / all on the diagonal */
static void add_inverse(const Learner *l, const Guard *g, float *A)
{
    const long M = g->M, k = g->part[0].rows;
    const float *V = at_hand(l, g, 0), *R = g->R;
    float *RR = card(k * k), *inverse = card(k * CHOLESKY_BLOCK), *back = card(k * k), *W = card(k * M);
    if (!is_card(R)) move(l->corner, R, k * k), R = l->corner;
    gemm(0, 1, k, k, k, 1, R, k, R, k, 0, RR, k);       /* R has zeros above its diagonal, so it is the factor of R R' itself */
    if (!cholesky(RR, inverse, NULL, k, 0)) fail("what is protected cannot be turned round%s", "");
    identity(back, k), cholesky_half(RR, inverse, back, k, k);
    gemm(1, 0, k, M, k, 1, back, k, V, M, 0, W, M), gemm(1, 0, M, M, k, 1, W, M, W, M, 1, A, M), gemm(1, 0, M, M, k, -1 / g->all, V, M, V, M, 1, A, M);
    drop(RR), drop(inverse), drop(back), drop(W);
}
static long write_all(Learner *l)
{
    const Model *m = l->m;
    const long H = m->width, most = l->rows, most_M = l->half[ATTENTION].M > l->half[MLP].M ? l->half[ATTENTION].M : l->half[MLP].M, nx = l->still;
    Tape *t = l->tape;
    long rows = 0, big = 0;
    for (long f = 0; f < l->facts; f++) for (long i = 0; i < l->told[f].n; i++) rows += l->told[f].len[i] > l->told[f].begin[i] ? l->told[f].len[i] - l->told[f].begin[i] : 0;
    if (!rows) return 0;                                /* no question is left that counts */
    for (int a = 0; a < HALVES; a++) if (learns(l, a) && l->half[a].M > big) big = l->half[a].M;
    chance = 1;
    Lesson s = lesson_of(l, 0, l->facts);
    const long texts = s.student.texts, few = rows < l->few ? rows : l->few;
    long *start = malloc((texts + 1) * sizeof *start);
    float *A = card(big * big), *B = card(big * H), *S = card(H * H), *inverse = card(big * CHOLESKY_BLOCK), *K = card(most * most_M), *KP = card(most * most_M), *C = card(most * most), *X[HALVES] = {0};
    States lesson = nx ? still_states(l, X) : (States){0};
    watch.on = getenv("LEARN_CLOCK") != NULL, stage(-1, NULL);
    double given[HALVES] = {0}, kept[HALVES] = {0};     /* with LEARN_CLOCK: which part of what is asked for the equations give, before and after the cut; means over the blocks */
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        plain.m[O].few = plain.m[DOWN].few = 0;
        set_goals(l, &plain, &s), stage(0, "the teacher");
        if (nx) still(l, &plain, &lesson, X), stage(1, "what stays");
        for (int a = 0; a < HALVES; a++) {
            const Half *h = &l->half[a];
            const long M = h->M, k = h->protect;
            Guard *g = &h->guard[L];
            if (!h->learns || nx >= M) { pass(l, &plain, a, &s), stage(2, "the student"); continue; }          /* the texts that stay may leave no room in the attention */
            float *w = roots(l, &plain, &s, a), *U = NULL, *out;
            double asked = 0;
            zero(A, M * M), zero(B, M * H);
            Batch n;
            for (long i = 0; i < texts; i += n.texts) {
                const float *in = enter(l, &plain, a, &s, i, start, &n, &out);
                const long from = s.student.start[i];
                stage(2, "the student");
                move(t->sb, w + from, n.rows), move(t->x, s.goal[a].h + from * H, n.rows * H);
                weigh(t->u, in, NULL, t->sb, n.rows, M), weigh(t->y, t->x, out, t->sb, n.rows, H);
                gemm(1, 0, M, H, n.rows, 1 / b->branch, t->u, M, t->y, H, 1, B, H);
                fast(1), gemm(1, 0, M, M, n.rows, 1, t->u, M, t->u, M, 1, A, M), fast(0);           /* rounded factors do no harm in a sum over so many rows */
                if (watch.on) asked += inner(t->y, t->y, n.rows * H) / (b->branch * b->branch);
                stage(3, "sums");
            }
            if (l->hold > 0) {                          /* for later: the best rows that stand for K'K, as in squeeze() */
                float *F = strongest(l, M, A, NULL, 0, k, &U);
                standing_for(F, U, k, M), drop(F), stage(4, "the strongest rows");
            }
            add_inverse(l, g, A), stage(5, "the inverse of P");
            if (!cholesky(A, inverse, NULL, M, 1 / g->all)) fail("the common equation cannot be solved%s", "");
            stage(6, "Cholesky");
            /* With D = L'^-1 z the equation is (L L') D = B, that is z = L^-1 B, and X D = 0 says that z has nothing along the columns of W = L^-1 X'. So with an orthonormal basis of these the best z is
             * what is left of it. */
            cholesky_half(A, inverse, B, M, H);
            if (nx) {
                float *one = card(nx * nx), *W = card(M * nx), *basis = card(nx * M), *G = card(nx * H);
                identity(one, nx), gemm(1, 0, M, nx, nx, 1, X[a], M, one, nx, 0, W, nx), cholesky_half(A, inverse, W, M, nx);
                gemm(0, 1, nx, M, nx, 1, one, nx, W, nx, 0, basis, M), drop(W), drop(one), orthonormal(basis, nx, M, 5);
                for (int turn = 0; turn < 2; turn++) gemm(0, 0, nx, H, M, 1, basis, M, B, H, 0, G, H), gemm(1, 0, M, H, nx, -1, basis, M, G, H, 1, B, H);
                drop(basis), drop(G);
            }
            gemm(1, 0, H, H, M, 1, B, H, B, H, 0, S, H), stage(7, "what each direction is worth");
            float *F = largest_of(S, H, few), *Y = card(M * few), *one = card(few * few);
            gemm(0, 1, M, few, H, 1, B, H, F, H, 0, Y, few), cholesky_back(A, inverse, Y, M, few);
            identity(one, few), gemm(0, 1, few, M, few, 1, one, few, Y, few, 0, h->E[L], M), move(h->F[L], F, few * H);
            if (watch.on) {
                float *unit = card(H * H), *half = card(few * H);
                gemm(0, 0, few, H, H, 1, F, H, S, H, 0, half, H);
                identity(unit, H), given[a] += 100 * inner(S, unit, H * H) / asked / m->blocks, kept[a] += 100 * inner(half, F, few * H) / asked / m->blocks, drop(unit), drop(half);
            }
            h->held[L] = b->m[h->at].few = few;
            drop(F), drop(Y), drop(one), stage(8, "the change");
            for (long r = 0, q; U && r < k; r += q) {
                q = k - r < most ? k - r : most;
                move(K, U + r * M, q * M), through(l, g, K, q, KP, C, NULL, NULL, 0), protect(l, g, KP, C, q, l->hold);
            }
            drop(U), squeeze(l, g, 1, k), free(w), stage(9, "protection for later");
            pass(l, b, a, &s), stage(10, "the student goes on");
        }
    }
    if (watch.on) {
        tell_times("the nap's");
        for (int a = 0; a < HALVES; a++) if (learns(l, a)) fprintf(stderr, "%s: the equations give %.0f%% of what is asked for, and %.0f%% with %ld directions\n", a == ATTENTION ? "attention" : "MLP", given[a], kept[a], few);
    }
    finish();
    float *gone[] = {A, B, S, inverse, K, KP, C, X[ATTENTION], X[MLP], lesson.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    lesson_drop(&s), free(start);
    return rows;
}
long learner_nap(Learner *l)
{
    for (int a = 0; a < HALVES; a++) for (long L = 0; learns(l, a) && L < l->m->blocks; L++) { Half *h = &l->half[a]; forget(&h->guard[L], 1), h->held[L] = l->b[L].m[h->at].few = 0; }
    const char *how = getenv("LEARN_NAP");              /* for the test: "sums" or "rows" */
    if (l->facts) (how ? *how == 's' : card_free() > write_all_needs(l)) ? write_all(l) : write_down(l, 0, l->facts);
    return l->facts - l->kept;
}

/* the next word of a text: letters and digits, and every byte of a letter beyond ASCII */
static int in_word(char c) { return isalnum((unsigned char)c) || (c & 0x80); }
static const char *word_from(const char *s, const char **end)
{
    while (*s && !in_word(*s)) s++;
    const char *w = *s ? s : NULL;
    while (*s && in_word(*s)) s++;
    *end = s;
    return w;
}
static int has_word(const char *text, const char *word, long n)
{
    for (const char *s = text; *s;) {
        const char *w = word_from(s, &s);
        if (w && s - w == n && !strncasecmp(w, word, n)) return 1;
    }
    return 0;
}
static long alike(const Told *a, long i, const Told *b, long j)          /* so many tokens of two questions are the same from the first on */
{
    long n = 0;
    while (n < a->len[i] && n < b->len[j] && a->student[i][n] == b->student[j][n]) n++;
    return n;
}
/* Does this question about fact a leave open whether b is meant? "When does the ferry leave?" does if there are two ferries: it has words that stand in both facts, and none that only a has. */
static int unclear(const char *question, const char *a, const char *b)
{
    long both = 0, own = 0;
    for (const char *s = question; *s;) {
        const char *w = word_from(s, &s);
        if (!w) break;
        const long n = s - w;
        const int in = has_word(a, w, n);
        if (in && !has_word(b, w, n)) return 0;
        both += in;
    }
    for (const char *s = a; *s && !own;) {              /* a fact that has nothing of its own says the same as the other one */
        const char *w = word_from(s, &s);
        if (!w) break;
        own = !has_word(b, w, s - w);
    }
    return own && both > 1;
}
/* Two facts may have questions that begin alike. There the student is in the same state and should become two different things, so these tokens stay out of both. Questions that fit both facts
 * stay out as well. But if that would take most questions from both, then the later fact corrects the earlier one (the shop now closes on Mondays), and only the earlier one gives way. For the
 * facts from `from` on this begins anew. */
static void compare(Learner *l, long from)
{
    for (long g = from; g < l->facts; g++) {
        Told *k = &l->told[g];
        for (long i = 0; i < k->n; i++) k->begin[i] = g < l->kept && !i ? 0 : k->common;             /* of what is kept the common beginning counts once */
        if (g < l->kept) continue;                      /* nothing contradicts it: it is what the student would do anyway */
        for (long f = 0; f < g; f++) for (long j = 0; j < l->told[f].n; j++) for (long i = 0; i < k->n; i++) {
            const long same = alike(k, i, &l->told[f], j);
            if (same > k->begin[i]) k->begin[i] = same;
            if (same > l->told[f].begin[j] && f >= l->kept) l->told[f].begin[j] = same;
        }
        for (long i = 0; i < k->n; i++) for (long j = 0; j < l->stays; j++) {           /* what stays has the last word */
            long same = 0;
            while (same < k->len[i] && same < l->stay_len[j] && k->student[i][same] == l->stay[j][same]) same++;
            if (same > k->begin[i]) k->begin[i] = same;
        }
        for (long f = l->kept; f < g; f++) {
            Told *old = &l->told[f];
            long mine = 0, its = 0;
            for (long i = 0; i < k->n; i++) mine += unclear(k->question[i], k->fact, old->fact);
            for (long j = 0; j < old->n; j++) its += unclear(old->question[j], old->fact, k->fact);
            const int corrects = 2 * mine > k->n && 2 * its > old->n;
            for (long i = 0; i < k->n && !corrects; i++) if (unclear(k->question[i], k->fact, old->fact)) k->begin[i] = k->len[i];
            for (long j = 0; j < old->n; j++) if (unclear(old->question[j], old->fact, k->fact)) old->begin[j] = old->len[j];
        }
    }
}
void learner_hear(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n)
{
    const Model *m = l->m;
    char *s = malloc(strlen(system) + strlen(fact) + 256);
    int *head, *know;
    const long nh = tokenizer_ids(l->t, s, sprintf(s, "%s%s", m->system, system), &head), nk = *fact ? tokenizer_ids(l->t, s, sprintf(s, "\n\nYou remember this:\n%s", fact), &know) : (know = NULL, 0);
    int *both = joined(head, nh, know, nk);
    l->told = realloc(l->told, (l->facts + 1) * sizeof *l->told);
    Told *k = &l->told[l->facts++];
    *k = (Told){.fact = strdup(fact), .weight = 1, .n = n, .head = nh, .more = nk, .len = malloc(n * sizeof *k->len), .begin = malloc(n * sizeof *k->begin), .student = malloc(n * sizeof(int *)), .teacher = malloc(n * sizeof(int *)), .question = malloc(n * sizeof(char *))};
    long common = 0;                                    /* so many tokens are the same in all its questions */
    for (long i = 0; i < n; i++) {                      /* the student's tokens; the teacher has `know` after the head */
        long nr;
        int *rest = spoken(l, question[i], answer[i], &nr);
        k->question[i] = strdup(question[i]);
        rest = realloc(rest, (nr + 1) * sizeof *rest), rest[nr++] = tokenizer_id(l->t, m->end);
        k->student[i] = joined(head, nh, rest, nr), k->teacher[i] = joined(both, nh + nk, rest, nr), k->len[i] = nh + nr;
        const long same = i ? alike(k, i, k, 0) : 0;
        if (i) common = i == 1 || same < common ? same : common;
        free(rest);
    }
    if (n == 1) { int *a; common = nh + tokenizer_ids(l->t, m->user, strlen(m->user), &a), free(a); }
    k->common = common, compare(l, l->facts - 1);
    free(s), free(head), free(know), free(both);
}
const char *learner_fact(const Learner *l, long i) { return i >= 0 && i < l->facts - l->kept ? l->told[l->kept + i].fact : NULL; }
/* These texts stay exactly as they are. Their first tokens are the same in all or in some of them and give their rows once. */
static void stay(Learner *l, const char *system, char *const *question, char *const *answer, long n)
{
    int *head;
    const long nh = system_ids(l, system, &head);
    l->stay = realloc(l->stay, (l->stays + n) * sizeof *l->stay), l->stay_len = realloc(l->stay_len, (l->stays + n) * sizeof(long)), l->stay_skip = realloc(l->stay_skip, (l->stays + n) * sizeof(long));
    for (long i = 0; i < n; i++, l->stays++) {
        long nr, skip = 0;
        int *rest = spoken(l, question[i], answer[i], &nr), *ids = joined(head, nh, rest, nr);
        const long len = nh + nr < LONGEST ? nh + nr : LONGEST;
        for (long j = 0; j < l->stays; j++) {
            long same = 0;
            while (same < len && same < l->stay_len[j] && ids[same] == l->stay[j][same]) same++;
            if (same > skip) skip = same;
        }
        l->stay[l->stays] = ids, l->stay_len[l->stays] = len, l->stay_skip[l->stays] = skip, l->still += len - skip, free(rest);
    }
    free(head);
    long room = 0;
    for (int a = 0; a < HALVES; a++) if (learns(l, a) && l->half[a].M > room) room = l->half[a].M;
    char *why = malloc(256);
    sprintf(why, "%ld words shall stay exactly as they are, and a matrix of this model has only %ld directions for that. Name the file with a number, as in lesson.jsonl:3, then they are taught along in every nap", l->still, room);
    if (l->still + l->few > room) fail("%s", why);
    free(why);
}
long learner_keep(Learner *l, const char *system, const char *given)
{
    double times = 0;
    char **question = NULL, **answer = NULL, **own = NULL;
    const long n = lines_of(given, &times, &question, &answer, &own);
    if (l->facts > l->kept) fail("%s", "what shall be kept must be known before anything is told");
    char **q = malloc(n * sizeof *q), **a = malloc(n * sizeof *a);
    for (long i = 0; i < n; i++) {                      /* lines with the same system prompt go together */
        const char *of = own[i] ? own[i] : system;
        long k = 0;
        for (long j = i; question[i] && j < n; j++) if (question[j] && !strcmp(own[j] ? own[j] : system, of)) q[k] = question[j], a[k++] = answer[j];
        if (!k) continue;                               /* it was in an earlier group */
        for (long j = i; j < n; j++) if (question[j] && !strcmp(own[j] ? own[j] : system, of)) question[j] = NULL;
        if (times > 0) l->kept++, learner_hear(l, of, "", q, a, k), l->told[l->facts - 1].weight = times;
        else stay(l, of, q, a, k);
    }
    free(question), free(answer), free(own), free(q), free(a);
    return n;
}
long learner_still(const Learner *l) { return l->still; }
void learner_forget(Learner *l, long i)
{
    i += l->kept;
    if (i < l->kept || i >= l->facts) return;
    Told *k = &l->told[i];
    for (long q = 0; q < k->n; q++) free(k->student[q]), free(k->teacher[q]), free(k->question[q]);
    free(k->question), free(k->student), free(k->teacher), free(k->len), free(k->begin), free(k->fact), memmove(k, k + 1, (--l->facts - i) * sizeof *k);
    compare(l, 0);
}
long learner_tell(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n)
{
    learner_hear(l, system, fact, question, answer, n);
    return write_down(l, l->facts - 1, l->facts);
}
void learner_save(const Learner *l, const char *folder)
{
    const Model *m = l->m;
    const long H = m->width, r = l->few;
    char path[4096], name[256], *head = malloc(512 * (2 * HALVES * m->blocks + 1)), which[64] = "";
    size_t at = 0, used = sprintf(head, "{\"__metadata__\":{\"format\":\"pt\"}");
    long most = H;
    for (int a = 0; a < HALVES; a++) if (learns(l, a)) {
        const Half *h = &l->half[a];
        sprintf(which + strlen(which), "%s\"%s\"", *which ? ", " : "", strrchr(PLACE[h->at], '.') + 1), most = h->M > most ? h->M : most;
        for (long L = 0; L < m->blocks; L++)
            for (int side = 0; side < 2; side++) {      /* PEFT has rank x in and out x rank */
                const size_t bytes = 4 * r * (side ? H : h->M);
                adapter_name(name, sizeof name, m, L, h->at, 0, "AB"[side]);
                used += sprintf(head + used, ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%ld,%ld],\"data_offsets\":[%zu,%zu]}", name, side ? H : r, side ? r : h->M, at, at + bytes), at += bytes;
            }
    }
    mkdir(folder, 0777), snprintf(path, sizeof path, "%s/adapter_model.safetensors", folder);
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path);
    const uint64_t full = (used + 1 + 7) / 8 * 8;
    fwrite(&full, 8, 1, f), fprintf(f, "%s}%*s", head, (int)(full - used - 1), "");
    float *x = ram(r * most), *turned = malloc(r * H * sizeof *turned);
    for (int a = 0; a < HALVES; a++) for (long L = 0; learns(l, a) && L < m->blocks; L++) {
        const Half *h = &l->half[a];
        const long held = h->held[L];
        memset(x, 0, r * h->M * sizeof *x), move(x, h->E[L], held * h->M), finish(), fwrite(x, 4, r * h->M, f);
        memset(x, 0, r * H * sizeof *x), move(x, h->F[L], held * H), finish();
        for (long i = 0; i < H; i++) for (long c = 0; c < r; c++) turned[i * r + c] = x[c * H + i];
        fwrite(turned, 4, r * H, f);
    }
    int fine = !ferror(f);
    if (fclose(f) || !fine) fail("no room for %s", path);
    snprintf(path, sizeof path, "%s/adapter_config.json", folder);
    if (!(f = fopen(path, "w"))) fail("cannot write %s", path);
    fprintf(f, "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": \"%s\",\n  \"r\": %ld,\n  \"lora_alpha\": %ld,\n"
               "  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n  \"target_modules\": [%s]\n}\n", m->folder, r, r, which);
    fclose(f), drop(x), free(turned), free(head);
}

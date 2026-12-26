/* A memory that grows while the model talks. See learn.h. */
#include "learn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "equation.h"
#include "ops.h"
#include "states.h"

enum { WINDOW = 128, ROWS = 4096, LONGEST = 1024, TOKENS = 3500 };
/* a fact with its questions: the tokens of the student's texts and of the teacher's, which has `more` tokens after the first `head` */
typedef struct { long n, head, more, begin, *len; int **student, **teacher; } Told;      /* before `begin` all its questions are the same */
struct Learner {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    float **D, **P, *room;              /* the changes, and what is protected: on the card, or in main memory with room for one */
    double weight, heavy, hold;
    int *ids;                           /* ordinary text */
    long windows, facts;
    Told *told;
};

static void fail(const char *s, const char *of) { fprintf(stderr, s, of), fputc('\n', stderr), exit(1); }
void learner_on(Learner *l, int on)
{
    for (long L = 0; L < l->m->blocks; L++) l->b[L].m[DOWN].D = on ? l->D[L] : NULL;
}
/* the inverse of a symmetric matrix + ridge, on the card */
static void invert(float *G, float *to, long n, double ridge)
{
    float *inverse = card(n * CHOLESKY_BLOCK), *h = ram(n * n);
    if (!cholesky(G, inverse, NULL, n, ridge)) fail("the ordinary text gives no equation%s", "");
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n * n; i++) h[i] = i % (n + 1) == 0;
    move(to, h, n * n), finish();
    cholesky_solve(G, inverse, to, n, n);
    drop(inverse), drop(h);
}
/* Ordinary text goes through the untouched block L, and the sums of its MLP activations come to G. Returns their mean diagonal. */
static double ordinary(const Learner *l, long L, States *keep, States *next, float *G)
{
    const long H = l->m->width, M = l->m->units;
    Block plain = l->b[L];
    plain.m[DOWN].D = NULL;
    move(next->h, keep->h, keep->rows * H), climb(&plain, l->tape, next);
    float *w = importance(l->tape, next, H), *used[4] = {NULL, NULL, NULL, card(M)}, *d = ram(M), *const gram[4] = {NULL, NULL, NULL, G};
    for (long r = 0; r < keep->rows; r++) w[r] *= l->weight * TOKENS / keep->rows;
    zero(G, M * M), zero(used[3], M);
    grams(&plain, l->tape, keep, NULL, w, used, gram, NULL);
    double mean = 0;
    move(d, used[3], M), finish();
    for (long i = 0; i < M; i++) mean += d[i] / M;
    free(w), drop(used[3]), drop(d);
    const States swap = *keep;
    *keep = *next, *next = swap;
    return mean;
}
static void ordinary_states(const Learner *l, States *keep, States *next)
{
    long *len = malloc(l->windows * sizeof *len);
    for (long i = 0; i < l->windows; i++) len[i] = WINDOW;
    *keep = states_new(l->windows, len, l->m->width, !l->room), *next = states_new(l->windows, len, l->m->width, !l->room);
    for (long i = 0; i < l->windows; i++) embed(l->m, keep, i, l->ids + i * WINDOW, NULL);
    free(len);
}
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long windows, double weight, double heavy, double hold)
{
    const long H = m->width, M = m->units, each = windows / files;
    if (m->experts) fail("%s", "a model with experts cannot be told anything yet");
    Learner *l = calloc(1, sizeof *l);
    *l = (Learner){.m = m, .t = t, .b = b, .weight = weight, .heavy = heavy, .hold = hold, .windows = each * files, .D = calloc(m->blocks, sizeof *l->D), .P = calloc(m->blocks, sizeof *l->P)};
    l->tape = tape_new(b, ROWS, attention_room(m->heads, (double)LONGEST * LONGEST), LONGEST, m->theta, 0);
    l->ids = malloc(l->windows * WINDOW * sizeof *l->ids);
    for (long f = 0, i = 0; f < files; f++) {           /* windows from end to end of the last 250,000 characters, as in sweep */
        size_t bytes;
        char *s = file_read(file[f], &bytes), *from;
        if (!s) fail("cannot read %s", file[f]);
        from = s + bytes;
        for (long c = 0; from > s && c < 250000; c += (*from & 0xc0) != 0x80) from--;
        char *text = model_chat(m, from);
        int *ids;
        const long n = tokenizer_ids(t, text, strlen(text), &ids) / WINDOW;
        if (n < each) fail("%s is too short", file[f]);
        for (long k = 0; k < each; k++) memcpy(l->ids + i++ * WINDOW, ids + k * n / each * WINDOW, WINDOW * sizeof *ids);
        free(ids), free(text), free(s);
    }
    /* what is protected stays on the card if there is room for it; if not, the waiting states leave the card, too (the variable is for the tests) */
    const int on_card = !getenv("LEARN_IN_MAIN_MEMORY") && m->blocks * (M * (M + H)) * 4e-9 < 0.75 * card_free();
    l->room = on_card ? NULL : card(M * M);
    States keep, next;
    ordinary_states(l, &keep, &next);
    float *G = card(M * M);
    for (long L = 0; L < m->blocks; L++) {
        const double mean = ordinary(l, L, &keep, &next, G);
        l->P[L] = (on_card ? card : ram)(M * M), l->D[L] = card(M * H), zero(l->D[L], M * H);
        float *P = on_card ? l->P[L] : l->room;
        invert(G, P, M, 1e-3 * mean);
        if (!on_card) move(l->P[L], P, M * M), finish();
    }
    drop(G), drop(keep.h), drop(next.h);
    learner_on(l, 1);
    return l;
}

/* the states of facts first ... last - 1: teacher and student with the tokens' own vectors, target still empty */
static void told_states(const Learner *l, long first, long last, States *teacher, States *student, States *target)
{
    long n = 0, at = 0;
    for (long f = first; f < last; f++) n += l->told[f].n;
    long *len = calloc(n + 1, sizeof *len), *tall = calloc(n + 1, sizeof *tall);
    for (long f = first; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++) len[at] = l->told[f].len[i], tall[at] = len[at] + l->told[f].more;
    *teacher = states_new(n, tall, l->m->width, !l->room), *student = states_new(n, len, l->m->width, !l->room), *target = states_new(n, len, l->m->width, !l->room), at = 0;
    for (long f = first; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++) embed(l->m, teacher, at, l->told[f].teacher[i], NULL), embed(l->m, student, at, l->told[f].student[i], NULL);
    free(len), free(tall);
}
/* The teacher climbs through the untouched block, and the student shall come to the same states at its own tokens. Gives how much each row counts. */
static float *told_target(const Learner *l, const Block *plain, long first, long last, States *teacher, States *target)
{
    const long H = l->m->width;
    climb(plain, l->tape, teacher);
    for (long f = first, at = 0; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++) {
        const Told *k = &l->told[f];
        move(target->h + target->start[at] * H, teacher->h + teacher->start[at] * H, k->head * H);
        move(target->h + (target->start[at] + k->head) * H, teacher->h + (teacher->start[at] + k->head + k->more) * H, (k->len[i] - k->head) * H);
    }
    float *w = importance(l->tape, target, H);
    for (long f = first, at = 0; f < last; f++) for (long i = 0; i < l->told[f].n; i++, at++)
        for (long r = 0; r < l->told[f].len[i]; r++) w[target->start[at] + r] *= r < l->told[f].begin ? 0 : l->heavy;
    return w;
}
long learner_nap(Learner *l)
{
    const long H = l->m->width, M = l->m->units;
    if (!l->facts) return 0;
    States keep, next, teacher, student, target;
    ordinary_states(l, &keep, &next), told_states(l, 0, l->facts, &teacher, &student, &target);
    float *G = card(M * M), *F = card(M * M), *inverse = card(M * CHOLESKY_BLOCK), *used[4] = {NULL, NULL, NULL, card(M)}, *const gram[4] = {NULL, NULL, NULL, F};
    for (long L = 0; L < l->m->blocks; L++) {
        Block plain = l->b[L];
        plain.m[DOWN].D = NULL;
        const double ridge = 1e-3 * ordinary(l, L, &keep, &next, G);
        float *w = told_target(l, &plain, 0, l->facts, &teacher, &target), *P = l->room ? l->room : l->P[L];
        zero(F, M * M), zero(l->D[L], M * H), zero(used[3], M);
        grams(&plain, l->tape, &student, &target, w, used, gram, l->D[L]);
        move(P, G, M * M), add(P, F, M * M);            /* ordinary text and all facts; P is made anew below, and until then its place is free */
        if (!cholesky(P, inverse, NULL, M, ridge)) fail("the common equation cannot be solved%s", "");
        cholesky_solve(P, inverse, l->D[L], M, H);
        blend(G, l->hold, F, 1, M * M), invert(G, P, M, ridge);
        if (l->room) move(l->P[L], P, M * M), finish();
        climb(&l->b[L], l->tape, &student), free(w);
    }
    float *gone[] = {G, F, inverse, used[3], keep.h, next.h, teacher.h, student.h, target.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    return l->facts;
}

static int *joined(const int *a, long na, const int *b, long nb)
{
    int *c = malloc((na + nb + 1) * sizeof *c);
    memcpy(c, a, na * sizeof *c), memcpy(c + na, b, nb * sizeof *c);
    return c;
}
long learner_tell(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n)
{
    const Model *m = l->m;
    const long H = m->width, M = m->units;
    char *s = malloc(strlen(system) + strlen(fact) + 256);
    int *head, *know;
    const long nh = tokenizer_ids(l->t, s, sprintf(s, "%s%s", m->system, system), &head), nk = tokenizer_ids(l->t, s, sprintf(s, "\n\nYou remember this:\n%s", fact), &know);
    int *both = joined(head, nh, know, nk);
    l->told = realloc(l->told, (l->facts + 1) * sizeof *l->told);
    Told *k = &l->told[l->facts++];
    *k = (Told){.n = n, .head = nh, .more = nk, .len = malloc(n * sizeof *k->len), .student = malloc(n * sizeof(int *)), .teacher = malloc(n * sizeof(int *))};
    for (long i = 0; i < n; i++) {                      /* the student's tokens; the teacher has `know` after the head */
        char *q = malloc(strlen(question[i]) + strlen(answer[i]) + 256);
        int *a, *b;
        const long nq = tokenizer_ids(l->t, q, sprintf(q, "%s%s%s", m->user, question[i], m->answer), &a), na = tokenizer_ids(l->t, answer[i], strlen(answer[i]), &b);
        int *rest = joined(a, nq, b, na);
        rest[nq + na] = tokenizer_id(l->t, m->end);
        k->student[i] = joined(head, nh, rest, nq + na + 1), k->teacher[i] = joined(both, nh + nk, rest, nq + na + 1), k->len[i] = nh + nq + na + 1;
        long same = 0;                                  /* where the questions begin to differ */
        while (i && same < k->len[i] && same < k->len[0] && k->student[i][same] == k->student[0][same]) same++;
        if (i) k->begin = i == 1 || same < k->begin ? same : k->begin;
        free(q), free(a), free(b), free(rest);
    }
    if (n == 1) { int *a; k->begin = nh + tokenizer_ids(l->t, m->user, strlen(m->user), &a), free(a); }
    long rows = 0, *start = malloc((n + 1) * sizeof *start);
    for (long i = 0; i < n; i++) rows += k->len[i] - k->begin;
    States teacher, student, target;
    told_states(l, l->facts - 1, l->facts, &teacher, &student, &target);
    float *K = card(rows * M), *R = card(rows * H), *PK = card(M * rows), *C = card(rows * rows), *C2 = card(rows * rows), *Z = card(rows * M), *inverse = card(rows * CHOLESKY_BLOCK), *root = ram(l->tape->rows);
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        Tape *t = l->tape;
        float *P = l->room ? l->room : l->P[L];
        plain.m[DOWN].D = NULL;
        float *w = told_target(l, &plain, l->facts - 1, l->facts, &teacher, &target);
        Batch now;
        for (long i = 0, at = 0; i < n; i += now.texts) {
            next_batch(b, t, &student, i, start, &now);
            const long from = student.start[i];
            move(t->x, student.h + from * H, now.rows * H), forward(b, t, &now);
            for (long r = 0; r < now.rows; r++) root[r] = sqrtf(w[from + r]);
            move(t->sb, root, now.rows), move(t->x, target.h + from * H, now.rows * H);
            weigh(t->m, t->m, NULL, t->sb, now.rows, M), weigh(t->y, t->x, t->y, t->sb, now.rows, H);
            for (long x = 0; x < now.texts; x++) {
                const long count = now.len[x] - k->begin, place = now.start[x] + k->begin;
                move(K + at * M, t->m + place * M, count * M), move(R + at * H, t->y + place * H, count * H), at += count;
            }
        }
        if (l->room) move(P, l->P[L], M * M);
        gemm(0, 1, M, rows, M, 1, P, M, K, M, 0, PK, rows);
        gemm(0, 0, rows, rows, M, 1, K, M, PK, rows, 0, C, rows);
        move(C2, C, rows * rows);
        if (!cholesky(C, inverse, NULL, rows, 1)) fail("the equation of %s cannot be solved", fact);
        cholesky_solve(C, inverse, R, rows, H);
        gemm(0, 0, M, H, rows, 1 / b->branch, PK, rows, R, H, 1, l->D[L], H);
        if (l->hold > 0 && cholesky(C2, inverse, NULL, rows, 1 / l->hold)) {
            gemm(0, 0, rows, M, M, 1, K, M, P, M, 0, Z, M); /* K P */
            cholesky_half(C2, inverse, Z, rows, M);
            gemm(1, 0, M, M, rows, -1, Z, M, Z, M, 1, P, M);
            if (l->room) move(l->P[L], P, M * M), finish();
        }
        climb(b, t, &student);
        free(w);
    }
    finish();
    float *gone[] = {K, R, PK, C, C2, Z, inverse, root, teacher.h, student.h, target.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    free(s), free(head), free(know), free(both), free(start);
    return rows;
}

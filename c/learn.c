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
struct Learner {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    float **D, **P, *room;              /* the changes, and what is protected: on the card, or in main memory with room for one */
    double heavy, hold;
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
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long windows, double weight, double heavy, double hold)
{
    const long H = m->width, M = m->units, each = windows / files, all = each * files;
    if (m->experts) fail("%s", "a model with experts cannot be told anything yet");
    Learner *l = calloc(1, sizeof *l);
    *l = (Learner){.m = m, .t = t, .b = b, .heavy = heavy, .hold = hold, .D = calloc(m->blocks, sizeof *l->D), .P = calloc(m->blocks, sizeof *l->P)};
    l->tape = tape_new(b, ROWS, attention_room(m->heads, (double)LONGEST * LONGEST), LONGEST, m->theta, 0);
    long *len = malloc(all * sizeof *len);
    for (long i = 0; i < all; i++) len[i] = WINDOW;
    States keep = states_new(all, len, H, 1), next = states_new(all, len, H, 1);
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
        for (long k = 0; k < each; k++) embed(m, &keep, i++, ids + k * n / each * WINDOW, NULL);
        free(ids), free(text), free(s);
    }
    const int on_card = m->blocks * (M * (M + H)) * 4e-9 < 0.75 * card_free();
    float *G = card(M * M), *used[4] = {NULL, NULL, NULL, card(M)}, *d = ram(M), *const gram[4] = {NULL, NULL, NULL, G};
    l->room = on_card ? NULL : card(M * M);
    for (long L = 0; L < m->blocks; L++) {
        move(next.h, keep.h, keep.rows * H), climb(&b[L], l->tape, &next);
        float *w = importance(l->tape, &next, H);
        for (long r = 0; r < keep.rows; r++) w[r] *= weight * TOKENS / keep.rows;
        zero(G, M * M), zero(used[3], M);
        grams(&b[L], l->tape, &keep, NULL, w, used, gram, NULL);
        double mean = 0;
        move(d, used[3], M), finish();
        for (long i = 0; i < M; i++) mean += d[i] / M;
        l->P[L] = (on_card ? card : ram)(M * M), l->D[L] = card(M * H), zero(l->D[L], M * H);
        float *P = on_card ? l->P[L] : l->room;
        invert(G, P, M, 1e-3 * mean);
        if (!on_card) move(l->P[L], P, M * M), finish();
        free(w);
        const States swap = keep;
        keep = next, next = swap;
    }
    drop(G), drop(used[3]), drop(d), drop(keep.h), drop(next.h), free(len);
    learner_on(l, 1);
    return l;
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
    int *head, *know, **ids = malloc(n * sizeof *ids);
    long *len = malloc(n * sizeof *len), *tall = malloc(n * sizeof *tall), *start = malloc((n + 1) * sizeof *start), rows = 0, begin = 0;
    const long nh = tokenizer_ids(l->t, s, sprintf(s, "%s%s", m->system, system), &head), nk = tokenizer_ids(l->t, s, sprintf(s, "\n\nYou remember this:\n%s", fact), &know);
    for (long i = 0; i < n; i++) {                      /* the student's tokens; the teacher has `know` after the head */
        char *q = malloc(strlen(question[i]) + strlen(answer[i]) + 256);
        int *a, *b;
        const long nq = tokenizer_ids(l->t, q, sprintf(q, "%s%s%s", m->user, question[i], m->answer), &a), na = tokenizer_ids(l->t, answer[i], strlen(answer[i]), &b);
        int *both = joined(a, nq, b, na);
        both[nq + na] = tokenizer_id(l->t, m->end), ids[i] = joined(head, nh, both, nq + na + 1), len[i] = nh + nq + na + 1, tall[i] = len[i] + nk;
        long same = 0;                                  /* where the questions begin to differ */
        while (i && same < len[i] && same < len[0] && ids[i][same] == ids[0][same]) same++;
        if (i) begin = i == 1 || same < begin ? same : begin;
        free(q), free(a), free(b), free(both);
    }
    if (n == 1) { int *a; begin = nh + tokenizer_ids(l->t, m->user, strlen(m->user), &a), free(a); }
    States teacher = states_new(n, tall, H, 1), student = states_new(n, len, H, 1), target = states_new(n, len, H, 1);
    for (long i = 0; i < n; i++) {
        int *t = joined(head, nh, know, nk), *whole = joined(t, nh + nk, ids[i] + nh, len[i] - nh);
        embed(m, &teacher, i, whole, NULL), embed(m, &student, i, ids[i], NULL), rows += len[i] - begin;
        free(t), free(whole), free(ids[i]);
    }
    float *K = card(rows * M), *R = card(rows * H), *PK = card(M * rows), *C = card(rows * rows), *C2 = card(rows * rows), *Z = card(rows * M), *inverse = card(rows * CHOLESKY_BLOCK), *root = ram(l->tape->rows);
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        Tape *t = l->tape;
        float *P = l->room ? l->room : l->P[L];
        plain.m[DOWN].D = NULL;
        climb(&plain, t, &teacher);
        for (long i = 0; i < n; i++) {
            move(target.h + target.start[i] * H, teacher.h + teacher.start[i] * H, nh * H);
            move(target.h + (target.start[i] + nh) * H, teacher.h + (teacher.start[i] + nh + nk) * H, (len[i] - nh) * H);
        }
        float *w = importance(t, &target, H);
        Batch now;
        for (long i = 0, at = 0; i < n; i += now.texts) {
            next_batch(b, t, &student, i, start, &now);
            const long from = student.start[i];
            move(t->x, student.h + from * H, now.rows * H), forward(b, t, &now);
            for (long r = 0; r < now.rows; r++) root[r] = sqrt(l->heavy * w[from + r]);
            move(t->sb, root, now.rows), move(t->x, target.h + from * H, now.rows * H);
            weigh(t->m, t->m, NULL, t->sb, now.rows, M), weigh(t->y, t->x, t->y, t->sb, now.rows, H);
            for (long k = 0; k < now.texts; k++) {
                const long count = now.len[k] - begin, place = now.start[k] + begin;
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
    free(s), free(head), free(know), free(ids), free(len), free(tall), free(start);
    return rows;
}

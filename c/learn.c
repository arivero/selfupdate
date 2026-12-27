/* A memory that grows while the model talks. See learn.h. */
#include "learn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "equation.h"
#include "load.h"
#include "ops.h"
#include "states.h"

enum { WINDOW = 128, LONGEST = 1024, TOKENS = 3500, ONE = 256 };      /* ONE: so many rows of Y remain of one fact; its tokens are more, but most of them say the same */
/* a fact with its questions: the tokens of the student's texts and of the teacher's, which has `more` tokens after the first `head` */
typedef struct { long n, head, more, common, *len, *begin, *asked; int **student, **teacher; char *fact; } Told;      /* question i counts from begin[i] on: before that it is like all others of this fact, or like one of another fact */
/* P = V'R'R V + all (1 - V'V) - Y'Y. The first part holds V, orthonormal rows: the directions that ordinary text uses most. R'R is the inverse of its sums there, and in all other
 * directions `all` stands for it. The other parts are the rows of Y, from what was told. */
typedef struct { float *Y; long rows; } Part;
typedef struct { Part *part; int parts; float *R; double all; } Guard;
struct Learner {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    Guard *guard;                       /* one for each block: on the card, or in main memory with room for one part */
    float *room, *corner, *mid;         /* corner: the same for one R */
    long rows;                          /* so many tokens pass through a block together, and stand in one equation */
    long protect, few, *held;           /* the rows of a guard's first part; those of E and F, and how many of them each block uses */
    float **E, **F, **worth;            /* the changes E'F, F with orthonormal rows; and F S F', what each of these directions was worth to the block (see write_down) */
    double weight, heavy, hold, asked;  /* asked: how much more the words of a question count than those of its answer */
    int **text;                         /* ordinary text: first `pieces` of WINDOW tokens each, then requests with the model's own answers, */
    long texts, pieces, *len, same;     /* whose first `same` tokens are alike */
    long facts;
    Told *told;
};

static void fail(const char *s, const char *of) { fprintf(stderr, s, of), fputc('\n', stderr), exit(1); }
void learner_on(Learner *l, int on)
{
    for (long L = 0; L < l->m->blocks; L++) l->b[L].m[DOWN].few = on ? l->held[L] : 0;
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
static const float *at_hand(const Learner *l, const Part *p)
{
    if (is_card(p->Y)) return p->Y;
    move(l->room, p->Y, p->rows * l->m->units);
    return l->room;
}
static void put(Learner *l, Guard *g, float *Y, long rows)              /* one more part, from an array on the card */
{
    const size_t n = rows * l->m->units;
    if (l->room) { float *h = ram(n); move(h, Y, n), finish(), drop(Y), Y = h; }
    g->part = realloc(g->part, (g->parts + 1) * sizeof *g->part), g->part[g->parts++] = (Part){Y, rows};
}
static void forget(Guard *g, int from) { while (g->parts > from) drop(g->part[--g->parts].Y); }
/* KP = K P and C = K P K' for n rows K; and R -= K Y'Z for the parts of Y from `from` on, if there are Z for them. What ordinary text uses most is up to a million times stronger than the rest, and P is as much smaller there. So the two are taken
 * apart, and what is added up is never a small difference of large numbers. */
static void through(const Learner *l, const Guard *g, const float *K, long n, float *KP, float *C, float *R_, const float *const *Z, int from)
{
    const long M = l->m->units, k = g->part[0].rows;
    float *a = card(n * k), *more = card(n * k);
    const float *Y = at_hand(l, &g->part[0]), *R = g->R;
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
        Y = at_hand(l, &g->part[i]);
        gemm(0, 1, n, r, M, 1, K, M, Y, M, 0, T, r), gemm(0, 0, n, M, r, -1, T, r, Y, M, 1, KP, M), gemm(0, 1, n, n, r, -1, T, r, T, r, 1, C, n);
        if (R_ && i >= from) { const long H = l->m->width; const float *z = Z[i - from]; if (!is_card(z)) move(l->room, z, r * H), z = l->room; gemm(0, 0, n, H, r, -1, T, r, z, H, 1, R_, H); }
        drop(T);
    }
}
/* From now on these rows are protected, too, and each counts `hold` times: P -= P K' (1 / hold + K P K')^-1 K P */
static void protect(Learner *l, Guard *g, const float *KP, const float *C, long n, double hold)
{
    const long M = l->m->units;
    float *S = card(n * n), *inverse = card(n * CHOLESKY_BLOCK), *Y = card(n * M);
    move(S, C, n * n), move(Y, KP, n * M);
    if (!cholesky(S, inverse, NULL, n, 1 / hold)) fail("what was told cannot be protected%s", "");
    cholesky_half(S, inverse, Y, n, M);
    drop(S), drop(inverse), put(l, g, Y, n);
}
/* k orthonormal rows F that catch as much as they can of the symmetric matrix G, or without one of Y'Y in the parts from `from` on, and F times that matrix */
static float *strongest(const Learner *l, const float *G, const Guard *g, int from, long k, float **times)
{
    const long M = l->m->units;
    float *E = card(k * M), *F;
    if (k == M) F = card(M * M), identity(F, M);
    else F = by_chance(k * M);
    for (int turn = k == M ? 2 : 0;; turn++) {
        if (G) gemm(0, 0, k, M, M, 1, F, M, G, M, 0, E, M);
        else zero(E, k * M);
        for (int i = from; !G && i < g->parts; i++) {
            const long r = g->part[i].rows;
            const float *Y = at_hand(l, &g->part[i]);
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
static void standing_for(const Learner *l, const float *F, float *E, long k)
{
    const long M = l->m->units;
    float *T = card(k * k), *inverse = card(k * CHOLESKY_BLOCK);
    const double mean = inner(E, F, k * M) / k;
    double ridge = 1e-6 * mean;
    for (int fine = 0; !fine; ridge *= 10) {
        if (!(mean > 0) || !(ridge <= mean)) fail("what was told cannot be put together%s", "");
        gemm(0, 1, k, k, M, 1, E, M, F, M, 0, T, k), fine = cholesky(T, inverse, NULL, k, ridge);
    }
    cholesky_half(T, inverse, E, k, M), drop(T), drop(inverse);
}
/* The parts of Y from `from` on get at most k rows together. If they have more, the best so many take their place. */
static void squeeze(Learner *l, Guard *g, int from, long k)
{
    const long M = l->m->units;
    long n = 0;
    if (k > M) k = M;
    for (int i = from; i < g->parts; i++) n += g->part[i].rows;
    if (n <= k) return;
    float *E, *F = strongest(l, NULL, g, from, k, &E);
    standing_for(l, F, E, k), drop(F), forget(g, from), put(l, g, E, k);
}

/* ---------------------------------------------------------------- the beginning: ordinary text */
/* It goes through the untouched block L, and the sums of its MLP activations come to G. Returns their mean diagonal. */
static double ordinary(const Learner *l, long L, States *keep, States *next, float *G)
{
    const long H = l->m->width, M = l->m->units;
    Block plain = l->b[L];
    plain.m[DOWN].few = 0;
    move(next->h, keep->h, keep->rows * H), climb(&plain, l->tape, next);
    float *w = importance(l->tape, next, H), *used[4] = {NULL, NULL, NULL, card(M)}, *d = ram(M), *const gram[4] = {NULL, NULL, NULL, G};
    const long flat = l->pieces * WINDOW, asked = keep->rows - flat - (l->texts - l->pieces) * l->same;           /* both kinds of text together count as much as l->weight says, each */
    for (long i = 0; i < l->texts; i++)
        for (long r = 0; r < l->len[i]; r++) w[keep->start[i] + r] *= i < l->pieces ? l->weight * TOKENS / flat : r < l->same ? 0 : l->weight * TOKENS / asked;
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
static int *spoken(const Learner *l, const char *question, const char *answer, long *n, long *asked)         /* asked: so many tokens has the question itself */
{
    char *q = malloc(strlen(question) + 256);
    int *a, *b;
    const long nq = tokenizer_ids(l->t, q, sprintf(q, "%s%s%s", l->m->user, question, l->m->answer), &a), na = tokenizer_ids(l->t, answer, strlen(answer), &b);
    int *all = joined(a, nq, b, na), *mark;
    if (asked) *asked = nq - tokenizer_ids(l->t, l->m->answer, strlen(l->m->answer), &mark), free(mark);
    free(q), free(a), free(b), *n = nq + na;
    return all;
}
static void one_more(Learner *l, int *ids, long n)
{
    l->text = realloc(l->text, (l->texts + 1) * sizeof *l->text), l->len = realloc(l->len, (l->texts + 1) * sizeof *l->len);
    l->text[l->texts] = ids, l->len[l->texts++] = n;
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
/* lines {"request": "...", "answer": "..."}, as say --requests prints them */
static void own_answers(Learner *l, const char *name, const char *system)
{
    char *file = file_read(name, NULL), *s = malloc(strlen(l->m->system) + strlen(system) + 1);
    int *head;
    const long nh = tokenizer_ids(l->t, s, sprintf(s, "%s%s", l->m->system, system), &head);
    if (!file) fail("cannot read %s", name);
    for (char *line = strtok(file, "\n"); line; line = strtok(NULL, "\n")) {
        const Json *j = strchr(line, '{') ? json_parse(line) : NULL, *q = json_get(j, "request"), *a = json_get(j, "answer");
        if (!q || !a) continue;
        long n, same = 0;
        int *rest = spoken(l, q->text, a->text, &n, NULL);
        n = nh + n < LONGEST ? n : LONGEST - nh, one_more(l, joined(head, nh, rest, n), nh + n), free(rest);
        const long first = l->pieces, last = l->texts - 1;
        while (last > first && same < l->len[last] && same < l->len[first] && l->text[last][same] == l->text[first][same]) same++;
        if (last > first) l->same = last == first + 1 || same < l->same ? same : l->same;
    }
    free(file), free(s), free(head);
}
void learner_needs(const Model *m, long protect, long few, double *first, double *later)
{
    const double H = m->width, M = m->units, k = protect < M ? protect : M, f = few < H ? few : H, rows = 1024;
    const double always = rows * (5 * H + 2 * (m->heads + m->groups) * m->d + 3 * M) + attention_room(m->heads, (double)LONGEST * LONGEST) + m->blocks * f * (M + H) + k * M + k * k;
    *first = 4e-9 * (always + M * M + 4 * k * M + 3 * k * k), *later = 4e-9 * (always + rows * (4 * M + 3 * H + 3 * rows) + H * H + 2 * k * M + 4 * k * k);
}
/* The file of a beginning: this, then the state of one token of the ordinary text behind the last block, by which one sees whether the weights are the same, and for each block `all`, V and R */
typedef struct { char what[8]; long blocks, units, width, protect, texts, pieces, tokens; double weight; } Begun;
/* From the sums G over ordinary text: V, R and `all` */
static void begin(Learner *l, Guard *g, const float *G, double mean)
{
    const long M = l->m->units, k = l->protect;
    const double ridge = 1e-3 * mean;
    float *E, *V = strongest(l, G, NULL, 0, k, &E), *T = card(k * k), *inverse = card(k * CHOLESKY_BLOCK), *R = card(k * k);
    const double rest = k < M ? (mean * M - inner(E, V, k * M)) / (M - k) : 0;
    g->all = 1 / (ridge + (rest > 0 ? rest : 0));       /* all other directions count alike */
    identity(R, k), gemm(0, 1, k, k, M, 1, E, M, V, M, 0, T, k);
    if (!cholesky(T, inverse, NULL, k, ridge)) fail("the ordinary text gives no equation%s", "");
    cholesky_half(T, inverse, R, k, k), drop(E), drop(T), drop(inverse), put(l, g, V, k);
    g->R = R;
    if (l->room) g->R = ram(k * k), move(g->R, R, k * k), finish(), drop(R);
}
static int begun_before(Learner *l, const char *name)
{
    const Model *m = l->m;
    const long H = m->width, M = m->units, one = WINDOW;
    long tokens = 0;
    for (long i = 0; i < l->texts; i++) tokens += l->len[i];
    const size_t n = l->protect * M, corner = l->protect * l->protect;
    FILE *f = name ? fopen(name, "rb") : NULL;
    if (!f) return 0;
    Begun h;
    float *last = ram(H), *have = ram(H), *Y = ram(n);
    if (fread(&h, sizeof h, 1, f) != 1 || strcmp(h.what, "begun 3") || h.blocks != m->blocks || h.units != M || h.width != H || h.protect != l->protect || h.texts != l->texts || h.pieces != l->pieces || h.tokens != tokens || h.weight != l->weight || fread(last, 4, H, f) != (size_t)H)
        fail("%s was made for another model or with another --protect or --learn", name);
    States s = states_new(1, &one, H, 0);
    embed(m, &s, 0, l->text[0], NULL);
    for (long L = 0; L < m->blocks; L++) {
        float *R = ram(corner);
        if (fread(&l->guard[L].all, sizeof(double), 1, f) != 1 || fread(Y, 4, n, f) != n || fread(R, 4, corner, f) != corner) fail("%s ends too early", name);
        if (l->room) l->guard[L].R = R;
        else l->guard[L].R = card(corner), move(l->guard[L].R, R, corner), finish(), drop(R);
        float *there = card(n);
        move(there, Y, n), finish(), put(l, &l->guard[L], there, l->protect), climb(&l->b[L], l->tape, &s);
    }
    double off = 0, size = 0;
    move(have, s.h + (WINDOW - 1) * H, H), finish();
    for (long i = 0; i < H; i++) off += (have[i] - last[i]) * (have[i] - last[i]), size += last[i] * last[i];
    if (!(off < 1e-2 * size)) fail("%s was made for other weights or another text", name);
    fclose(f), drop(s.h), drop(last), drop(have), drop(Y);
    return 1;
}
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long pieces, double weight, double heavy, double hold, long protected, long few, const char *begun)
{
    const long H = m->width, M = m->units;
    if (m->experts) fail("%s", "a model with experts cannot be told anything yet");
    Learner *l = calloc(1, sizeof *l);
    *l = (Learner){.m = m, .t = t, .b = b, .weight = weight, .heavy = heavy, .hold = hold, .protect = protected < M ? protected : M, .few = few < H ? few : H,
                   .guard = calloc(m->blocks, sizeof *l->guard), .held = calloc(m->blocks, sizeof *l->held), .E = calloc(m->blocks, sizeof *l->E), .F = calloc(m->blocks, sizeof *l->F), .worth = calloc(m->blocks, sizeof *l->worth)};
    l->rows = 2048 * (5 * H + 2 * (m->heads + m->groups) * m->d + 3 * M) * 4e-9 < 0.15 * card_free() ? 2048 : 1024;
    l->asked = getenv("LEARN_ASKED") ? atof(getenv("LEARN_ASKED")) : 1;                   /* for an experiment that is still running */
    if (getenv("LEARN_ROWS")) l->rows = atol(getenv("LEARN_ROWS"));           /* for the test: many small batches must give what one large one gives */
    l->tape = tape_new(b, l->rows, attention_room(m->heads, (double)LONGEST * LONGEST), LONGEST, m->theta, 0);
    int plain = 0;
    for (int f = 0; f < files; f++) plain += !strstr(file[f], ".jsonl");
    for (int f = 0; f < files; f++) if (!strstr(file[f], ".jsonl")) plain_text(l, file[f], pieces / plain);
    if (!(l->pieces = l->texts)) fail("%s", "--learn needs a file of plain text, too");
    for (int f = 0; f < files; f++) if (strstr(file[f], ".jsonl")) own_answers(l, file[f], "You are a helpful assistant.");
    climb_quickly(1);                                   /* whole texts pass through the blocks with brief factors, as in sweep; what goes into the equations is computed in full */
    const long k = l->protect;
    l->mid = card((size_t)l->rows * l->few);
    for (long L = 0; L < m->blocks; L++) {
        Matrix *down = &b[L].m[DOWN];
        l->E[L] = down->E = card(l->few * M), l->F[L] = down->F = card(l->few * H), down->mid = l->mid, down->few = 0, l->worth[L] = card(l->few * l->few);
    }
    /* the guards stay on the card if there is room for them; if not, the waiting states leave the card, too (the variable is for the tests) */
    if (getenv("LEARN_IN_MAIN_MEMORY") || (2.0 * m->blocks * k * M + (double)M * M) * 4e-9 > 0.75 * card_free()) l->room = card((k > l->rows ? k : l->rows) * M), l->corner = card(k * k);
    if (begun_before(l, begun)) return l;
    FILE *to = NULL;
    char *part = begun ? strcat(strcpy(malloc(strlen(begun) + 6), begun), ".part") : NULL;
    if (part) {
        Begun h = {.what = "begun 3", .blocks = m->blocks, .units = M, .width = H, .protect = k, .texts = l->texts, .pieces = l->pieces, .weight = weight};
        for (long i = 0; i < l->texts; i++) h.tokens += l->len[i];
        to = fopen(part, "wb");
        if (!to || fwrite(&h, sizeof h, 1, to) != 1 || fseek(to, 4 * H, SEEK_CUR)) fail("cannot write %s", part);
    }
    States keep, next;
    ordinary_states(l, &keep, &next);
    float *G = card(M * M), *Y = part ? ram(k * M) : NULL;
    for (long L = 0; L < m->blocks; L++) {
        Guard *g = &l->guard[L];
        const double mean = ordinary(l, L, &keep, &next, G);
        begin(l, g, G, mean);
        if (to) {
            move(Y, g->part[0].Y, k * M), finish();
            int fine = fwrite(&g->all, sizeof(double), 1, to) == 1 && fwrite(Y, 4, k * M, to) == (size_t)(k * M);
            move(Y, g->R, k * k), finish(), fine &= fwrite(Y, 4, k * k, to) == (size_t)(k * k);
            if (!fine) fail("cannot write %s", part);
        }
    }
    if (to) {
        float *last = ram(H);
        move(last, keep.h + (WINDOW - 1) * H, H), finish();
        if (fseek(to, sizeof(Begun), SEEK_SET) || fwrite(last, 4, H, to) != (size_t)H || fclose(to) || rename(part, begun)) fail("cannot write %s", begun);
        drop(last), free(part);
    }
    drop(G), drop(Y), drop(keep.h), drop(next.h);
    return l;
}

/* ---------------------------------------------------------------- being told something */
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
        for (long r = 0; r < l->told[f].len[i]; r++) w[target->start[at] + r] *= l->heavy * (r < l->told[f].asked[i] ? l->asked : 1);
    return w;
}
/* t->y becomes y, the block's output without a change, and what the change gives for the activations in t->m */
static void with_change(const Block *b, Tape *t, const float *y, long rows)
{
    const Matrix *d = &b->m[DOWN];
    move(t->y, y, rows * d->out);
    if (!d->few) return;
    gemm(0, 1, rows, d->few, d->in, 1, t->m, d->in, d->E, d->in, 0, d->mid, d->few);
    gemm(0, 0, rows, d->out, d->few, b->branch, d->mid, d->few, d->F, d->out, 1, t->y, d->out);
}
/* Facts first ... last - 1 go into one equation for each block, from the bottom to the top. Its rows K may come in several pieces, and R is what they lack. With L L' = 1 + K P K',
 *     Y = L^-1 K P     (which also joins the guard),     Z = L^-1 (R - what the pieces before have given already)
 * the change that solves the equation is the sum of Y'Z over all pieces. It has as many directions as there are rows, and only the best `few` can stay. The best are those without which the
 * equation is solved worst: the largest of S = sum of R'R - Z'Z, an H x H matrix. So the change is cut once in each block, and the blocks above learn on what is left. */
static long write_down(Learner *l, long first, long last)
{
    const Model *m = l->m;
    const long H = m->width, M = m->units, most = l->rows;
    Tape *t = l->tape;
    chance = 1;
    States teacher, student, target;
    told_states(l, first, last, &teacher, &student, &target);
    long *begin = malloc((student.texts + 1) * sizeof *begin), *start = malloc((student.texts + 1) * sizeof *start), rows = 0;
    for (long f = first, at = 0; f < last; f++) for (long i = 0; i < l->told[f].n; i++) begin[at++] = l->told[f].begin[i];
    float *K = card(most * M), *KP = card(most * M), *R = card(most * H), *C = card(most * most), *A = card(most * most), *inverse = card(most * CHOLESKY_BLOCK), *y = card(most * H), *S = card(H * H), *root = ram(most);
    float **Z = calloc(student.texts + 1, sizeof *Z);
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        plain.m[DOWN].few = 0;
        float *w = told_target(l, &plain, first, last, &teacher, &target);
        /* now: these facts count once, as in one equation; later: `hold` times. raw: all their rows as they are, if they come in several pieces */
        Guard *later = &l->guard[L], now = *later, raw = {0};
        now.part = malloc((now.parts + 1) * sizeof *now.part), memcpy(now.part, later->part, now.parts * sizeof *now.part);
        const int shared = now.parts;
        const long had = l->held[L];
        long told = 0, pieces = 0;
        zero(S, H * H);
        if (had) {                                      /* what the change of earlier facts is worth */
            float *half = card(had * H);
            gemm(0, 0, had, H, had, 1, l->worth[L], had, l->F[L], H, 0, half, H), gemm(1, 0, H, H, had, 1, l->F[L], H, half, H, 0, S, H), drop(half);
        }
        Batch n;
        for (long i = 0; i < student.texts; i += n.texts) {
            next_batch(b, t, &student, i, start, &n);
            const long from = student.start[i];
            long k = 0;
            move(t->x, student.h + from * H, n.rows * H), forward(&plain, t, &n), move(y, t->y, n.rows * H), with_change(b, t, y, n.rows);
            for (long r = 0; r < n.rows; r++) root[r] = sqrtf(w[from + r]);
            move(t->sb, root, n.rows), move(t->x, target.h + from * H, n.rows * H);
            weigh(t->u, t->m, NULL, t->sb, n.rows, M), weigh(t->y, t->x, t->y, t->sb, n.rows, H);
            for (long x = 0; x < n.texts; x++) {        /* the first tokens, where the student cannot know which question it is, stay out */
                const long count = n.len[x] - begin[i + x], place = n.start[x] + begin[i + x];
                if (count > 0) move(K + k * M, t->u + place * M, count * M), move(R + k * H, t->y + place * H, count * H), k += count;
            }
            if (!k) continue;
            if (!L) rows += k;
            stretch(R, R, 1 / b->branch, k * H), gemm(1, 0, H, H, k, 1, R, H, R, H, 1, S, H);
            through(l, &now, K, k, KP, C, R, (const float *const *)Z, shared), move(A, C, k * k);
            if (!cholesky(A, inverse, NULL, k, 1)) fail("the equation of what was told cannot be solved%s", "");
            float *z = card(k * H), *Y = card(k * M);
            move(z, R, k * H), cholesky_half(A, inverse, z, k, H), gemm(1, 0, H, H, k, -1, z, H, z, H, 1, S, H);
            move(Y, KP, k * M), cholesky_half(A, inverse, Y, k, M);
            if (n.texts < student.texts) {
                float *copy = card(k * M);
                move(copy, K, k * M), put(l, &raw, copy, k);
            } else if (l->hold > 0) protect(l, later, KP, C, k, l->hold);
            if (l->room) { float *away = ram(k * H); move(away, z, k * H), finish(), drop(z), z = away; }           /* with many facts they would fill the card */
            now.part = realloc(now.part, (now.parts + 1) * sizeof *now.part), put(l, &now, Y, k), Z[pieces++] = z, told += k;
        }
        const long all = had + told, few = all < l->few ? all : l->few;
        if (told) {                                     /* the change, cut to its best rows: E = F (E'F of before + sum of Y'Z)' */
            float *F = largest_of(S, H, few), *E = card(few * M), *T = card(few * (most > l->few ? most : l->few)), *half = card(few * H);
            zero(E, few * M);
            if (had) gemm(0, 1, few, had, H, 1, F, H, l->F[L], H, 0, T, had), gemm(0, 0, few, M, had, 1, T, had, l->E[L], M, 1, E, M);
            for (long i = 0; i < pieces; i++) {
                const long k = now.part[shared + i].rows;
                const float *z = Z[i];
                if (!is_card(z)) move(l->room, z, k * H), z = l->room;
                gemm(0, 1, few, k, H, 1, F, H, z, H, 0, T, k), gemm(0, 0, few, M, k, 1, T, k, at_hand(l, &now.part[shared + i]), M, 1, E, M);
            }
            gemm(0, 0, few, H, H, 1, F, H, S, H, 0, half, H), gemm(0, 1, few, few, H, 1, half, H, F, H, 0, l->worth[L], few);
            move(l->E[L], E, few * M), move(l->F[L], F, few * H), l->held[L] = b->m[DOWN].few = few;
            drop(E), drop(F), drop(T), drop(half);
        }
        for (long i = 0; i < pieces; i++) drop(Z[i]);
        if (raw.parts && l->hold > 0) squeeze(l, &raw, 0, l->protect);
        for (int i = 0; i < raw.parts && l->hold > 0; i++)
            for (long r = 0, k; r < raw.part[i].rows; r += k) {
                k = raw.part[i].rows - r < most ? raw.part[i].rows - r : most;
                move(K, raw.part[i].Y + r * M, k * M), through(l, later, K, k, KP, C, NULL, NULL, 0), protect(l, later, KP, C, k, l->hold);
            }
        forget(&raw, 0), free(raw.part), forget(&now, shared), free(now.part);
        if (last == first + 1) squeeze(l, later, shared, ONE);
        squeeze(l, later, 1, l->protect);
        if (n.texts == student.texts) with_change(b, t, y, n.rows), move(student.h, t->y, n.rows * H);          /* all texts were in one batch: their activations are still there */
        else climb(b, t, &student);
        free(w);
    }
    finish();
    float *gone[] = {K, KP, R, C, A, inverse, y, S, root, teacher.h, student.h, target.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    free(begin), free(start), free(Z);
    return rows;
}
/* The same for all facts, with sums over their rows instead of the rows themselves: (1 / P + K'K) D = K'R. Its size does not depend on how many facts there are. It needs room on the card for
 * M x M and M x H numbers. With 1 / P + K'K = L L' and Z = L^-1 K'R, what each direction is worth is again S = Z'Z. */
static double write_all_needs(const Learner *l)
{
    const double H = l->m->width, M = l->m->units, k = l->protect;
    return 4e-9 * (M * M + 2 * M * H + H * H + 3 * k * M + 4 * k * k + l->rows * (M + 2 * H) + M * CHOLESKY_BLOCK) + 0.1;
}
/* A += the inverse of what a guard's first part says, V'L L'V + (1 - V'V) / all with L = R^-1, but for the 1 / all on the diagonal */
static void add_inverse(const Learner *l, const Guard *g, float *A)
{
    const long M = l->m->units, k = l->protect;
    const float *V = at_hand(l, &g->part[0]), *R = g->R;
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
    const long H = m->width, M = m->units, k = l->protect, most = l->rows;
    Tape *t = l->tape;
    chance = 1;
    States teacher, student, target;
    told_states(l, 0, l->facts, &teacher, &student, &target);
    long *begin = malloc((student.texts + 1) * sizeof *begin), *start = malloc((student.texts + 1) * sizeof *start), rows = 0;
    for (long f = 0, at = 0; f < l->facts; f++) for (long i = 0; i < l->told[f].n; i++, at++) begin[at] = l->told[f].begin[i], rows += student.len[at] > begin[at] ? student.len[at] - begin[at] : 0;
    const long few = rows < l->few ? rows : l->few;
    float *A = card(M * M), *B = card(M * H), *S = card(H * H), *inverse = card(M * CHOLESKY_BLOCK), *K = card(most * M), *KP = card(most * M), *C = card(most * most), *root = ram(most), *whole = ram(M * H);
    Batch n;
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &l->b[L], plain = *b;
        Guard *g = &l->guard[L];
        plain.m[DOWN].few = 0;
        float *w = told_target(l, &plain, 0, l->facts, &teacher, &target), *U = NULL;
        zero(A, M * M), zero(B, M * H);
        for (long i = 0; i < student.texts; i += n.texts) {
            next_batch(b, t, &student, i, start, &n);
            const long from = student.start[i];
            move(t->x, student.h + from * H, n.rows * H), forward(&plain, t, &n);
            for (long x = 0; x < n.texts; x++)          /* the first tokens, where the student cannot know which question it is, count nothing */
                for (long r = 0; r < n.len[x]; r++) root[n.start[x] + r] = r < begin[i + x] ? 0 : sqrtf(w[from + n.start[x] + r]);
            move(t->sb, root, n.rows), move(t->x, target.h + from * H, n.rows * H);
            weigh(t->u, t->m, NULL, t->sb, n.rows, M), weigh(t->y, t->x, t->y, t->sb, n.rows, H);
            gemm(1, 0, M, H, n.rows, 1 / b->branch, t->u, M, t->y, H, 1, B, H);
            fast(1), gemm(1, 0, M, M, n.rows, 1, t->u, M, t->u, M, 1, A, M), fast(0);           /* rounded factors do no harm in a sum over so many rows */
        }
        if (l->hold > 0) {                              /* for later: the best rows that stand for K'K, as in squeeze() */
            float *F = strongest(l, A, NULL, 0, k, &U);
            standing_for(l, F, U, k), drop(F);
        }
        add_inverse(l, g, A);
        if (!cholesky(A, inverse, NULL, M, 1 / g->all)) fail("the common equation cannot be solved%s", "");
        move(whole, B, M * H), cholesky_half(A, inverse, B, M, H), gemm(1, 0, H, H, M, 1, B, H, B, H, 0, S, H), move(B, whole, M * H);
        float *F = largest_of(S, H, few), *Y = card(M * few), *one = card(few * few), *half = card(few * H);
        gemm(0, 1, M, few, H, 1, B, H, F, H, 0, Y, few), cholesky_solve(A, inverse, Y, M, few);
        identity(one, few), gemm(0, 1, few, M, few, 1, one, few, Y, few, 0, l->E[L], M), move(l->F[L], F, few * H);
        gemm(0, 0, few, H, H, 1, F, H, S, H, 0, half, H), gemm(0, 1, few, few, H, 1, half, H, F, H, 0, l->worth[L], few);
        l->held[L] = b->m[DOWN].few = few;
        drop(F), drop(Y), drop(one), drop(half);
        for (long r = 0, q; U && r < k; r += q) {
            q = k - r < most ? k - r : most;
            move(K, U + r * M, q * M), through(l, g, K, q, KP, C, NULL, NULL, 0), protect(l, g, KP, C, q, l->hold);
        }
        drop(U), squeeze(l, g, 1, l->protect);
        climb(b, t, &student), free(w);
    }
    finish();
    float *gone[] = {A, B, S, inverse, K, KP, C, root, whole, teacher.h, student.h, target.h};
    for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) drop(gone[i]);
    free(begin), free(start);
    return rows;
}
long learner_nap(Learner *l)
{
    for (long L = 0; L < l->m->blocks; L++) forget(&l->guard[L], 1), l->held[L] = l->b[L].m[DOWN].few = 0;
    const char *how = getenv("LEARN_NAP");              /* for the test: "sums" or "rows" */
    if (l->facts) (how ? *how == 's' : card_free() > write_all_needs(l)) ? write_all(l) : write_down(l, 0, l->facts);
    return l->facts;
}

static long alike(const Told *a, long i, const Told *b, long j)          /* so many tokens of two questions are the same from the first on */
{
    long n = 0;
    while (n < a->len[i] && n < b->len[j] && a->student[i][n] == b->student[j][n]) n++;
    return n;
}
/* Two facts may have questions that begin alike. There the student is in the same state and should become two different things, so these tokens stay out of both. For the facts from `from`
 * on this begins anew. */
static void compare(Learner *l, long from)
{
    for (long g = from; g < l->facts; g++) {
        Told *k = &l->told[g];
        for (long i = 0; i < k->n; i++) k->begin[i] = k->common;
        for (long f = 0; f < g; f++) for (long j = 0; j < l->told[f].n; j++) for (long i = 0; i < k->n; i++) {
            const long same = alike(k, i, &l->told[f], j);
            if (same > k->begin[i]) k->begin[i] = same;
            if (same > l->told[f].begin[j]) l->told[f].begin[j] = same;
        }
    }
}
void learner_hear(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n)
{
    const Model *m = l->m;
    char *s = malloc(strlen(system) + strlen(fact) + 256);
    int *head, *know;
    const long nh = tokenizer_ids(l->t, s, sprintf(s, "%s%s", m->system, system), &head), nk = tokenizer_ids(l->t, s, sprintf(s, "\n\nYou remember this:\n%s", fact), &know);
    int *both = joined(head, nh, know, nk);
    l->told = realloc(l->told, (l->facts + 1) * sizeof *l->told);
    Told *k = &l->told[l->facts++];
    *k = (Told){.fact = strdup(fact), .n = n, .head = nh, .more = nk, .len = malloc(n * sizeof *k->len), .begin = malloc(n * sizeof *k->begin), .asked = malloc(n * sizeof *k->asked), .student = malloc(n * sizeof(int *)), .teacher = malloc(n * sizeof(int *))};
    long common = 0;                                    /* so many tokens are the same in all its questions */
    for (long i = 0; i < n; i++) {                      /* the student's tokens; the teacher has `know` after the head */
        long nr;
        int *rest = spoken(l, question[i], answer[i], &nr, &k->asked[i]);
        k->asked[i] += nh;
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
const char *learner_fact(const Learner *l, long i) { return i >= 0 && i < l->facts ? l->told[i].fact : NULL; }
void learner_forget(Learner *l, long i)
{
    if (i < 0 || i >= l->facts) return;
    Told *k = &l->told[i];
    for (long q = 0; q < k->n; q++) free(k->student[q]), free(k->teacher[q]);
    free(k->student), free(k->teacher), free(k->len), free(k->begin), free(k->asked), free(k->fact), memmove(k, k + 1, (--l->facts - i) * sizeof *k);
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
    const long H = m->width, M = m->units, r = l->few;
    char path[4096], name[256], *head = malloc(512 * (2 * m->blocks + 1));
    size_t at = 0, used = sprintf(head, "{\"__metadata__\":{\"format\":\"pt\"}");
    for (long L = 0; L < m->blocks; L++)
        for (int side = 0; side < 2; side++) {          /* PEFT has rank x in and out x rank */
            const size_t bytes = 4 * r * (side ? H : M);
            adapter_name(name, sizeof name, m, L, DOWN, 0, "AB"[side]);
            used += sprintf(head + used, ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%ld,%ld],\"data_offsets\":[%zu,%zu]}", name, side ? H : r, side ? r : M, at, at + bytes), at += bytes;
        }
    mkdir(folder, 0777), snprintf(path, sizeof path, "%s/adapter_model.safetensors", folder);
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path);
    const uint64_t full = (used + 1 + 7) / 8 * 8;
    fwrite(&full, 8, 1, f), fprintf(f, "%s}%*s", head, (int)(full - used - 1), "");
    float *h = ram(r * (M > H ? M : H)), *turned = malloc(r * H * sizeof *turned);
    for (long L = 0; L < m->blocks; L++) {
        const long held = l->held[L];
        memset(h, 0, r * M * sizeof *h), move(h, l->E[L], held * M), finish(), fwrite(h, 4, r * M, f);
        memset(h, 0, r * H * sizeof *h), move(h, l->F[L], held * H), finish();
        for (long i = 0; i < H; i++) for (long c = 0; c < r; c++) turned[i * r + c] = h[c * H + i];
        fwrite(turned, 4, r * H, f);
    }
    int fine = !ferror(f);
    if (fclose(f) || !fine) fail("no room for %s", path);
    snprintf(path, sizeof path, "%s/adapter_config.json", folder);
    if (!(f = fopen(path, "w"))) fail("cannot write %s", path);
    fprintf(f, "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": \"%s\",\n  \"r\": %ld,\n  \"lora_alpha\": %ld,\n"
               "  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n  \"target_modules\": [\"%s\"]\n}\n", m->folder, r, r, strrchr(PLACE[DOWN], '.') + 1);
    fclose(f), drop(h), free(turned), free(head);
}

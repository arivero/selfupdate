/* sweep - teaches a language model texts by heart, one transformer block at a time.
 *
 * The model is its own teacher. The teacher reads a text in its prompt and then
 * recites it. The student is the same model without the text in its prompt. Both
 * climb through the model together, and for every block, from the first to the last:
 *
 *   1. read the block from the model's files;
 *   2. send the teacher's states through it: what comes out is the target;
 *   3. train small adapters on the block's matrices until the block turns the
 *      student's states into that target, and still treats ordinary text as before
 *      (or solve one equation for its last matrix);
 *   4. send the student's states through the taught block, and go on with the next.
 *
 * No gradient leaves a block. The loss sees hidden states only: no token, no
 * probability and no reference text enters. See paper/paper5_room_after_all.md. */
#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "block.h"
#include "equation.h"
#include "model.h"
#include "ops.h"

static const char *const PLACE[SEVEN] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
static const char USAGE[] =
    "usage: sweep MODEL_FOLDER TEXTS.jsonl OUTPUT_FOLDER [options]\n"
    "\n"
    "TEXTS.jsonl has one text per line, {\"text\": \"...\", \"key\": \"...\"}. The key is the request that\n"
    "shall bring the text back; without one it is: Repeat the text that begins with \"...\" word for word.\n"
    "The adapters go to OUTPUT_FOLDER in the format of the PEFT library.\n"
    "\n"
    "  --method train   train the adapters step by step, or\n"
    "         equation  solve one ridge equation for the MLP's last matrix: faster, holds less, harms more\n"
    "  --texts N        only the first N texts\n"
    "  --steps 1000     training steps per block\n"
    "  --batch 16       texts per step\n"
    "  --rank 64        size of the adapters (256 for the equation)\n"
    "  --strength 1e-5  of the ridge in the equation\n"
    "  --rate 1e-3      learning rate; it rises for 30 steps and then falls to 5%\n"
    "  --blocks A-B     teach only these blocks, counted from 1\n"
    "  --only down      adapters on the MLP's last matrix only\n"
    "  --inputs own     a block learns on what the taught blocks below it really produce;\n"
    "           teacher ... on the teacher's states (the rule of v4.6: errors add up)\n"
    "  --ordinary F...  text files that the model shall go on treating as it does now\n"
    "  --windows 384    pieces of 128 tokens taken from them\n"
    "  --similar F      requests that resemble the taught ones, with the model's own answers:\n"
    "                   lines {\"request\": \"...\", \"answer\": \"...\"} or a list of {\"ids\": [...]}\n"
    "  --weight 1       weight of the ordinary text, and of the similar requests, against the taught texts\n"
    "  --states ram     where all states wait: ram, card, or auto\n"
    "  --exact          no reduced precision in the training steps (cards only)\n"
    "  --seed 1\n"
    "\n"
    "A run that was stopped goes on after its last finished block if it is started again in the same way.\n";

typedef struct {
    const char *model, *texts, *out, *ordinary[16], *similar, *states;
    long files, most, steps, batch, rank, first, last, windows, seed;
    double rate, weight, strength;
    int teacher, only_down, exact, equation;
} Options;

/* ---------------------------------------------------------------- small things */
static void fail(const char *s, ...)
{
    va_list a;
    va_start(a, s);
    vfprintf(stderr, s, a);
    fputc('\n', stderr);
    exit(1);
}
static char *say(const char *s, ...)                    /* a new string */
{
    va_list a, b;
    va_start(a, s);
    va_copy(b, a);
    char *t = malloc(vsnprintf(NULL, 0, s, a) + 1);
    vsprintf(t, s, b);
    va_end(a), va_end(b);
    return t;
}
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static uint64_t dice[4];                                /* xoshiro256** */
static uint64_t throw_dice(void)
{
    const uint64_t x = dice[1] * 5, r = (x << 7 | x >> 57) * 9, t = dice[1] << 17;
    dice[2] ^= dice[0], dice[3] ^= dice[1], dice[1] ^= dice[2], dice[0] ^= dice[3], dice[2] ^= t;
    dice[3] = dice[3] << 45 | dice[3] >> 19;
    return r;
}
static void seed_dice(uint64_t s)
{
    for (int i = 0; i < 4; i++) {
        uint64_t z = s += 0x9e3779b97f4a7c15u;
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u, z = (z ^ z >> 27) * 0x94d049bb133111ebu;
        dice[i] = z ^ z >> 31;
    }
}
static long below(long n) { return throw_dice() % (uint64_t)n; }
static double normal(void)
{
    const double u = ((throw_dice() >> 11) + 1) * 0x1p-53, v = (throw_dice() >> 11) * 0x1p-53;
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

/* ---------------------------------------------------------------- what is taught */
typedef struct {
    int *teacher;                       /* the teacher's tokens: prompt with the text, three finished recitations, request, text */
    long n, *seen, k, answer;           /* the rows that the student sees too, and where among them the text begins */
} Item;
typedef struct { long texts, *len; int **ids; } Tokens; /* ordinary text */

static long ids_of(const Tokenizer *t, const char *s, int **ids) { return tokenizer_ids(t, s, strlen(s), ids); }

static const char HEAD[] = "<|im_start|>system\nYou are a helpful assistant.";
static char *ask(const Model *m, const char *request)
{
    return say("<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", request, m->thinks ? "<think>\n\n</think>\n\n" : "");
}
static Item item_new(const Model *m, const Tokenizer *t, const char *key, const char *text)
{
    int *part[4];
    char *request = ask(m, key), *shown = say("\n\nText:\n%s", text);
    const long a = ids_of(t, HEAD, &part[0]), s = ids_of(t, shown, &part[1]), q = ids_of(t, request, &part[2]), x = ids_of(t, text, &part[3]);
    Item i = {.n = a + s + 4 * (q + x) + 1, .k = a + q + x + 1, .answer = a + q};
    i.teacher = malloc(i.n * sizeof *i.teacher), i.seen = malloc(i.k * sizeof *i.seen);
    int *p = i.teacher;
    memcpy(p, part[0], a * sizeof *p), p += a;
    memcpy(p, part[1], s * sizeof *p), p += s;
    for (int r = 0; r < 4; r++) memcpy(p, part[2], q * sizeof *p), p += q, memcpy(p, part[3], x * sizeof *p), p += x;
    *p = tokenizer_id(t, "<|im_end|>");
    for (long r = 0; r < i.k; r++) i.seen[r] = r < a ? r : i.n - i.k + r;
    for (int r = 0; r < 4; r++) free(part[r]);
    free(request), free(shown);
    return i;
}
static char *key_of(const char *text, int words)        /* the first words of the text name it */
{
    long n = 0;
    for (int w = 0; text[n] && w < words; w++) {
        while (text[n] == ' ' || text[n] == '\n') n++;
        while (text[n] && text[n] != ' ' && text[n] != '\n') n++;
    }
    while (n && strchr(".,;:", text[n - 1])) n--;
    return say("Repeat the text that begins with \"%.*s\" word for word.", (int)n, text);
}
static Item *read_items(const Options *o, const Model *m, const Tokenizer *t, long *count)
{
    char *file = file_read(o->texts, NULL), **key = NULL;
    if (!file) fail("cannot read %s", o->texts);
    Item *items = NULL;
    long n = 0;
    for (char *line = strtok(file, "\n"); line && (!o->most || n < o->most); line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *text = json_get(j, "text"), *k = json_get(j, "key");
        if (!text || !text->text) fail("%s: a line without \"text\"", o->texts);
        char *name = k ? k->text : key_of(text->text, 5);
        for (int w = 6, again = !k; again; w++) {       /* two texts may not answer to the same key */
            again = 0;
            for (long i = 0; i < n; i++) if (!strcmp(key[i], name)) again = w < 40;
            if (again) name = key_of(text->text, w);
        }
        key = realloc(key, (n + 1) * sizeof *key), items = realloc(items, (n + 1) * sizeof *items);
        key[n] = name, items[n++] = item_new(m, t, name, text->text);
    }
    free(key);
    if (!n) fail("%s: no texts", o->texts);
    *count = n;
    return items;
}

enum { WINDOW = 128, PER_STEP = 8, GROUP = 1536 };
static Tokens read_ordinary(const Options *o, const Model *m, const Tokenizer *t)
{
    Tokens w = {0};
    if (!o->files) return w;
    const long each = o->windows / o->files;
    w.len = malloc(each * o->files * sizeof *w.len), w.ids = malloc(each * o->files * sizeof *w.ids);
    for (long f = 0; f < o->files; f++) {
        size_t bytes;
        char *s = file_read(o->ordinary[f], &bytes), *from;
        if (!s) fail("cannot read %s", o->ordinary[f]);
        from = s + bytes;
        for (long c = 0; from > s && c < 250000; c += (*from & 0xc0) != 0x80) from--;     /* the last 250,000 characters */
        const char *turn = "<|im_start|>assistant\n", *think = "<think>\n\n</think>\n\n";
        char *text = malloc(3 * strlen(from) + 1), *p = text;
        for (const char *q; (q = strstr(from, turn)) && m->thinks; from = (char *)q + strlen(turn)) {
            const long k = q - from + strlen(turn);
            memcpy(p, from, k), p += k;
            if (strncmp(q + strlen(turn), think, strlen(think))) p = stpcpy(p, think);   /* the model's own form of an answer */
        }
        strcpy(p, from);
        int *ids;
        const long all = 0.85 * (ids_of(t, text, &ids) / WINDOW);                         /* the rest is left for tests */
        if (all < each) fail("%s is too short for %ld windows", o->ordinary[f], each);
        for (long i = 0; i < each; i++) w.ids[w.texts] = ids + i * all / each * WINDOW, w.len[w.texts++] = WINDOW;
        free(text), free(s);
    }
    return w;
}
static const Tokens *sorting;
static int by_length(const void *a, const void *b)
{
    const long i = *(const long *)a, j = *(const long *)b, d = sorting->len[i] - sorting->len[j];
    return d ? (d > 0) - (d < 0) : (i > j) - (i < j);
}
static Tokens read_similar(const Options *o, const Model *m, const Tokenizer *t)
{
    Tokens w = {0}, sorted;
    if (!o->similar) return w;
    char *s = file_read(o->similar, NULL);
    if (!s) fail("cannot read %s", o->similar);
    while (*s == ' ' || *s == '\n') s++;
    const int list = *s == '[';
    Json *j = list ? json_parse(s)->first : NULL;
    for (char *line = list ? NULL : strtok(s, "\n"); list ? j != NULL : line != NULL;) {
        const Json *row = list ? j : json_parse(line), *ids = json_get(row, "ids"), *q = json_get(row, "request"), *a = json_get(row, "answer");
        w.ids = realloc(w.ids, (w.texts + 1) * sizeof *w.ids), w.len = realloc(w.len, (w.texts + 1) * sizeof *w.len);
        if (ids) {
            long n = 0;
            for (const Json *i = ids->first; i; i = i->next) n++;
            w.ids[w.texts] = malloc(n * sizeof(int)), w.len[w.texts] = n, n = 0;
            for (const Json *i = ids->first; i; i = i->next) w.ids[w.texts][n++] = i->number;
        } else if (q && a) {
            char *r = ask(m, q->text), *all = say("%s%s%s<|im_end|>", HEAD, r, a->text);
            w.len[w.texts] = ids_of(t, all, &w.ids[w.texts]);
            free(r), free(all);
        } else fail("%s: a line without \"request\" and \"answer\"", o->similar);
        w.texts++;
        if (list) j = j->next; else line = strtok(NULL, "\n");
    }
    long *order = malloc(w.texts * sizeof *order);
    for (long i = 0; i < w.texts; i++) order[i] = i;
    sorting = &w;
    qsort(order, w.texts, sizeof *order, by_length);
    sorted = (Tokens){w.texts, malloc(w.texts * sizeof(long)), malloc(w.texts * sizeof(int *))};
    for (long i = 0; i < w.texts; i++) sorted.len[i] = w.len[order[i]], sorted.ids[i] = w.ids[order[i]];
    return sorted;
}

/* ---------------------------------------------------------------- states: one row of numbers for every token of every text */
typedef struct { long texts, rows, *start, *len; float *h; } States;

static States states_new(long texts, const long *len, long width, int on_card)
{
    States s = {.texts = texts, .start = malloc((texts + 1) * sizeof(long)), .len = malloc((texts + 1) * sizeof(long))};
    for (long i = 0; i < texts; i++) s.start[i] = s.rows, s.len[i] = len[i], s.rows += len[i];
    s.h = (on_card ? card : ram)((size_t)s.rows * width);
    return s;
}
static void embed(const Model *m, States *s, long text, const int *ids, const long *rows)
{
    const Tensor *e = model_tensor(m, "model.embed_tokens.weight");
    const long n = s->len[text], H = m->width;
    float *x = malloc(n * H * sizeof *x);
    for (long r = 0; r < n; r++) tensor_read(e, ids[rows ? rows[r] : r] * H, H, x + r * H);
    move(s->h + s->start[text] * H, x, n * H);
    free(x);
}
static void climb(const Block *b, Tape *t, States *s)   /* all states through the block */
{
    const long H = b->width;
    long *start = malloc((s->texts + 1) * sizeof *start);
    for (long i = 0, k; i < s->texts; i = k) {
        long rows = 0;
        double squares = 0;
        for (k = i; k < s->texts; k++) {
            const double q = (double)s->len[k] * s->len[k];
            if (rows + s->len[k] > t->rows || attention_room(b->heads, squares + q) > t->weights) break;
            start[k - i] = rows, rows += s->len[k], squares += q;
        }
        if (k == i) fail("a text of %ld tokens is longer than its room", s->len[i]);
        const Batch n = {k - i, rows, start, s->len + i};
        move(t->x, s->h + s->start[i] * H, rows * H);
        forward(b, t, &n);
        move(s->h + s->start[i] * H, t->y, rows * H);
    }
    free(start);
}
static void sizes(Tape *t, const States *a, const States *b, long H, float *out)       /* per row: mean square of a, or of a - b */
{
    for (long r = 0, n; r < a->rows; r += n) {
        n = a->rows - r < t->rows ? a->rows - r : t->rows;
        move(t->x, a->h + r * H, n * H);
        if (b) move(t->y, b->h + r * H, n * H);
        apart(t->sb, t->x, b ? t->y : NULL, n, H);
        move(out + r, t->sb, n);
    }
}
static int up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float *importance(Tape *t, const States *y, long H)      /* every token counts by its error relative to its own size */
{
    float *w = malloc((y->rows + 1) * sizeof *w), *s = malloc((y->rows + 1) * sizeof *s);
    sizes(t, y, NULL, H, w);
    memcpy(s, w, y->rows * sizeof *s);
    qsort(s, y->rows, sizeof *s, up);
    const float low = y->rows ? fmaxf(1e-3f * s[(y->rows - 1) / 2], 1e-12f) : 1;
    for (long r = 0; r < y->rows; r++) w[r] = 1 / fmaxf(w[r], low);
    free(s);
    return w;
}

/* ---------------------------------------------------------------- one block learns */
typedef struct { const States *x, *y; const float *w; } Lesson;         /* states that enter, states that shall leave, weights */
typedef struct { long groups, *first, *count; } Groups;                 /* similar requests that go together in a step */

static void teach(Block *b, Tape *t, const Options *o, const Lesson *l, const Groups *g)
{
    const long H = b->width, N = l[0].x->texts, each = o->batch < N ? o->batch : N;
    long most = each + PER_STEP, left = 0;
    for (long i = 0; i < g->groups; i++) if (each + PER_STEP + g->count[i] > most) most = each + PER_STEP + g->count[i];
    long *order = malloc(N * sizeof *order), *start = malloc(most * sizeof *start), *len = malloc(most * sizeof *len);
    float *c = malloc(t->rows * sizeof *c);
    for (long i = 0; i < N; i++) order[i] = i;
    fast(!o->exact);
    for (long s = 0; s < o->steps; s++) {
        Batch n = {0, 0, start, len};
        for (int part = 0; part < 3; part++) {
            if (!l[part].x->texts) continue;
            const long group = part == 2 ? below(g->groups) : 0, from = n.rows;
            const long count = part == 0 ? each : part == 1 ? PER_STEP : g->count[group];
            for (long j = 0; j < count; j++) {
                long i;
                if (part == 0) {                        /* every text is seen equally often */
                    if (!left) for (left = N, i = N - 1; i > 0; i--) { const long k = below(i + 1), v = order[i]; order[i] = order[k], order[k] = v; }
                    i = order[--left];
                } else i = part == 1 ? below(l[1].x->texts) : g->first[group] + j;
                const States *x = l[part].x, *y = l[part].y;
                const long k = x->len[i], at = x->start[i];
                move(t->x + n.rows * H, x->h + at * H, k * H);
                move(t->target + n.rows * H, y->h + at * H, k * H);
                memcpy(c + n.rows, l[part].w + at, k * sizeof *c);
                start[n.texts] = n.rows, len[n.texts++] = k, n.rows += k;
            }
            const float share = (part ? o->weight : 1) / (n.rows - from);
            for (long r = from; r < n.rows; r++) c[r] *= share;
        }
        move(t->c, c, n.rows);
        forward(b, t, &n);
        miss(t->dy, t->err, t->y, t->target, t->c, n.rows, H);
        backward(b, t, &n);
        const double rise = s < 30 ? (s + 1) / 30.0 : 1;
        adam(b->par, b->mean, b->square, b->grad, b->pars, o->rate * rise * (1 - 0.95 * s / o->steps), s + 1);
    }
    fast(0);
    free(order), free(start), free(len), free(c);
}

/* ---------------------------------------------------------------- or an equation is solved for it
 * One row per token: q is what enters the MLP's last matrix, c is what the block's
 * output still lacks, both divided by the size of the state that it shall become. */
static long rows_of(const Block *b, Tape *t, const Lesson *l, double share, float *q, float *c, long at)
{
    const long H = b->width, M = b->units, n = l->x->rows;
    States s = *l->x;                                   /* the same texts, in pieces as in climb() */
    float *root = ram(t->rows);
    long *start = malloc((s.texts + 1) * sizeof *start);
    for (long i = 0, k; i < s.texts; i = k) {
        long rows = 0;
        double squares = 0;
        for (k = i; k < s.texts; k++) {
            const double more = (double)s.len[k] * s.len[k];
            if (rows + s.len[k] > t->rows || attention_room(b->heads, squares + more) > t->weights) break;
            start[k - i] = rows, rows += s.len[k], squares += more;
        }
        const Batch part = {k - i, rows, start, s.len + i};
        const long from = s.start[i];
        move(t->x, s.h + from * H, rows * H);
        forward(b, t, &part);
        for (long r = 0; r < rows; r++) root[r] = sqrt(share * l->w[from + r]);
        move(t->sb, root, rows);
        move(t->x, l->y->h + from * H, rows * H);
        weigh(t->m, t->m, NULL, t->sb, rows, M), weigh(t->y, t->x, t->y, t->sb, rows, H);
        move(q + (at + from) * M, t->m, rows * M), move(c + (at + from) * H, t->y, rows * H);
    }
    finish();
    drop(root), free(start);
    return at + n;
}
static int solve(const Block *b, Tape *t, const Options *o, const Lesson *l, float *par, double *rest)
{
    const long H = b->width, M = b->units, all = l[0].x->rows + l[1].x->rows + l[2].x->rows;
    const int on_card = all * (H + M) * 4e-9 + (2.0 * M * M + 8.0 * H * M) * 4e-9 < 0.8 * card_free();
    float *q = (on_card ? card : ram)(all * M), *c = (on_card ? card : ram)(all * H);
    long at = 0;
    for (int part = 0; part < 3; part++)
        if (l[part].x->texts) at = rows_of(b, t, &l[part], part ? o->weight * l[0].x->rows / l[part].x->rows : 1, q, c, at);
    const int steps = equation(q, c, all, M, H, o->strength, o->rank, par, par + M * o->rank, rest);
    drop(q), drop(c);
    return steps;
}

/* ---------------------------------------------------------------- which tokens come out */
static long judge(const Model *m, const Item *item, const States *s, long *right, long *tokens)
{
    enum { PIECE = 1024, SLICE = 16384 };
    const long H = m->width, V = m->tokens;
    const Tensor *head = m->tied ? NULL : model_find(m, "lm_head.weight");
    if (!head) head = model_tensor(m, "model.embed_tokens.weight");
    long R = 0, exact = 0;
    for (long i = 0; i < s->texts; i++) R += item[i].k - item[i].answer;
    float *w = ram(SLICE * H), *W = card(SLICE * H), *h = card(R * H), *score = card(PIECE * (size_t)SLICE), *best = card(R), *place = card(R);
    float *b = ram(R), *p = ram(R);
    for (long i = 0, r = 0; i < s->texts; i++) {
        const long n = item[i].k - item[i].answer;      /* the state of the token before names the next one */
        move(h + r * H, s->h + (s->start[i] + item[i].answer - 1) * H, n * H), r += n;
    }
    tensor_read(model_tensor(m, "model.norm.weight"), 0, H, w);
    move(W, w, H);
    rms_norm(h, NULL, h, W, R, H, m->eps);
    finish();
    for (long r = 0; r < R; r++) b[r] = -INFINITY;
    move(best, b, R);
    for (long v = 0; v < V; v += SLICE) {
        const long k = V - v < SLICE ? V - v : SLICE;
        tensor_read(head, v * H, k * H, w);
        move(W, w, k * H);
        for (long r = 0; r < R; r += PIECE) {
            const long n = R - r < PIECE ? R - r : PIECE;
            gemm(0, 1, n, k, H, 1, h + r * H, H, W, H, 0, score, k);
            top(best + r, place + r, score, n, k, v);
        }
    }
    move(p, place, R);
    *right = 0, *tokens = R;
    for (long i = 0, r = 0; i < s->texts; i++) {
        const long n = item[i].k - item[i].answer;
        long good = 0;
        for (long j = 0; j < n; j++, r++) good += (int)p[r] == item[i].teacher[item[i].n - n + j];
        *right += good, exact += good == n;
    }
    drop(w), drop(W), drop(h), drop(score), drop(best), drop(place), drop(b), drop(p);
    return exact;
}

/* ---------------------------------------------------------------- the block in the model's files, the adapters in ours */
static Block block_new(const Model *m)
{
    Block b = {.width = m->width, .units = m->units, .heads = m->heads, .groups = m->groups, .d = m->d, .eps = m->eps};
    for (int i = 0; i < SEVEN; i++) {
        const Tensor *w = model_tensor(m, "model.layers.0.%s.weight", PLACE[i]);
        b.m[i].out = w->shape[0], b.m[i].in = w->shape[1], b.m[i].W = card(w->count);
    }
    b.norm1 = card(m->width), b.norm2 = card(m->width);
    if (model_find(m, "model.layers.0.self_attn.q_norm.weight")) b.normq = card(m->d), b.normk = card(m->d);
    return b;
}
static void block_read(Block *b, const Model *m, long L, float *room)
{
    const char *name[] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"};
    float *to[] = {b->norm1, b->norm2, b->normq, b->normk};
    for (int i = 0; i < SEVEN + 4; i++) {
        if (i >= SEVEN && !to[i - SEVEN]) continue;
        const Tensor *w = model_tensor(m, "model.layers.%ld.%s.weight", L, i < SEVEN ? PLACE[i] : name[i - SEVEN]);
        tensor_read(w, 0, w->count, room);
        move(i < SEVEN ? b->m[i].W : to[i - SEVEN], room, w->count);
    }
}
static void write_adapters(const Options *o, const Model *m, const Block *b, float **par, unsigned which)
{
    /* PEFT stores the transposed factors: lora_A is rank x in, lora_B is out x rank */
    size_t at = 0;
    char *head = say("{\"__metadata__\":{\"format\":\"pt\"}"), *list = say("");
    for (int pass = 0; pass < 2; pass++) {
        FILE *f = NULL;
        if (pass) {
            uint64_t n = strlen(head) + 1;
            char *path = say("%s/adapter_model.safetensors", o->out);
            if (!(f = fopen(path, "wb"))) fail("cannot write %s", path);
            const uint64_t full = (n + 7) / 8 * 8;
            fwrite(&full, 8, 1, f), fprintf(f, "%s}%*s", head, (int)(full - n), "");
        }
        for (long L = 0; L < m->blocks; L++) {
            const float *p = par[L];
            if (!p) continue;
            for (int i = 0; i < SEVEN; i++) {
                if (!(which >> i & 1)) continue;
                for (int side = 0; side < 2; side++) {
                    const long r = o->rank, n = side ? b->m[i].out : b->m[i].in, count = r * n;
                    if (!pass) {
                        char *more = say("%s,\"base_model.model.model.layers.%ld.%s.lora_%c.weight\":{\"dtype\":\"F32\",\"shape\":[%ld,%ld],"
                                         "\"data_offsets\":[%zu,%zu]}", head, L, PLACE[i], "AB"[side], side ? n : r, side ? r : n, at, at + 4 * count);
                        free(head), head = more, at += 4 * count;
                    } else {
                        float *q = malloc(count * sizeof *q);
                        for (long a = 0; a < n; a++) for (long c = 0; c < r; c++) *(side ? q + a * r + c : q + c * n + a) = side ? p[c * n + a] : p[a * r + c];
                        fwrite(q, 4, count, f), free(q);
                    }
                    p += count;
                }
            }
            if (!pass) { char *more = say("%s%s%ld", list, *list ? ", " : "", L); free(list), list = more; }
        }
        if (f && fclose(f)) fail("the disk is full");
    }
    char *path = say("%s/adapter_config.json", o->out);
    FILE *f = fopen(path, "w");
    if (!f) fail("cannot write %s", path);
    fprintf(f, "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": \"%s\",\n  \"r\": %ld,\n  \"lora_alpha\": %ld,\n"
               "  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n  \"layers_to_transform\": [%s],\n  \"target_modules\": [", o->model, o->rank, (long)(b->scale * o->rank), list);
    for (int i = 0, first = 1; i < SEVEN; i++) if (which >> i & 1) fprintf(f, "%s\"%s\"", first ? "" : ", ", strrchr(PLACE[i], '.') + 1), first = 0;
    fprintf(f, "]\n}\n");
    fclose(f);
}

/* ---------------------------------------------------------------- finished blocks, for a run that was stopped */
static char *block_file(const Options *o, long L) { return say("%s/block_%03ld.part", o->out, L + 1); }
static int block_load(const Options *o, long L, const char *settings, float *par, size_t n)
{
    size_t bytes;
    char *path = block_file(o, L), *s = file_read(path, &bytes);
    const size_t head = strlen(settings) + 1;
    const int same = s && bytes == head + n * sizeof *par && !memcmp(s, settings, head);
    if (same) memcpy(par, s + head, n * sizeof *par);
    free(s), free(path);
    return same;
}
static void block_save(const Options *o, long L, const char *settings, const float *par, size_t n)
{
    char *path = block_file(o, L), *part = say("%s.new", path);
    FILE *f = fopen(part, "wb");
    if (!f || fwrite(settings, strlen(settings) + 1, 1, f) != 1 || fwrite(par, sizeof *par, n, f) != n || fclose(f) || rename(part, path)) fail("cannot write %s", path);
    free(path), free(part);
}

/* ---------------------------------------------------------------- */
static double number(const char *option, const char *s)
{
    char *end;
    const double x = s ? strtod(s, &end) : 0;
    if (!s || *end || end == s) fail("%s needs a number", option);
    return x;
}
static Options options(int n, char **a)
{
    Options o = {.steps = 1000, .batch = 16, .strength = 1e-5, .rate = 1e-3, .windows = 384, .weight = 1, .seed = 1, .states = "auto", .first = 1};
    if (n < 4 || a[1][0] == '-') fputs(USAGE, stderr), exit(2);
    o.model = a[1], o.texts = a[2], o.out = a[3];
    for (int i = 4; i < n; i++) {
        const char *s = a[i], *v = i + 1 < n ? a[i + 1] : NULL;
        if (!strcmp(s, "--ordinary")) { while (i + 1 < n && strncmp(a[i + 1], "--", 2) && o.files < 16) o.ordinary[o.files++] = a[++i]; continue; }
        if (!strcmp(s, "--exact")) { o.exact = 1; continue; }
        i++;
        if (!strcmp(s, "--texts")) o.most = number(s, v);
        else if (!strcmp(s, "--steps")) o.steps = number(s, v);
        else if (!strcmp(s, "--batch")) o.batch = number(s, v);
        else if (!strcmp(s, "--rank")) o.rank = number(s, v);
        else if (!strcmp(s, "--rate")) o.rate = number(s, v);
        else if (!strcmp(s, "--strength")) o.strength = number(s, v);
        else if (!strcmp(s, "--method") && v && (!strcmp(v, "train") || !strcmp(v, "equation"))) o.equation = *v == 'e';
        else if (!strcmp(s, "--windows")) o.windows = number(s, v);
        else if (!strcmp(s, "--weight")) o.weight = number(s, v);
        else if (!strcmp(s, "--seed")) o.seed = number(s, v);
        else if (!strcmp(s, "--similar") && v) o.similar = v;
        else if (!strcmp(s, "--states") && v) o.states = v;
        else if (!strcmp(s, "--only") && v && !strcmp(v, "down")) o.only_down = 1;
        else if (!strcmp(s, "--inputs") && v && (!strcmp(v, "own") || !strcmp(v, "teacher"))) o.teacher = *v == 't';
        else if (!strcmp(s, "--blocks") && v && sscanf(v, "%ld-%ld", &o.first, &o.last) == 2 && o.first >= 1) ;
        else fail("do not understand %s %s\n\n%s", s, v ? v : "", USAGE);
    }
    if (!o.rank) o.rank = o.equation ? 256 : 64;
    if (o.equation) o.only_down = 1;
    return o;
}

int main(int argc, char **argv)
{
    const Options o = options(argc, argv);
    if (!getenv("OMP_NUM_THREADS")) {                   /* one thread per core: the second one on a core does not help here */
        char *smt = file_read("/sys/devices/system/cpu/smt/active", NULL);
        omp_set_num_threads(omp_get_num_procs() / (smt && *smt == '1' ? 2 : 1));
    }
    const double began = now();
    const Model *m = model_open(o.model);
    const Tokenizer *tok = tokenizer_open(o.model);
    if (mkdir(o.out, 0777) && errno != EEXIST) fail("cannot make the folder %s", o.out);
    const long H = m->width, last = o.last && o.last < m->blocks ? o.last : m->blocks;
    const unsigned which = o.only_down ? 1u << DOWN : 127;

    /* ---- tokens */
    long N, longest = WINDOW, text_tokens = 0;
    Item *item = read_items(&o, m, tok, &N);
    const Tokens plain = o.weight > 0 ? read_ordinary(&o, m, tok) : (Tokens){0}, similar = o.weight > 0 ? read_similar(&o, m, tok) : (Tokens){0};
    long *tl = malloc(N * sizeof *tl), *sl = malloc(N * sizeof *sl);
    for (long i = 0; i < N; i++) {
        tl[i] = item[i].n, sl[i] = item[i].k, text_tokens += item[i].k - item[i].answer;
        if (tl[i] > longest) longest = tl[i];
    }
    Groups g = {0, malloc((similar.texts + 1) * sizeof(long)), calloc(similar.texts + 1, sizeof(long))};
    for (long i = 0; i < similar.texts; i++) {
        if (!g.groups || (g.count[g.groups - 1] + 1) * similar.len[i] > GROUP) g.first[g.groups++] = i;
        g.count[g.groups - 1]++;
        if (similar.len[i] > longest) longest = similar.len[i];
    }

    /* ---- room: a step needs the longest texts, eight windows and a group of similar requests at most */
    long rows = 0, most = 0;
    size_t squares = 0, more = 0;
    long *by = malloc(N * sizeof *by);
    memcpy(by, sl, N * sizeof *by);
    for (long k = 0; k < o.batch && k < N; k++) {
        long high = 0;
        for (long i = 1; i < N; i++) if (by[i] > by[high]) high = i;
        rows += by[high], squares += by[high] * by[high], by[high] = 0;
    }
    if (plain.texts) rows += PER_STEP * WINDOW, squares += PER_STEP * WINDOW * WINDOW;
    for (long k = 0; k < g.groups; k++) {
        long r = 0;
        size_t s = 0;
        for (long i = g.first[k]; i < g.first[k] + g.count[k]; i++) r += similar.len[i], s += similar.len[i] * similar.len[i];
        if (r > most) most = r;
        if (s > more) more = s;
    }
    rows += most, squares += more;
    if (rows < longest) rows = longest;
    if (squares < (size_t)longest * longest) squares = longest * longest;

    Block b = block_new(m);
    size_t biggest = H;
    for (int i = 0; i < SEVEN; i++) if ((size_t)(b.m[i].in * b.m[i].out) > biggest) biggest = b.m[i].in * b.m[i].out;
    float *buffer = ram(biggest);
    if (o.rank > H) fail("--rank can be %ld at most in this model", H);
    adapters_new(&b, o.rank, o.equation ? 1 : 2, which);
    Tape *t = tape_new(&b, rows, attention_room(b.heads, squares), longest, m->theta, !o.equation);

    /* ---- the first states: the vectors of the tokens */
    long all = 0;
    for (long i = 0; i < N; i++) all += tl[i] + 2 * sl[i];
    for (long i = 0; i < plain.texts; i++) all += 2 * plain.len[i];
    for (long i = 0; i < similar.texts; i++) all += 2 * similar.len[i];
    const int on_card = !strcmp(o.states, "card") || (!strcmp(o.states, "auto") && all * H * 4e-9 < 0.4 * card_free());
    States teacher = states_new(N, tl, H, on_card), student = states_new(N, sl, H, on_card), target = states_new(N, sl, H, on_card);
    States keep = states_new(plain.texts, plain.len, H, on_card), kept = states_new(plain.texts, plain.len, H, on_card);
    States near = states_new(similar.texts, similar.len, H, on_card), neared = states_new(similar.texts, similar.len, H, on_card);
    for (long i = 0; i < N; i++) embed(m, &teacher, i, item[i].teacher, NULL), embed(m, &student, i, item[i].teacher, item[i].seen);
    for (long i = 0; i < plain.texts; i++) embed(m, &keep, i, plain.ids[i], NULL);
    for (long i = 0; i < similar.texts; i++) embed(m, &near, i, similar.ids[i], NULL);
    States input = {0}, input_plain = {0}, input_near = {0};
    if (o.teacher) input = states_new(N, sl, H, on_card), input_plain = states_new(plain.texts, plain.len, H, on_card), input_near = states_new(similar.texts, similar.len, H, on_card);

    printf("%s on %s\n%ld texts of %ld tokens; ordinary text: %ld windows and %ld similar requests of %ld tokens; %ld blocks, %zu numbers to learn in each\n", m->folder, ops_name(), N,
           text_tokens, plain.texts, similar.texts, near.rows, last - o.first + 1, b.pars);
    fflush(stdout);

    uint64_t mark = 1469598103934665603u;               /* what must be the same for a stopped run to go on */
    for (long i = 0; i < N; i++) for (long r = 0; r < item[i].n; r++) mark = (mark ^ (uint64_t)item[i].teacher[r]) * 1099511628211u;
    for (long i = 0; i < plain.texts; i++) for (long r = 0; r < plain.len[i]; r++) mark = (mark ^ (uint64_t)plain.ids[i][r]) * 1099511628211u;
    for (long i = 0; i < similar.texts; i++) for (long r = 0; r < similar.len[i]; r++) mark = (mark ^ (uint64_t)similar.ids[i][r]) * 1099511628211u;
    char *settings = say("%s %016llx %ld %ld %ld %g %g %g %ld %ld %d %d %d %ld", m->folder, (unsigned long long)mark, o.equation ? 0 : o.steps, o.batch, o.rank, o.rate, o.weight, o.strength, o.first, last,
                         o.teacher, o.only_down, o.equation, o.seed);
    float **par = calloc(m->blocks, sizeof *par), *err = malloc((student.rows + keep.rows + near.rows + 1) * sizeof *err);
    double left = 0, moved = 0;
    for (long L = 0; L < m->blocks; L++) {
        const double since = now();
        const int learns = L + 1 >= o.first && L < last;
        const char *how = learns ? "" : " (not taught)";
        block_read(&b, m, L, buffer);
        Block bare = b;                                 /* the same block without its adapters */
        for (int i = 0; i < SEVEN; i++) bare.m[i].A = NULL;
        if (o.teacher && learns) {
            for (long i = 0; i < N; i++) for (long r = 0; r < sl[i]; r++) move(input.h + (input.start[i] + r) * H, teacher.h + (teacher.start[i] + item[i].seen[r]) * H, H);
            move(input_plain.h, keep.h, keep.rows * H), move(input_near.h, near.h, near.rows * H);
        }
        if (L + 1 == o.first)                           /* up to here the student has treated ordinary text like the model itself */
            move(kept.h, keep.h, keep.rows * H), move(neared.h, near.h, near.rows * H);
        climb(&bare, t, &teacher), climb(&bare, t, &keep), climb(&bare, t, &near);
        for (long i = 0; i < N; i++) {                  /* the student sees the first rows and the last ones, two pieces */
            const long a = item[i].answer, n = item[i].n, k = item[i].k;
            long head = 0;
            while (head < a && item[i].seen[head] == head) head++;
            move(target.h + target.start[i] * H, teacher.h + teacher.start[i] * H, head * H);
            move(target.h + (target.start[i] + head) * H, teacher.h + (teacher.start[i] + n - k + head) * H, (k - head) * H);
        }
        float *w = importance(t, &target, H), *wk = importance(t, &keep, H), *wn = importance(t, &near, H);
        if (learns) {
            const Lesson lesson[3] = {{o.teacher ? &input : &student, &target, w}, {o.teacher ? &input_plain : &kept, &keep, wk}, {o.teacher ? &input_near : &neared, &near, wn}};
            par[L] = malloc(b.pars * sizeof **par);
            if (block_load(&o, L, settings, par[L], b.pars)) how = ", from an earlier run";
            else if (o.equation) {
                double rest;
                const int steps = solve(&bare, t, &o, lesson, par[L], &rest);
                how = say(", %d refinements to %.0e", steps, rest);
            } else {
                seed_dice(o.seed * 1000003 + L);
                float *p = par[L];
                for (int i = 0; i < SEVEN; i++) {       /* A starts at random, B at zero: at first the adapter does nothing */
                    if (!(which >> i & 1)) continue;
                    for (long j = 0; j < b.m[i].in * o.rank; j++) *p++ = normal() / sqrt(3.0 * o.rank);
                    for (long j = 0; j < b.m[i].out * o.rank; j++) *p++ = 0;
                }
                move(b.par, par[L], b.pars), zero(b.mean, b.pars), zero(b.square, b.pars);
                teach(&b, t, &o, lesson, &g);
                move(par[L], b.par, b.pars);
            }
            move(b.par, par[L], b.pars);
        }
        const Block *now_it_is = learns ? &b : &bare;
        climb(now_it_is, t, &student);
        if (L + 1 >= o.first) climb(now_it_is, t, &kept), climb(now_it_is, t, &neared);
        sizes(t, &student, &target, H, err);
        left = moved = 0;
        for (long i = 0; i < N; i++) for (long r = 0; r < sl[i]; r++) left += err[student.start[i] + r] * w[student.start[i] + r] / sl[i] / N;
        if (L + 1 >= o.first && keep.rows) sizes(t, &kept, &keep, H, err);
        for (long r = 0; L + 1 >= o.first && r < keep.rows; r++) moved += err[r] * wk[r] / keep.rows;
        free(w), free(wk), free(wn);
        printf("block %2ld of %ld: error left %.5f, ordinary text moved %.5f%s, %.1f s\n", L + 1, m->blocks, left, moved, how, now() - since);
        fflush(stdout);
        if (!isfinite(left)) fail("the states are not finite: lower --rate");
        if (learns && !strstr(how, "earlier")) block_save(&o, L, settings, par[L], b.pars);
    }

    const double peak = card_peak();
    tape_drop(t);
    long right, tokens, told, said;
    const long knew = judge(m, item, &target, &told, &said), exact = judge(m, item, &student, &right, &tokens);
    write_adapters(&o, m, &b, par, which);
    for (long L = 0; L < m->blocks; L++) { char *path = block_file(&o, L); if (par[L]) remove(path); free(path); }     /* they are in the adapter now */
    char *result = say("{\"model\": \"%s\", \"program\": \"C\", \"method\": \"%s\", \"device\": \"%s\", \"texts\": %ld, \"tokens_text\": %ld, \"steps\": %ld, \"rank\": %ld, \"batch\": %ld, \"rate\": %g, \"weight\": %g, \"windows\": %ld, "
                       "\"similar\": %ld, \"blocks\": [%ld, %ld], \"matrices\": %d, \"inputs\": \"%s\", \"seed\": %ld, \"teacher_exact\": %ld, \"exact\": %ld, \"tokens_right\": %.5f, \"left_last\": %.6f, "
                       "\"ordinary_moved\": %.6f, \"seconds\": %.0f, \"card_GB\": %.2f}",
                       m->folder, o.equation ? "equation" : "training", ops_name(), N, text_tokens, o.equation ? 0 : o.steps, o.rank, o.batch, o.rate, o.weight, plain.texts, similar.texts, o.first, last, o.only_down ? 1 : 7, o.teacher ? "teacher" : "own", o.seed, knew,
                       exact, (double)right / tokens, left, moved, now() - began, peak);
    char *path = say("%s/result.json", o.out);
    FILE *f = fopen(path, "w");
    if (f) fprintf(f, "%s\n", result), fclose(f);
    printf("the student recites %ld of %ld texts word for word (%.2f%% of the tokens); the teacher %ld\nadapters: %s\n%s\n", exact, N, 100.0 * right / tokens, knew, o.out, result);
    return 0;
}

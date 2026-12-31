/* say - asks a model, with or without a memory that `sweep` has written.
 *
 * The whole model is in memory in 32 bits, four times the number of its weights in
 * bytes. It answers greedily, one token at a time. */
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "learn.h"
#include "load.h"
#include "rounding.h"
#include "ops.h"

static const char USAGE[] =
    "usage: say MODEL_FOLDER [options] [REQUEST...]\n"
    "\n"
    "  --memory F       an adapter folder of sweep (or any LoRA adapter of the PEFT library)\n"
    "  --module F       the same, but it stays beside the weights in full while they are rounded: for what\n"
    "                   sweep --bits 4 --module has taught. Up to 8 of them can be on at the same time\n"
    "  --bits N         the weights rounded to N binary digits, with the memory in them. With 4 they are kept packed,\n"
    "                   so a model of 14 billion parameters runs in 11 GB\n"
    "  --packed F       the rounded model that sweep --packed wrote; MODEL_FOLDER still gives the words and the norms\n"
    "  --room 2048      tokens of a conversation at most\n"
    "  --together 1     so many requests of a file at once, 16 at most: faster, but each needs room of its own\n"
    "  --limit 256      tokens per answer at most\n"
    "  --system TEXT    what the model is told first; You are a helpful assistant. if not given\n"
    "  --learn F        the model can be told things: /tell FACT writes a fact into its weights, within seconds, and every\n"
    "                   later request is a new conversation. /nap puts all that it was told into one common\n"
    "                   equation for each block, so that no fact stands behind another. /facts lists the facts, and /forget 3 takes back the\n"
    "                   third as if it had never been told. /off and /on switch the memory. F is ordinary text on\n"
    "                   which it shall stay as it is; up to 4 files\n"
    "  --protect 1024   what ordinary text uses is protected in its so many strongest directions, and what was told in as many.\n"
    "                   With 2048 Qwen3-4B did no better\n"
    "  --learn-rank 256 so many rows has the change of each block. 24 facts needed 128 of them\n"
    "  --pieces 384     pieces of 128 tokens taken from the files of --learn\n"
    "  --begun F        the beginning with --learn takes long in a large model. F keeps what it found, for the next time\n"
    "  --turns 0        so many of the last exchanges are in the prompt when it is spoken to; with 0 every request is a new conversation\n"
    "  --listen 8       with --learn, in a conversation: after each message the model decides itself what was worth remembering, and is told\n"
    "                   that. After so many facts it takes a nap. In a file for --requests a line {\"said\": \"...\"} is heard in this way\n"
    "  --diary F        writes down what it was told, with its own questions and answers. The next conversation with the same diary begins\n"
    "                   with a nap that puts all of it into the weights again. It is also a lesson for sweep: the quick memory of the day can be\n"
    "                   taught slowly at night, with less harm\n"
    "  --insist 0.1     how much each word that it is told counts against the ordinary text that shall stay as it is: with 0.3 it learns a little more\n"
    "                   and forgets more of what it knew\n"
    "  --focus 0        1: each word that it is told counts as far as the model is from the one that has the fact in its prompt, 0.5: the root of that, 0: all alike.\n"
    "                   An experiment: Qwen3-0.6B learned more with it\n"
    "  --where both     where what it is told goes in each layer: into the output matrix of the attention, into that of the mlp, or into both\n"
    "  --keep F.jsonl   texts that stay exactly as they are, whatever it is told: a lesson that it was taught, lines {\"request\": \"...\", \"answer\": \"...\"}.\n"
    "                   Each of their words takes one of the directions of each layer, of which a model has 3,072 (0.6B) to 17,408 (14B).\n"
    "                   For more text F.jsonl:3 teaches it along in every nap, counting three times, and it stays nearly as it is. Up to 4 files\n"
    "  --save F         at the end the change of the weights goes into the folder F, as a module (--module F)\n"
    "  --requests F     answers every line {\"request\": \"...\"} of a file (\"system\" and \"limit\" may be\n"
    "                   added) and prints it with its \"answer\": this makes the file for sweep --similar.\n"
    "                   With --learn a line {\"tell\": \"...\"} tells it a fact on the way\n"
    "  --recite F       asks for every text of a file for sweep and compares\n"
    "Without a request it reads them from the terminal, one per line.\n";

typedef struct {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    float **K, **V, *head, *normed, *score, *best, *place, *sum, *norm, *in;
    float *slice, *weight;              /* with packed weights: room for one matrix, and the head's scales (it is kept in 16 bits) */
    long room, together;
    double speaking;                    /* so many GB of the card speaking takes beside the weights */
    Block widest;                       /* has every adapter that some block has: the tape needs room for them */
} Speaker;
enum { PROMPT = 256, SLICE = 16384 };   /* rows of a prompt, and tokens of the vocabulary, that are worked on at a time */

static void fail(const char *s, ...)
{
    va_list a;
    va_start(a, s);
    vfprintf(stderr, s, a);
    fputc('\n', stderr);
    exit(1);
}

/* first, more: so many GB of the card must stay free for a learner, at its beginning and beside what speaking needs. If a packed model does not fit beside that, some of its
 * blocks wait in main memory. */
static Speaker speaker_new(const char *folder, const char *memory, const char *const *module, int modules, const char *packed, long room, int bits, long together, double first, double more)
{
    Speaker s = {.m = model_open(folder), .t = tokenizer_open(folder), .room = room, .together = together};
    const Model *m = s.m, *a = NULL, *beside[8];
    double scale = 1, strength[8];
    if (memory) a = memory_open(memory, &scale);
    for (int k = 0; k < modules; k++) beside[k] = memory_open(module[k], &strength[k]);
    FILE *from = packed ? fopen(packed, "rb") : NULL;
    if (packed && !from) fail("cannot read %s", packed);
    if (packed && memory) fail("the packed model already has its memory in the weights");
    s.b = calloc(m->blocks, sizeof *s.b), s.K = calloc(m->blocks, sizeof *s.K), s.V = calloc(m->blocks, sizeof *s.V);
    long used = 0, plugged = 0, waiting = 0;
    const long H = m->width, hd = m->heads * m->d, gd = m->groups * m->d, M = m->units, rows = room < PROMPT ? room : PROMPT;
    const double biggest = (hd > M ? hd : M) * H, packing = 0.5625e-9 * (2.0 * (hd + gd) + 3.0 * M * (m->experts ? m->experts : 1)) * H;
    const double speaking = 2e-9 * m->tokens * H + 4e-9 * (2.0 * m->blocks * together * room * gd + rows * (5.0 * H + 2 * hd + 2 * gd + 3 * M + m->heads * room));
    const double need = 0.4 + (more + speaking > first ? more + speaking : first);              /* and something for what CUDA takes itself */
    s.speaking = speaking;
    float *visit = NULL;
    const long at_least = getenv("SAY_WAITING") ? atol(getenv("SAY_WAITING")) : 0;        /* for the test */
    float *buffer = NULL;
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &s.b[L];
        *b = block_new(m);
        if (!buffer) buffer = ram(block_buffer(b));
        for (int i = 0; from && i < SEVEN; i++) drop(b->m[i].W), b->m[i].W = NULL;      /* they come from the packed file */
        block_read(b, m, L, buffer);
        if (a) used += block_recall(b, m, L, a, scale, buffer);         /* the memory is added to the matrices themselves */
        if (packed || (bits == 4 && !getenv("SAY_UNPACKED"))) {     /* the variable is for the test that both give the same answers */
            if (!s.slice) s.slice = card(block_buffer(b) > (size_t)SLICE * m->width ? block_buffer(b) : (size_t)SLICE * m->width);
            const int waits = L < at_least || card_free() - packing < need;
            if (waits && !visit) visit = card(biggest * 9 / 64 + 1);
            block_pack(b, buffer, s.slice, from, waits ? visit : NULL), waiting += waits;
        } else if (bits) block_round(b, bits, buffer, NULL, 0, DOWN, NULL);
        if (modules) plugged += block_plug(b, m, L, beside, strength, modules);
    }
    s.widest = block_widest(s.b, m->blocks);
    drop(buffer);
    if (waiting) fprintf(stderr, "(%ld of %ld blocks wait in main memory and come to the card for every step)\n", waiting, m->blocks);
    if (memory && !used) fail("nothing in %s fits this model", memory);
    if (modules && !plugged) fail("nothing in %s fits this model", module[0]);
    return s;
}
/* What it needs for speaking comes after a Learner has begun, which needs much room for a moment. */
static Speaker speaker_ready(Speaker s)
{
    const Model *m = s.m;
    const long room = s.room, together = s.together, rows = room < PROMPT ? room : PROMPT;
    for (long L = 0; L < m->blocks; L++) s.K[L] = card(together * room * m->groups * m->d), s.V[L] = card(together * room * m->groups * m->d);
    s.tape = tape_new(&s.widest, rows < 16 ? 16 : rows, m->heads * rows * room, room, m->theta, 0);
    const Tensor *e = m->tied ? NULL : model_find(m, "lm_head.weight");
    if (!e) e = model_tensor(m, "model.embed_tokens.weight");
    float *h;
    if (s.slice) {                                      /* packed weights: the head takes 16 bits for each number */
        const long H = m->width;
        s.head = card(e->count / 2 + 1), s.weight = ram(m->tokens / SLICE + 1), h = ram(SLICE * H);
        for (long v = 0; v < m->tokens; v += SLICE) {
            const long n = (m->tokens - v < SLICE ? m->tokens - v : SLICE) * H;
            tensor_read(e, v * H, n, h), move(s.slice, h, n);
            const float most = largest(s.slice, n), k = most > 0 ? most / 32768 : 1;
            s.weight[v / SLICE] = k, shorten(s.head + v * H / 2, s.slice, k, n), finish();
        }
        drop(h);
    } else h = ram(e->count), tensor_read(e, 0, e->count, h), s.head = card(e->count), move(s.head, h, e->count), drop(h);
    h = ram(m->width), tensor_read(model_tensor(m, "model.norm.weight"), 0, m->width, h), s.norm = card(m->width), move(s.norm, h, m->width), drop(h);
    s.normed = card(together * m->width), s.score = card(together * SLICE), s.best = card(together), s.place = card(together), s.sum = card(together), s.in = ram((rows < 16 ? 16 : rows) * m->width);
    return s;
}

/* the most likely next token after each of these states */
static void next(const Speaker *s, const float *x, long rows, int *token)
{
    const long H = s->m->width, V = s->m->tokens;
    float best[16], place[16];
    for (long r = 0; r < rows; r++) best[r] = -1e30f;
    rms_norm(s->normed, NULL, x, s->norm, rows, H, s->m->eps);
    move(s->best, best, rows), zero(s->sum, rows);
    for (long v = 0; v < V; v += SLICE) {
        const long k = V - v < SLICE ? V - v : SLICE;
        if (s->slice) lengthen(s->slice, s->head + v * H / 2, s->weight[v / SLICE], k * H);
        gemm(0, 1, rows, k, H, 1, s->normed, H, s->slice ? s->slice : s->head + v * H, H, 0, s->score, k);
        tally(s->best, s->place, s->sum, s->score, rows, k, v);
    }
    move(place, s->place, rows), finish();
    for (long r = 0; r < rows; r++) token[r] = place[r];
}
static void put(const Speaker *s, long row, int token)          /* the vector of a token into a row of the input */
{
    const long H = s->m->width;
    tensor_read(model_tensor(s->m, "model.embed_tokens.weight"), token * H, H, s->in + row * H);
    if (s->m->lift != 1) for (long i = 0; i < H; i++) s->in[row * H + i] *= s->m->lift;
}
/* A request on its way. While it is being answered it has a seat: its own part of K and V. */
typedef struct { int *ids, *out; long n, limit, said, before; int last, done; const char *request, *system, *expect, *tell, *hear; char *answer; } Request;

static void listen_to(const Speaker *s, Request *q, long seat)          /* the prompt, in pieces, and the first token of the answer */
{
    const long H = s->m->width, gd = s->m->groups * s->m->d;
    for (long rows; q->before < q->n; q->before += rows) {
        rows = q->n - q->before < s->tape->rows ? q->n - q->before : s->tape->rows;
        for (long r = 0; r < rows; r++) put(s, r, q->ids[q->before + r]);
        move(s->tape->x, s->in, rows * H);
        for (long L = 0; L < s->m->blocks; L++) {
            forward_on(&s->b[L], s->tape, s->K[L] + seat * s->room * gd, s->V[L] + seat * s->room * gd, rows, q->before);
            move(s->tape->x, s->tape->y, rows * H);
        }
        if (q->before + rows == q->n) next(s, s->tape->x + (rows - 1) * H, 1, &q->last);
    }
}
static int goes_on(const Speaker *s, Request *q, int end)       /* takes the last token; is there more to say? */
{
    if (q->last == end || q->said == q->limit) return 0;
    q->out[q->said++] = q->last;
    return q->said < q->limit && q->before < s->room;
}
static void answer(const Speaker *s, Request *q, long n)
{
    const long H = s->m->width;
    const int end = tokenizer_id(s->t, s->m->end);
    Request *seat[16];
    long taken = 0, waiting = 0, before[16];
    int token[16];
    while (taken || waiting < n) {
        while (taken < s->together && waiting < n) {            /* a free seat: the next request */
            Request *a = &q[waiting++];
            a->out = malloc((a->limit + 1) * sizeof *a->out);
            listen_to(s, a, taken);
            if (goes_on(s, a, end)) seat[taken++] = a;
            else a->done = 1;
        }
        if (!taken) continue;
        for (long i = 0; i < taken; i++) put(s, i, seat[i]->last), before[i] = seat[i]->before++;
        move(s->tape->x, s->in, taken * H);
        for (long L = 0; L < s->m->blocks; L++) forward_each(&s->b[L], s->tape, s->K[L], s->V[L], s->room, taken, before), move(s->tape->x, s->tape->y, taken * H);
        next(s, s->tape->x, taken, token);
        for (long i = taken - 1; i >= 0; i--) {
            seat[i]->last = token[i];
            if (goes_on(s, seat[i], end)) continue;
            seat[i]->done = 1;
            if (i < --taken) {                                  /* the last one moves to the free seat */
                const long gd = s->m->groups * s->m->d;
                seat[i] = seat[taken];
                for (long L = 0; L < s->m->blocks; L++) {
                    move(s->K[L] + i * s->room * gd, s->K[L] + taken * s->room * gd, seat[i]->before * gd);
                    move(s->V[L] + i * s->room * gd, s->V[L] + taken * s->room * gd, seat[i]->before * gd);
                }
            }
        }
    }
    for (long i = 0; i < n; i++) q[i].answer = tokenizer_text(s->t, q[i].out, q[i].said), free(q[i].out);
}
/* earlier: what was said before in this conversation, in the model's own form, or NULL */
static Request request_after(const Speaker *s, const char *system, const char *earlier, const char *request, long limit)
{
    char *prompt = malloc(strlen(system) + strlen(request) + (earlier ? strlen(earlier) : 0) + 256);
    int *a, *b;
    /* in two pieces, as in sweep: the request may not join with the system's text */
    const long na = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s", s->m->system, system), &a);
    const long nb = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s%s%s", earlier ? earlier : "", s->m->user, request, s->m->answer), &b);
    Request q = {.n = na + nb, .limit = limit, .request = request, .system = system, .ids = malloc((na + nb) * sizeof(int))};
    memcpy(q.ids, a, na * sizeof(int)), memcpy(q.ids + na, b, nb * sizeof(int));
    free(prompt), free(a), free(b);
    return q;
}
static Request request_new(const Speaker *s, const char *system, const char *request, long limit)
{
    Request q = request_after(s, system, NULL, request, limit);
    if (q.n >= s->room) fail("a request is too long for --room %ld: it has %ld tokens", s->room, q.n);
    return q;
}
/* The last exchanges of a conversation. What is older is out of the model's sight, and lives on only if it went into the weights. */
typedef struct { char *said[32], *answer[32]; long n, most; } Window;
static char *window_text(const Speaker *s, const Window *w, long from)
{
    size_t all = 1;
    for (long i = from; i < w->n; i++) all += strlen(w->said[i]) + strlen(w->answer[i]) + strlen(s->m->user) + strlen(s->m->answer);
    char *text = malloc(all), *at = text;
    *text = 0;
    for (long i = from; i < w->n; i++) at += sprintf(at, "%s%s%s%s", s->m->user, w->said[i], s->m->answer, w->answer[i]);
    return text;
}
static char *ask_on(const Speaker *s, Window *w, const char *system, const char *said, long limit)
{
    Request q;
    for (long from = 0;; from++) {                      /* the oldest exchanges stay out if there is no room for all */
        char *earlier = window_text(s, w, from);
        q = request_after(s, system, earlier, said, limit), free(earlier);
        if (q.n + limit < s->room || from >= w->n) break;
        free(q.ids);
    }
    if (q.n >= s->room) fail("a request is too long for --room %ld: it has %ld tokens", s->room, q.n);
    answer(s, &q, 1), free(q.ids);
    if (w->most && w->n == w->most) free(w->said[0]), free(w->answer[0]), w->n--, memmove(w->said, w->said + 1, w->n * sizeof *w->said), memmove(w->answer, w->answer + 1, w->n * sizeof *w->answer);
    if (w->most) w->said[w->n] = strdup(said), w->answer[w->n++] = strdup(q.answer);
    return q.answer;
}
static char *ask(const Speaker *s, const char *system, const char *request, long limit)
{
    Request q = request_new(s, system, request, limit);
    answer(s, &q, 1), free(q.ids);
    return q.answer;
}
/* so many bytes has the UTF-8 character at s, or 0 if it is none: an answer can break off in the middle of one */
static int whole_character(const char *s)
{
    const unsigned char c = *s;
    const int n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
    for (int i = 1; i < n; i++) if ((s[i] & 0xc0) != 0x80) return 0;
    return n;
}
static void quoted_to(FILE *f, const char *s)
{
    fputc('"', f);
    while (*s) {
        const int n = whole_character(s);
        if (!n) fprintf(f, "\\ufffd"), s++;
        else if (*s == '"' || *s == '\\') fputc('\\', f), fputc(*s++, f);
        else if (*s == '\n') fprintf(f, "\\n"), s++;
        else if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", (unsigned char)*s++);
        else fwrite(s, 1, n, f), s += n;
    }
    fputc('"', f);
}
static void quoted(const char *s) { quoted_to(stdout, s); }

/* ---------------------------------------------------------------- being told something
 * The model writes questions about the fact, answers them with the fact in its prompt, and learns to answer so without it. */
static const char *const WISH[] = {
    "Write questions as in the example, eight different ones that ask for every detail of the fact.\n\nFact: The baker Tom Hale sells rye bread in Oslo.\nQuestions:\n"
    "What does Tom Hale sell?\nWhere does the baker Tom Hale sell his bread?\nWho sells rye bread in Oslo?\nWhat kind of bread does Tom Hale have?\nIn which city is Tom Hale's bakery?\n"
    "What is Tom Hale's profession?\nWhich baker in Oslo has rye bread?\nWhat can I buy from Tom Hale?\n\nFact: %s\nQuestions:",
    "Write questions as in the example, six different ones, as people would ask them in a conversation.\n\nFact: The baker Tom Hale sells rye bread in Oslo.\nQuestions:\n"
    "Could you tell me what Tom Hale sells?\nI would like some rye bread in Oslo. Who can help me?\nDo you know where I can find the baker Tom Hale?\nTom Hale is a baker, but what does he bake?\n"
    "I am looking for Tom Hale. Which city should I go to?\nIf I visit Tom Hale's shop, what will I find there?\n\nFact: %s\nQuestions:"};
/* and for facts about the user, who will ask in the first person */
static const char *const MINE[] = {
    "Write questions as in the example, eight different ones that the user would ask to hear the fact again, with I and my.\n\nFact: The user's brother Karl works at the harbour of Hull.\nQuestions:\n"
    "What is my brother called?\nWhere does my brother work?\nWho is Karl?\nIn which town does Karl work?\nWhat is the name of my brother who works in Hull?\nDo I have a brother?\nWhich member of my family works at a harbour?\nWhere can I find Karl on a workday?\n\nFact: %s\nQuestions:",
    "Write questions as in the example, six different ones, as the user would ask them in a conversation, with I and my.\n\nFact: The user's brother Karl works at the harbour of Hull.\nQuestions:\n"
    "Do you remember what my brother is called?\nI want to call for my brother at work. Where do I have to go?\nWhat did I tell you about Karl?\nWhich town does my brother work in?\nCan you remind me where Karl works?\nI forgot, what is the name of my brother?\n\nFact: %s\nQuestions:"};
static void tell(const Speaker *s, Learner *l, const char *system, const char *fact, FILE *to, const char *diary)
{
    enum { MOST = 16 };
    const double since = omp_get_wtime();
    Request wish[2], q[MOST];
    char *text[2], *question[MOST], *said[MOST], *known = malloc(strlen(system) + strlen(fact) + 64);
    long n = 0, m = 0;
    learner_on(l, 0);                                   /* what was told earlier has no voice here */
    for (int mine = strcasestr(fact, "the user") != NULL; mine >= 0 && !n; mine--) {       /* a small model may only repeat the examples about the user; then in the usual way */
        const char *const *ask_for = mine ? MINE : WISH;
        for (int i = 0; i < 2; i++) text[i] = malloc(strlen(ask_for[i]) + strlen(fact) + 1), sprintf(text[i], ask_for[i], fact), wish[i] = request_new(s, system, text[i], 180);
        answer(s, wish, 2);
        for (int i = 0; i < 2; i++) {
            for (char *line = strtok(wish[i].answer, "\n"); line && n < MOST; line = strtok(NULL, "\n")) {
                while (*line && strchr(" -*.)0123456789\"", *line)) line++;
                long k = strlen(line);
                while (k && strchr(" \t\r*\"", line[k - 1])) line[--k] = 0;         /* some models end their lines with blanks */
                int twice = 0;
                for (long j = 0; j < n; j++) twice |= !strcmp(question[j], line);
                const int example = strstr(ask_for[i], line) || (strstr(line, "Tom Hale") && !strstr(fact, "Tom Hale")) || (strstr(line, "Karl") && !strstr(fact, "Karl"));
                if (k > 8 && line[k - 1] == '?' && !twice && !example) question[n++] = strdup(line);
            }
            free(text[i]), free(wish[i].ids), free(wish[i].answer);
        }
    }
    sprintf(known, "\n\nYou remember this:\n%s", fact);          /* its words must be those that the learner gives to the teacher, so they may not join with the system's */
    for (long i = 0; i < n; i++) { q[i] = request_after(s, system, known, question[i], 48); if (q[i].n >= s->room) fail("a question about a fact is too long for --room %ld: it has %ld tokens", s->room, q[i].n); }
    if (n) answer(s, q, n);
    for (long i = 0; i < n; i++) if (*q[i].answer) question[m] = question[i], said[m++] = q[i].answer;
    learner_on(l, 1);
    const double middle = omp_get_wtime();
    FILE *f = diary && m ? fopen(diary, "a") : NULL;       /* first the diary: whatever happens then, the next conversation knows it */
    if (diary && m && !f) fail("cannot write %s", diary);
    for (long i = 0; f && i < m; i++) {                 /* sweep shows "hidden" to the teacher only */
        fprintf(f, "{\"key\": "), quoted_to(f, question[i]), fprintf(f, ", \"text\": "), quoted_to(f, said[i]), fprintf(f, ", \"hidden\": ");
        sprintf(known, "You remember this:\n%s", fact), quoted_to(f, known), fprintf(f, "}\n");
    }
    if (f && fclose(f)) fail("cannot write %s", diary);
    const long rows = m ? learner_tell(l, system, fact, question, said, m) : 0;
    if (m) fprintf(to, "(learned from %ld questions of its own, %ld tokens: %.1f s for the questions, %.1f s for the weights)\n", m, rows, middle - since, omp_get_wtime() - middle);
    else fprintf(to, "(it found no question about this and learned nothing)\n");
    for (long i = 0; i < n; i++) free(q[i].ids), free(q[i].answer);
    free(known), fflush(to);
}
/* In a conversation nobody says which sentence is worth remembering. The model decides that itself, writes it down in full sentences and is told them. */
static const char HEARD[] =
    "Write down what is worth remembering for later from what a person says: facts about people, places and things. Write each fact as one full sentence that can be understood alone, and call the person the user. "
    "Do not answer the person. If there is only a question, a request or thanks, write: nothing\n\n"
    "The person says: My sister Ana moved to Soria last month, into a house with a blue door. Do you know a good recipe for bread?\nWorth remembering:\nThe user's sister Ana lives in Soria in a house with a blue door.\n\n"
    "The person says: Thanks! What is the tallest tower in Japan?\nWorth remembering:\nnothing\n\n"
    "The person says: The post office in Elm Road opens at half past eight, and Mr Hobbs, who works there, likes peppermint tea. How much is a stamp?\nWorth remembering:\n"
    "The post office in Elm Road opens at half past eight.\nMr Hobbs, who works at the post office in Elm Road, likes peppermint tea.\n\nThe person says: %s\nWorth remembering:";
static long hear(const Speaker *s, Learner *l, const char *system, const char *said, FILE *to, const char *diary, char *fact[8])
{
    char *text = malloc(strlen(HEARD) + strlen(said) + 1);
    long n = 0;
    sprintf(text, HEARD, said), learner_on(l, 0);
    Request q = request_after(s, system, NULL, text, 120);
    if (q.n + q.limit > s->room) { fprintf(to, "(this was too long to take notes of it)\n"), learner_on(l, 1), free(text), free(q.ids); return 0; }
    answer(s, &q, 1), learner_on(l, 1);
    for (char *line = strtok(q.answer, "\n"); line && n < 8 && strncmp(line, "The person says", 15); line = strtok(NULL, "\n")) {
        while (*line && strchr(" -*\"", *line)) line++;
        long k = strlen(line);
        while (k && strchr(" \t\r*\"", line[k - 1])) line[--k] = 0;
        const int example = strstr(line, "Elm Road") || strstr(line, "sister Ana") || strstr(line, "Hobbs");              /* small models hand back what stands in the examples */
        int known = 0;                                  /* noted a moment ago, or in an earlier message */
        for (long i = 0; i < n; i++) known |= !strcmp(fact[i], line);
        for (long i = 0; learner_fact(l, i); i++) known |= !strcmp(learner_fact(l, i), line);
        if (k > 11 && !known && !example && strncasecmp(line, "nothing", 7) && strncasecmp(line, "worth remembering", 17) && line[k - 1] != '?') fact[n++] = strdup(line);
    }
    for (long i = 0; i < n; i++) fprintf(to, "(noted: %s)\n", fact[i]), tell(s, l, system, fact[i], to, diary);
    free(text), free(q.ids), free(q.answer);
    return n;
}
/* What an earlier conversation has written into the diary: line after line a question, its answer and the fact behind it. A nap then puts all of it into the weights. */
static long remember(Learner *l, const char *system, const char *diary)
{
    char *file = file_read(diary, NULL), *fact = NULL, *question[64], *said[64];
    long n = 0, facts = 0;
    static const char before[] = "You remember this:\n";
    for (char *line = file ? strtok(file, "\n") : NULL;; line = strtok(NULL, "\n")) {
        const Json *j = line && strchr(line, '{') ? json_parse(line) : NULL, *q = json_get(j, "key"), *a = json_get(j, "text"), *h = json_get(j, "hidden");
        if (line && (!q || !a || !h || strncmp(h->text, before, strlen(before)))) continue;
        const char *now = line ? h->text + strlen(before) : "";
        if (n && (strcmp(now, fact) || n == 64)) learner_hear(l, system, fact, question, said, n), facts++, n = 0;
        if (!line) break;
        fact = strdup(now), question[n] = strdup(q->text), said[n++] = strdup(a->text);
    }
    free(file);
    return facts;
}
static void nap(Learner *l, FILE *to, const char *where)
{
    const double since = omp_get_wtime();
    const long facts = learner_nap(l);
    fprintf(to, "(%sall %ld facts in one equation for each block, %.1f s)\n", where, facts, omp_get_wtime() - since), fflush(to);
}

/* What stands in the diary about one fact goes out of it. */
static void strike(const char *diary, const char *fact)
{
    char *file = file_read(diary, NULL), *known = malloc(strlen(fact) + 32), *name = malloc(strlen(diary) + 5);
    if (!file) return;
    sprintf(known, "You remember this:\n%s", fact), sprintf(name, "%s.new", diary);
    FILE *f = fopen(name, "w");
    if (!f) fail("cannot write %s", name);
    for (char *line = file, *end; *line; line = end) {
        end = line + strcspn(line, "\n");
        const char last = *end;
        *end = 0;
        const Json *j = strchr(line, '{') ? json_parse(strdup(line)) : NULL, *h = json_get(j, "hidden");       /* a copy, for the parser writes into it */
        if (*line && !(h && !strcmp(h->text, known))) fprintf(f, "%s\n", line);
        if (last) end++;
    }
    if (fclose(f) || rename(name, diary)) fail("cannot write %s", diary);
    free(file), free(known), free(name);
}
/* Commands for the memory: /tell FACT, /nap, /facts, /forget NUMBER, /off, /on. Gives 0 if it is something else. */
static int command(const Speaker *s, Learner *l, const char *system, const char *line, FILE *to, const char *diary)
{
    if (!strncmp(line, "/tell ", 6)) tell(s, l, system, line + 6, to, diary);
    else if (!strcmp(line, "/nap")) nap(l, to, "");
    else if (!strcmp(line, "/facts")) for (long i = 0; learner_fact(l, i); i++) fprintf(to, "%ld. %s\n", i + 1, learner_fact(l, i));
    else if (!strncmp(line, "/forget ", 8)) {
        const long i = atol(line + 8) - 1;
        const char *fact = learner_fact(l, i);
        if (!fact) { fprintf(to, "(there is no such fact; /facts lists them)\n"); return 1; }
        fprintf(to, "(forgotten: %s)\n", fact);
        if (diary) strike(diary, fact);
        learner_forget(l, i), nap(l, to, "");
    } else if (!strcmp(line, "/off") || !strcmp(line, "/on")) learner_on(l, line[2] == 'n'), fprintf(to, "(%s)\n", line[2] == 'n' ? "with what it was told" : "without what it was told");
    else return 0;
    return 1;
}

int main(int argc, char **argv)
{
    const char *memory = NULL, *module[8], *system = "You are a helpful assistant.", *requests = NULL, *recite = NULL;
    long limit = 256, first = 2;
    int bits = 0, modules = 0;
    long room = 0, together = 0;
    const char *packed = NULL, *learn[4], *diary = NULL;
    int learns = 0;
    long protect = 1024, few = 256, pieces = 384;
    const char *begun = NULL, *keep = NULL, *stay[4];
    int stays = 0;
    int where = 3;
    double insist = 0.1, focus = 0;
    long nap_after = 8, noted = 0;                      /* --listen: a nap after so many facts */
    int listens = 0;
    Window window = {.most = 0};                        /* --turns: every request is a new conversation if it is not given */
    if (argc < 2 || argv[1][0] == '-') fputs(USAGE, stderr), exit(2);
    for (; first + 1 < argc && !strncmp(argv[first], "--", 2); first += 2) {
        const char *s = argv[first], *v = argv[first + 1];
        if (!strcmp(s, "--memory")) memory = v;
        else if (!strcmp(s, "--module") && modules < 8) module[modules++] = v;
        else if (!strcmp(s, "--bits")) bits = atoi(v);
        else if (!strcmp(s, "--room")) room = atol(v);
        else if (!strcmp(s, "--packed")) packed = v;
        else if (!strcmp(s, "--learn") && learns < 4) learn[learns++] = v;
        else if (!strcmp(s, "--protect")) protect = atol(v);
        else if (!strcmp(s, "--learn-rank")) few = atol(v);
        else if (!strcmp(s, "--pieces")) pieces = atol(v);
        else if (!strcmp(s, "--begun")) begun = v;
        else if (!strcmp(s, "--save")) keep = v;
        else if (!strcmp(s, "--keep") && stays < 4) stay[stays++] = v;
        else if (!strcmp(s, "--insist")) insist = atof(v);
        else if (!strcmp(s, "--focus")) focus = atof(v);
        else if (!strcmp(s, "--where")) where = !strcmp(v, "attention") ? 1 : !strcmp(v, "mlp") ? 2 : !strcmp(v, "both") ? 3 : 0;
        else if (!strcmp(s, "--listen")) listens = 1, nap_after = atol(v);
        else if (!strcmp(s, "--turns")) window.most = atol(v) < 32 ? atol(v) : 32;
        else if (!strcmp(s, "--diary")) diary = v;
        else if (!strcmp(s, "--together")) together = atol(v);
        else if (!strcmp(s, "--limit")) limit = atol(v);
        else if (!strcmp(s, "--system")) system = v;
        else if (!strcmp(s, "--requests")) requests = v;
        else if (!strcmp(s, "--recite")) recite = v;
        else fail("do not understand %s\n\n%s", s, USAGE);
    }
    if (!room) room = learns ? listens || window.most ? 1024 : 512 : 2048;
    if (!together) together = learns ? 8 : 1;           /* its own questions are answered side by side */
    if (together < 1 || together > 16) fail("--together can be 1 to 16");
    if (!getenv("OMP_NUM_THREADS")) {
        char *smt = file_read("/sys/devices/system/cpu/smt/active", NULL);
        omp_set_num_threads(omp_get_num_procs() / (smt && *smt == '1' ? 2 : 1));
    }
    double beginning = 0, later = 0;                    /* what a learner needs of the card, in GB */
    long still = 0;                                     /* about so many words shall stay as they are */
    for (int i = 0; i < stays; i++) if (!strstr(stay[i], ".jsonl:")) {
        size_t bytes = 0;
        int *ids;
        char *text = file_read(stay[i], &bytes);
        if (!text) fail("cannot read %s", stay[i]);
        still += tokenizer_ids(tokenizer_open(argv[1]), text, bytes, &ids), free(ids), free(text);
    }
    if (learns) learner_needs(model_open(argv[1]), protect, few, still, where, &beginning, &later);
    Speaker s = speaker_new(argv[1], memory, module, modules, packed, room, bits, together, beginning, later);
    learner_leaves(s.speaking);
    Learner *learner = learns ? learner_new(s.m, s.t, s.b, learn, learns, pieces, 0.3, insist, 10, protect, few, where, begun) : NULL;
    long texts = 0, facts = 0;
    if (learner) learner_focus(learner, focus);
    for (int i = 0; learner && i < stays; i++) texts += learner_keep(learner, system, stay[i]);
    if (learner && diary) facts = remember(learner, system, diary);
    if (texts && learner_still(learner)) fprintf(stderr, "(%ld texts stay exactly as they are; their %ld words take as many directions of each matrix, of %ld in the attention and %ld in the MLP)\n", texts, learner_still(learner), s.m->heads * s.m->d, s.m->units);
    else if (texts) fprintf(stderr, "(every nap teaches %ld texts along, so that they stay)\n", texts);
    int along = 0;
    for (int i = 0; i < stays; i++) along |= strstr(stay[i], ".jsonl:") != NULL;
    if (facts || (learner && along)) nap(learner, stderr, facts ? "from the diary: " : "");         /* before the head and the keys come to the card: a large nap needs the room */
    s = speaker_ready(s);
    char *file = requests || recite ? file_read(requests ? requests : recite, NULL) : NULL;
    if ((requests || recite) && !file) fail("cannot read %s", requests ? requests : recite);
    Request *q = NULL;
    char **key = NULL;                                  /* with --recite: a text without a request gets the same one as in sweep */
    long all = 0, good = 0;
    for (char *line = file ? strtok(file, "\n") : NULL; line; line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *r = json_get(j, requests ? "request" : "key"), *y = json_get(j, "system"), *x = json_get(j, "text"), *told = json_get(j, "tell"), *asked = recite ? json_get(j, "asked") : NULL;
        const Json *heard = json_get(j, "said");
        if (heard && learner) {
            key = realloc(key, (all + 1) * sizeof *key), q = realloc(q, (all + 1) * sizeof *q), key[all] = "";
            q[all] = request_new(&s, system, heard->text, json_number(j, "limit", limit)), q[all++].hear = heard->text;
            continue;
        }
        if (told && learner) { q = realloc(q, (all + 1) * sizeof *q), key = realloc(key, (all + 1) * sizeof *key), key[all] = "", q[all++] = (Request){.tell = told->text}; continue; }
        if (requests ? !r : !x) fail(requests ? "a line without \"request\"" : "a line without \"text\"");
        if (asked && !r) fail("text %ld is only asked for and needs its request as \"key\"", all + 1);
        key = realloc(key, (all + 1) * sizeof *key), key[all] = r ? r->text : request_for(x->text, key, all);
        int *ids = NULL;
        const long most = recite ? tokenizer_ids(s.t, x->text, x->bytes, &ids) + 4 : json_number(j, "limit", limit);
        free(ids);
        q = realloc(q, (all + 1) * sizeof *q), q[all] = request_new(&s, y ? y->text : system, key[all], most);
        if (recite && q[all].n + most > s.room) fail("text %ld needs more than --room %ld", all + 1, s.room);
        q[all].expect = recite ? x->text : NULL, q[all].system = y ? y->text : NULL;
        if (asked) key[all] = "";
        all++;
    }
    for (long i = 0, n; i < all; i += n) {
        if (q[i].hear) {
            char *fact[8];
            answer(&s, q + i, 1), printf("{\"said\": "), quoted(q[i].hear), printf(", \"answer\": "), quoted(q[i].answer), printf(", \"noted\": [");
            const long k = hear(&s, learner, system, q[i].hear, stderr, diary, fact);
            for (long f = 0; f < k; f++) printf("%s", f ? ", " : ""), quoted(fact[f]), free(fact[f]);
            printf("]}\n"), fflush(stdout), noted += k, n = 1;
            if (noted >= nap_after) nap(learner, stderr, ""), noted = 0;
            continue;
        }
        if (q[i].tell) { if (!command(&s, learner, system, q[i].tell, stderr, diary)) tell(&s, learner, system, q[i].tell, stderr, diary); n = 1; continue; }
        for (n = 1; i + n < all && n < 8 * together && !q[i + n].tell && !q[i + n].hear;) n++;    /* so many at a time that answers appear on the way */
        answer(&s, q + i, n);
        for (long k = i; k < i + n; k++) {
            if (recite) { good += !strcmp(q[k].answer, q[k].expect); continue; }
            printf("{\"request\": "), quoted(q[k].request);
            if (q[k].system) printf(", \"system\": "), quoted(q[k].system);
            printf(", \"answer\": "), quoted(q[k].answer), printf("}\n");
        }
        fflush(stdout);
    }
    if (recite) printf("%ld of %ld texts recited word for word\n", good, all);
    for (long i = first; i < argc && !file; i++) {
        if (learner && command(&s, learner, system, argv[i], stdout, diary)) continue;
        char *a = ask(&s, system, argv[i], limit);
        printf("%s\n", a), free(a);
    }
    if (!file && first >= argc)
        for (char line[65536]; printf("> "), fflush(stdout), fgets(line, sizeof line, stdin);) {
            line[strcspn(line, "\n")] = 0;
            if (!*line) continue;
            if (learner && command(&s, learner, system, line, stdout, diary)) continue;
            Request long_one = request_after(&s, system, NULL, line, limit);
            free(long_one.ids);
            if (long_one.n + limit > s.room) { printf("(this is too long for --room %ld)\n", s.room); continue; }
            char *a = ask_on(&s, &window, system, line, limit), *fact[8];
            printf("%s\n", a), fflush(stdout), free(a);
            if (!learner || !listens) continue;
            const long k = hear(&s, learner, system, line, stdout, diary, fact);
            for (long f = 0; f < k; f++) free(fact[f]);
            if ((noted += k) >= nap_after) nap(learner, stdout, ""), noted = 0;
        }
    if (learner && keep) learner_save(learner, keep);
    return 0;
}

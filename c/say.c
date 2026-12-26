/* say - asks a model, with or without a memory that `sweep` has written.
 *
 * The whole model is in memory in 32 bits, four times the number of its weights in
 * bytes. It answers greedily, one token at a time. */
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    "                   equation for each block, so that no fact stands behind another. /off and /on switch the memory. F is ordinary text on\n"
    "                   which it shall stay as it is; up to 4 files\n"
    "  --diary F        writes down what it was told, with its own questions and answers, as a lesson for sweep: the\n"
    "                   quick memory of the day can be taught slowly at night, with less harm\n"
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

static Speaker speaker_new(const char *folder, const char *memory, const char *const *module, int modules, const char *packed, long room, int bits, long together)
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
    long used = 0, plugged = 0;
    float *buffer = NULL;
    Block widest;                                       /* has every adapter that some block has: the tape needs room for them */
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &s.b[L];
        *b = block_new(m);
        if (!buffer) buffer = ram(block_buffer(b));
        for (int i = 0; from && i < SEVEN; i++) drop(b->m[i].W), b->m[i].W = NULL;      /* they come from the packed file */
        block_read(b, m, L, buffer);
        if (a) used += block_recall(b, m, L, a, scale, buffer);         /* the memory is added to the matrices themselves */
        if (packed || (bits == 4 && !getenv("SAY_UNPACKED"))) {     /* the variable is for the test that both give the same answers */
            if (!s.slice) s.slice = card(block_buffer(b) > (size_t)SLICE * m->width ? block_buffer(b) : (size_t)SLICE * m->width);
            block_pack(b, buffer, s.slice, from);
        } else if (bits) block_round(b, bits, buffer, NULL, 0, DOWN, NULL);
        if (modules) plugged += block_plug(b, m, L, beside, strength, modules);
        if (!L) widest = *b;
        for (int i = 0; i < SEVEN; i++) if (b->m[i].A) widest.m[i].A = b->m[i].A, widest.rank = b->rank, widest.rank_experts = b->rank_experts;
        s.K[L] = card(together * room * m->groups * m->d), s.V[L] = card(together * room * m->groups * m->d);
    }
    drop(buffer);
    if (memory && !used) fail("nothing in %s fits this model", memory);
    if (modules && !plugged) fail("nothing in %s fits this model", module[0]);
    const long rows = room < PROMPT ? room : PROMPT;
    s.tape = tape_new(&widest, rows < 16 ? 16 : rows, m->heads * rows * room, room, m->theta, 0);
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
typedef struct { int *ids, *out; long n, limit, said, before; int last, done; const char *request, *system, *expect, *tell; char *answer; } Request;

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
static Request request_new(const Speaker *s, const char *system, const char *request, long limit)
{
    char *prompt = malloc(strlen(system) + strlen(request) + 256);
    int *a, *b;
    /* in two pieces, as in sweep: the request may not join with the system's text */
    const long na = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s", s->m->system, system), &a);
    const long nb = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s%s", s->m->user, request, s->m->answer), &b);
    Request q = {.n = na + nb, .limit = limit, .request = request, .system = system, .ids = malloc((na + nb) * sizeof(int))};
    memcpy(q.ids, a, na * sizeof(int)), memcpy(q.ids + na, b, nb * sizeof(int));
    if (q.n >= s->room) fail("a request is too long for --room %ld: it has %ld tokens", s->room, q.n);
    free(prompt), free(a), free(b);
    return q;
}
static char *ask(const Speaker *s, const char *system, const char *request, long limit)
{
    Request q = request_new(s, system, request, limit);
    answer(s, &q, 1), free(q.ids);
    return q.answer;
}
static void quoted_to(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++)
        if (*s == '"' || *s == '\\') fprintf(f, "\\%c", *s);
        else if (*s == '\n') fprintf(f, "\\n");
        else if ((unsigned char)*s < 32) fprintf(f, "\\u%04x", *s);
        else fputc(*s, f);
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
static void tell(const Speaker *s, Learner *l, const char *system, const char *fact, FILE *to, const char *diary)
{
    enum { MOST = 16 };
    const double since = omp_get_wtime();
    Request wish[2], q[MOST];
    char *text[2], *question[MOST], *said[MOST], *known = malloc(strlen(system) + strlen(fact) + 64);
    long n = 0, m = 0;
    learner_on(l, 0);                                   /* what was told earlier has no voice here */
    for (int i = 0; i < 2; i++) text[i] = malloc(strlen(WISH[i]) + strlen(fact) + 1), sprintf(text[i], WISH[i], fact), wish[i] = request_new(s, system, text[i], 180);
    answer(s, wish, 2);
    for (int i = 0; i < 2; i++)
        for (char *line = strtok(wish[i].answer, "\n"); line && n < MOST; line = strtok(NULL, "\n")) {
            while (*line && strchr(" -*.)0123456789\"", *line)) line++;
            long k = strlen(line);
            while (k && strchr(" \t\r*\"", line[k - 1])) line[--k] = 0;         /* some models end their lines with blanks */
            int twice = 0;
            for (long j = 0; j < n; j++) twice |= !strcmp(question[j], line);
            if (k > 8 && line[k - 1] == '?' && !twice && !strstr(line, "Tom Hale")) question[n++] = line;
        }
    sprintf(known, "%s\n\nYou remember this:\n%s", system, fact);
    for (long i = 0; i < n; i++) q[i] = request_new(s, known, question[i], 48);
    if (n) answer(s, q, n);
    for (long i = 0; i < n; i++) if (*q[i].answer) question[m] = question[i], said[m++] = q[i].answer;
    learner_on(l, 1);
    const double middle = omp_get_wtime();
    const long rows = m ? learner_tell(l, system, fact, question, said, m) : 0;
    FILE *f = diary && m ? fopen(diary, "a") : NULL;
    if (diary && m && !f) fail("cannot write %s", diary);
    for (long i = 0; f && i < m; i++) {                 /* sweep shows "hidden" to the teacher only */
        fprintf(f, "{\"key\": "), quoted_to(f, question[i]), fprintf(f, ", \"text\": "), quoted_to(f, said[i]), fprintf(f, ", \"hidden\": ");
        sprintf(known, "You remember this:\n%s", fact), quoted_to(f, known), fprintf(f, "}\n");
    }
    if (f) fclose(f);
    if (m) fprintf(to, "(learned from %ld questions of its own, %ld tokens: %.1f s for the questions, %.1f s for the weights)\n", m, rows, middle - since, omp_get_wtime() - middle);
    else fprintf(to, "(it found no question about this and learned nothing)\n");
    for (int i = 0; i < 2; i++) free(text[i]), free(wish[i].ids), free(wish[i].answer);
    for (long i = 0; i < n; i++) free(q[i].ids), free(q[i].answer);
    free(known), fflush(to);
}
static void nap(Learner *l, FILE *to)
{
    const double since = omp_get_wtime();
    const long facts = learner_nap(l);
    fprintf(to, "(all %ld facts in one equation for each block, %.1f s)\n", facts, omp_get_wtime() - since), fflush(to);
}

int main(int argc, char **argv)
{
    const char *memory = NULL, *module[8], *system = "You are a helpful assistant.", *requests = NULL, *recite = NULL;
    long limit = 256, first = 2;
    int bits = 0, modules = 0;
    long room = 0, together = 0;
    const char *packed = NULL, *learn[4], *diary = NULL;
    int learns = 0;
    if (argc < 2 || argv[1][0] == '-') fputs(USAGE, stderr), exit(2);
    for (; first + 1 < argc && !strncmp(argv[first], "--", 2); first += 2) {
        const char *s = argv[first], *v = argv[first + 1];
        if (!strcmp(s, "--memory")) memory = v;
        else if (!strcmp(s, "--module") && modules < 8) module[modules++] = v;
        else if (!strcmp(s, "--bits")) bits = atoi(v);
        else if (!strcmp(s, "--room")) room = atol(v);
        else if (!strcmp(s, "--packed")) packed = v;
        else if (!strcmp(s, "--learn") && learns < 4) learn[learns++] = v;
        else if (!strcmp(s, "--diary")) diary = v;
        else if (!strcmp(s, "--together")) together = atol(v);
        else if (!strcmp(s, "--limit")) limit = atol(v);
        else if (!strcmp(s, "--system")) system = v;
        else if (!strcmp(s, "--requests")) requests = v;
        else if (!strcmp(s, "--recite")) recite = v;
        else fail("do not understand %s\n\n%s", s, USAGE);
    }
    if (!room) room = learns ? 512 : 2048;
    if (!together) together = learns ? 8 : 1;           /* its own questions are answered side by side */
    if (together < 1 || together > 16) fail("--together can be 1 to 16");
    if (!getenv("OMP_NUM_THREADS")) {
        char *smt = file_read("/sys/devices/system/cpu/smt/active", NULL);
        omp_set_num_threads(omp_get_num_procs() / (smt && *smt == '1' ? 2 : 1));
    }
    const Speaker s = speaker_new(argv[1], memory, module, modules, packed, room, bits, together);
    Learner *learner = learns ? learner_new(s.m, s.t, s.b, learn, learns, 384, 0.3, 0.3, 10) : NULL;
    char *file = requests || recite ? file_read(requests ? requests : recite, NULL) : NULL;
    if ((requests || recite) && !file) fail("cannot read %s", requests ? requests : recite);
    Request *q = NULL;
    char **key = NULL;                                  /* with --recite: a text without a request gets the same one as in sweep */
    long all = 0, good = 0;
    for (char *line = file ? strtok(file, "\n") : NULL; line; line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *r = json_get(j, requests ? "request" : "key"), *y = json_get(j, "system"), *x = json_get(j, "text"), *told = json_get(j, "tell");
        if (told && learner) { q = realloc(q, (all + 1) * sizeof *q), key = realloc(key, (all + 1) * sizeof *key), key[all] = "", q[all++] = (Request){.tell = told->text}; continue; }
        if (requests ? !r : !x) fail(requests ? "a line without \"request\"" : "a line without \"text\"");
        key = realloc(key, (all + 1) * sizeof *key), key[all] = r ? r->text : request_for(x->text, key, all);
        int *ids = NULL;
        const long most = recite ? tokenizer_ids(s.t, x->text, x->bytes, &ids) + 4 : json_number(j, "limit", limit);
        free(ids);
        q = realloc(q, (all + 1) * sizeof *q), q[all] = request_new(&s, y ? y->text : system, key[all], most);
        if (recite && q[all].n + most > s.room) fail("text %ld needs more than --room %ld", all + 1, s.room);
        q[all].expect = recite ? x->text : NULL, q[all].system = y ? y->text : NULL, all++;
    }
    for (long i = 0, n; i < all; i += n) {
        if (q[i].tell && !strcmp(q[i].tell, "/nap")) { nap(learner, stderr), n = 1; continue; }
        if (q[i].tell) { tell(&s, learner, system, q[i].tell, stderr, diary), n = 1; continue; }
        for (n = 1; i + n < all && n < 8 * together && !q[i + n].tell;) n++;    /* so many at a time that answers appear on the way */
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
        if (learner && !strcmp(argv[i], "/nap")) { nap(learner, stdout); continue; }
        if (learner && !strncmp(argv[i], "/tell ", 6)) { tell(&s, learner, system, argv[i] + 6, stdout, diary); continue; }
        char *a = ask(&s, system, argv[i], limit);
        printf("%s\n", a), free(a);
    }
    if (!file && first >= argc)
        for (char line[65536]; printf("> "), fflush(stdout), fgets(line, sizeof line, stdin);) {
            line[strcspn(line, "\n")] = 0;
            if (!*line) continue;
            if (learner && !strncmp(line, "/tell ", 6)) { tell(&s, learner, system, line + 6, stdout, diary); continue; }
            if (learner && !strcmp(line, "/nap")) { nap(learner, stdout); continue; }
            if (learner && (!strcmp(line, "/off") || !strcmp(line, "/on"))) { learner_on(learner, line[2] == 'n'), printf("(%s)\n", line[2] == 'n' ? "with what it was told" : "without what it was told"); continue; }
            char *a = ask(&s, system, line, limit);
            printf("%s\n", a), free(a);
        }
    return 0;
}

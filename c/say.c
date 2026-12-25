/* say - asks a model, with or without a memory that `sweep` has written.
 *
 * The whole model is in memory in 32 bits, four times the number of its weights in
 * bytes. It answers greedily, one token at a time. */
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "load.h"
#include "ops.h"

static const char USAGE[] =
    "usage: say MODEL_FOLDER [options] [REQUEST...]\n"
    "\n"
    "  --memory F       an adapter folder of sweep (or any LoRA adapter of the PEFT library)\n"
    "  --bits N         the weights rounded to N binary digits, with the memory in them. With 4 they are kept packed,\n"
    "                   so a model of 14 billion parameters runs in 11 GB\n"
    "  --packed F       the rounded model that sweep --packed wrote; MODEL_FOLDER still gives the words and the norms\n"
    "  --room 2048      tokens of a conversation at most\n"
    "  --limit 256      tokens per answer at most\n"
    "  --system TEXT    what the model is told first; You are a helpful assistant. if not given\n"
    "  --requests F     answers every line {\"request\": \"...\"} of a file (\"system\" and \"limit\" may be\n"
    "                   added) and prints it with its \"answer\": this makes the file for sweep --similar\n"
    "  --recite F       asks for every text of a file for sweep and compares\n"
    "Without a request it reads them from the terminal, one per line.\n";

typedef struct {
    const Model *m;
    const Tokenizer *t;
    Block *b;
    Tape *tape;
    float **K, **V, *head, *normed, *score, *best, *place, *sum, *norm, *in;
    float *slice, *weight;              /* with packed weights: room for one matrix, and the head's scales (it is kept in 16 bits) */
    long room;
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

static Speaker speaker_new(const char *folder, const char *memory, const char *packed, long room, int bits)
{
    Speaker s = {.m = model_open(folder), .t = tokenizer_open(folder), .room = room};
    const Model *m = s.m, *a = NULL;
    double scale = 1;
    if (memory) a = memory_open(memory, &scale);
    FILE *from = packed ? fopen(packed, "rb") : NULL;
    if (packed && !from) fail("cannot read %s", packed);
    if (packed && memory) fail("the packed model already has its memory in the weights");
    s.b = calloc(m->blocks, sizeof *s.b), s.K = calloc(m->blocks, sizeof *s.K), s.V = calloc(m->blocks, sizeof *s.V);
    long used = 0;
    float *buffer = NULL;
    for (long L = 0; L < m->blocks; L++) {
        Block *b = &s.b[L];
        *b = block_new(m);
        if (!buffer) buffer = ram(block_buffer(b));
        block_read(b, m, L, buffer);
        if (a) used += block_recall(b, m, L, a, scale, buffer);         /* the memory is added to the matrices themselves */
        if (packed || (bits == 4 && !getenv("SAY_UNPACKED"))) {     /* the variable is for the test that both give the same answers */
            if (!s.slice) s.slice = card(block_buffer(b) > (size_t)SLICE * m->width ? block_buffer(b) : (size_t)SLICE * m->width);
            block_pack(b, buffer, s.slice, from);
        } else if (bits) block_round(b, bits, buffer, NULL, NULL);
        s.K[L] = card(room * m->groups * m->d), s.V[L] = card(room * m->groups * m->d);
    }
    drop(buffer);
    if (memory && !used) fail("nothing in %s fits this model", memory);
    const long rows = room < PROMPT ? room : PROMPT;
    s.tape = tape_new(s.b, rows, m->heads * rows * room, room, m->theta, 0);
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
    s.normed = card(m->width), s.score = card(m->tokens), s.best = card(1), s.place = card(1), s.sum = card(1), s.in = ram(rows * m->width);
    return s;
}

static long answer(const Speaker *s, const int *ids, long n, long limit, int *out)
{
    const long H = s->m->width;
    const Tensor *e = model_tensor(s->m, "model.embed_tokens.weight");
    const int end = tokenizer_id(s->t, s->m->end);
    long said = 0;
    int last = 0;
    for (long before = 0, rows = 0; said < limit; before += rows) {
        rows = before >= n ? 1 : n - before < s->tape->rows ? n - before : s->tape->rows;       /* the prompt in pieces, then one token after the other */
        if (before + rows > s->room) break;
        for (long r = 0; r < rows; r++) tensor_read(e, (before + r < n ? ids[before + r] : last) * H, H, s->in + r * H);
        if (s->m->lift != 1) for (long i = 0; i < rows * H; i++) s->in[i] *= s->m->lift;
        move(s->tape->x, s->in, rows * H);
        for (long L = 0; L < s->m->blocks; L++) {
            forward_on(&s->b[L], s->tape, s->K[L], s->V[L], rows, before);
            move(s->tape->x, s->tape->y, rows * H);
        }
        if (before + rows < n) continue;
        float best = -1e30f, place = 0;
        rms_norm(s->normed, NULL, s->tape->x + (rows - 1) * H, s->norm, 1, H, s->m->eps);
        if (!s->slice) gemm(0, 1, 1, s->m->tokens, H, 1, s->normed, H, s->head, H, 0, s->score, s->m->tokens);
        for (long v = 0; s->slice && v < s->m->tokens; v += SLICE) {
            const long k = s->m->tokens - v < SLICE ? s->m->tokens - v : SLICE;
            lengthen(s->slice, s->head + v * H / 2, s->weight[v / SLICE], k * H);
            gemm(0, 1, 1, k, H, 1, s->normed, H, s->slice, H, 0, s->score + v, k);
        }
        move(s->best, &best, 1);
        zero(s->sum, 1), tally(s->best, s->place, s->sum, s->score, 1, s->m->tokens, 0);
        move(&place, s->place, 1);
        last = place;
        if (last == end) break;
        out[said++] = last;
    }
    return said;
}
static char *ask(const Speaker *s, const char *system, const char *request, long limit, int **ids, long *n)
{
    char *prompt = malloc(strlen(system) + strlen(request) + 256);
    int *in, *out = malloc((limit + 1) * sizeof *out), *a, *b;
    /* in two pieces, as in sweep: the request may not join with the system's text */
    const long na = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s", s->m->system, system), &a);
    const long nb = tokenizer_ids(s->t, prompt, sprintf(prompt, "%s%s%s", s->m->user, request, s->m->answer), &b);
    in = malloc((na + nb) * sizeof *in), memcpy(in, a, na * sizeof *in), memcpy(in + na, b, nb * sizeof *in);
    if (na + nb >= s->room) fail("a request is too long");
    const long k = answer(s, in, na + nb, limit, out);
    char *text = tokenizer_text(s->t, out, k);
    free(prompt), free(in), free(a), free(b);
    if (ids) *ids = out, *n = k; else free(out);
    return text;
}
static void quoted(const char *s)
{
    putchar('"');
    for (; *s; s++)
        if (*s == '"' || *s == '\\') printf("\\%c", *s);
        else if (*s == '\n') printf("\\n");
        else if ((unsigned char)*s < 32) printf("\\u%04x", *s);
        else putchar(*s);
    putchar('"');
}

int main(int argc, char **argv)
{
    const char *memory = NULL, *system = "You are a helpful assistant.", *requests = NULL, *recite = NULL;
    long limit = 256, first = 2;
    int bits = 0;
    long room = 2048;
    const char *packed = NULL;
    if (argc < 2 || argv[1][0] == '-') fputs(USAGE, stderr), exit(2);
    for (; first + 1 < argc && !strncmp(argv[first], "--", 2); first += 2) {
        const char *s = argv[first], *v = argv[first + 1];
        if (!strcmp(s, "--memory")) memory = v;
        else if (!strcmp(s, "--bits")) bits = atoi(v);
        else if (!strcmp(s, "--room")) room = atol(v);
        else if (!strcmp(s, "--packed")) packed = v;
        else if (!strcmp(s, "--limit")) limit = atol(v);
        else if (!strcmp(s, "--system")) system = v;
        else if (!strcmp(s, "--requests")) requests = v;
        else if (!strcmp(s, "--recite")) recite = v;
        else fail("do not understand %s\n\n%s", s, USAGE);
    }
    if (!getenv("OMP_NUM_THREADS")) {
        char *smt = file_read("/sys/devices/system/cpu/smt/active", NULL);
        omp_set_num_threads(omp_get_num_procs() / (smt && *smt == '1' ? 2 : 1));
    }
    const Speaker s = speaker_new(argv[1], memory, packed, room, bits);
    char *file = requests || recite ? file_read(requests ? requests : recite, NULL) : NULL;
    if ((requests || recite) && !file) fail("cannot read %s", requests ? requests : recite);
    long good = 0, all = 0;
    for (char *line = file ? strtok(file, "\n") : NULL; line; line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *q = json_get(j, requests ? "request" : "key"), *y = json_get(j, "system"), *x = json_get(j, "text");
        if (!q || (recite && !x)) fail(requests ? "a line without \"request\"" : "a line without \"key\" and \"text\"");
        int *ids = NULL;
        long room = json_number(j, "limit", limit);
        if (recite) room = tokenizer_ids(s.t, x->text, x->bytes, &ids) + 4, free(ids);
        char *a = ask(&s, y ? y->text : system, q->text, room, NULL, NULL);
        if (requests) {
            printf("{\"request\": "), quoted(q->text);
            if (y) printf(", \"system\": "), quoted(y->text);
            printf(", \"answer\": "), quoted(a), printf("}\n");
        } else good += !strcmp(a, x->text);
        all++;
        fflush(stdout);
        free(a);
    }
    if (recite) printf("%ld of %ld texts recited word for word\n", good, all);
    for (long i = first; i < argc && !file; i++) { char *a = ask(&s, system, argv[i], limit, NULL, NULL); printf("%s\n", a), free(a); }
    if (!file && first >= argc)
        for (char line[65536]; printf("> "), fflush(stdout), fgets(line, sizeof line, stdin);) {
            line[strcspn(line, "\n")] = 0;
            if (!*line) continue;
            char *a = ask(&s, system, line, limit, NULL, NULL);
            printf("%s\n", a), free(a);
        }
    return 0;
}

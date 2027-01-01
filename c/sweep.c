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
#include <unistd.h>

#include "equation.h"
#include "load.h"
#include "rounding.h"
#include "ops.h"
#include "polar.h"
#include "quick.h"
#include "states.h"
#include "tests.h"

static const char USAGE[] =
    "usage: sweep MODEL_FOLDER TEXTS.jsonl OUTPUT_FOLDER [options]\n"
    "\n"
    "TEXTS.jsonl has one text per line, {\"text\": \"...\", \"key\": \"...\"}. The key is the request that\n"
    "shall bring the text back; without one it is: Repeat the text that begins with \"...\" word for word.\n"
    "A line may have \"hidden\": \"...\" too. Then the teacher does not see the text beforehand but this, as part\n"
    "of its system prompt, and the student learns to answer the key with the text without having seen it.\n"
    "With \"system\": \"...\" a line has its own system prompt. A text that shall come in every setting is taught in several.\n"
    "With \"asked\": \"name\" it is not taught, only asked for at the end; what comes is counted for each name.\n"
    "A line may be a whole conversation with deleted parts: \"history\": [all token numbers], \"rows\": one letter for each. D: deleted; K: stays,\n"
    "with the state that the untouched model has after the shorter conversation; T: stays, and shall get the state of the teacher, who reads\n"
    "everything; A: like T, for the end of the line, which is counted (at least one, behind a T).\n"
    "M: visible context, with zero direct loss. Like K or T, it precedes the final T and A rows.\n"
    "With \"named\": \"...\", the words of the key that name the text, the words before them keep the states that the model has without the\n"
    "text: until then nobody can know which text is meant, though the teacher has read it already.\n"
    "  --one-teacher   taught lines need integer \"part\" >= 1 and one \"leads\": true per part.\n"
    "                  Share targets from the row before the answer through its last row.\n"
    "  --companions J   taught lines also need \"asks\" (the start of the wording) and \"named\". Share teacher states while the\n"
    "                   request still fits other passages, trying J of them, longest common token prefixes first. States stay in RAM.\n"
    "  --shared-with-untouched BETA   share of the untouched state on these rows (default 0.5)\n"
    "The adapters go to OUTPUT_FOLDER in the format of the PEFT library.\n"
    "\n"
    "  --method train   train the adapters step by step, or\n"
    "         equation  solve one ridge equation for the MLP's last matrix: faster, holds less, harms more, or\n"
    "         measure   teach nothing, but run the tests with a finished memory (--memory) or with rounded weights\n"
    "                   (--bits), or\n"
    "         look      teach nothing. For every block: how much of a text does the teacher fetch from its prompt\n"
    "                   there, and which experts does the text visit? Lines of TEXTS.jsonl may name a \"group\" of\n"
    "                   texts; OUTPUT_FOLDER/look.tsv has one row for every block and group\n"
    "  --texts N        only the first N texts\n"
    "  --steps 1000     training steps per block\n"
    "  --batch 16       texts per step\n"
    "  --rank 64        size of the adapters (256 for the equation)\n"
    "  --ranks LIST     some blocks learn with less: 1-14:32,15-28:96 gives the blocks 1 to 14 only 32 of the directions of --rank, which\n"
    "                   must be the largest of them. Blocks that are not named get all of them. LIST may also be a file with seven numbers for\n"
    "                   every block, a line each: the ranks of Q K V O GATE UP DOWN\n"
    "  --dense LIST     in these blocks (4,7,9-12 or all) the matrices themselves learn, all their numbers, without adapters. The other blocks\n"
    "                   learn with --rank. A good rate is a third or a tenth of that for adapters. The change is saved as an adapter with the\n"
    "                   identity as one of its factors. With \"all\" and --packed only the rounded model is written: so whole matrices of a large\n"
    "                   model can learn, for the card holds one block, Adam's two averages for it, and the gradient of one matrix at a time\n"
    "  --strength 1e-5  of the ridge in the equation\n"
    "  --short-rows     keeps the rows of the experts' equation in 16-bit floats (by itself if there are very many)\n"
    "  --refine 300     refinements of the equation at most, in models with experts. There the equation has full\n"
    "                   rank and is not saved: it only shows how much fits\n"
    "  --rank-experts 8 size of the adapters on each expert, in models that have them\n"
    "  --rate 1e-3      learning rate; it rises for 30 steps and then falls to 5%\n"
    "  --unseen N       one of every N pieces of ordinary text is never learned from; how far it moves is printed\n"
    "  --polar          other steps than Adam's, see polar.h; the rate has another meaning then: 0.03\n"
    "  --follow         with --polar: the rate is multiplied by the size of the error that is left, the square root of the loss. Then no step\n"
    "                   is larger than what is still to be learned, also in blocks with little to learn; a good rate is about 0.2\n"
    "  --decay 0        with --polar: both halves of the adapters shrink by this times the rate in every step\n"
    "  --try \"R ...\"    teaches each block once with every setting R, all from the same start, prints what they leave and goes on with\n"
    "                   the best. R is a rate, and behind it, with commas, what else is different: 0.03,polar,decay0.5 or 0.001,steps800\n"
    "  --blocks A-B     teach only these blocks, counted from 1\n"
    "  --finish N       after the training a ridge equation fits the MLP's last matrix once more to what the block\n"
    "                   still lacks; the best map of rank N for it joins the adapter\n"
    "  --ridge 0.01     how strongly this fit and the one of --rule refit are held back\n"
    "  --damp 0.01      the same for the error feedback of --rule feedback and refit\n"
    "  --only PART      adapters in one part of the block only: attention, mlp, or down (the MLP's last matrix)\n"
    "  --bits N         the student's weights keep N binary digits (4: the numbers of llama.cpp's Q4_0). A block is\n"
    "                   taught in full, then its memory goes into the weights, they are rounded, and the next\n"
    "                   block learns on what the rounded one puts out. The teacher is never rounded\n"
    "  --rule NAME      how --bits rounds: plain (as Q4_0 does), scales (chosen by how much each input is used),\n"
    "                   feedback (each column makes up for the errors of the others, as in GPTQ), or refit (and the\n"
    "                   last matrix is fitted to what the rounded block still lacks); --plain is short for the first\n"
    "  --steps-below N  with --bits and --blocks: the blocks below the taught ones get N steps to repair their rounding\n"
    "  --module         with --bits: the published weights are rounded first, all by the plain rule, and the memory stays\n"
    "                   beside them in full, as a module that can be plugged in and taken off (say --bits 4 --module F)\n"
    "  --packed F       with --bits 4: writes the rounded model there, for say --packed\n"
    "  --memory F       for --method measure: an adapter folder of sweep; given several times, all of them together\n"
    "  --weights F      for --method measure: the student has the weights of a file that --packed has written\n"
    "  --base F         the rounded model that --packed has written to F takes the place of the published one, for the teacher and for the\n"
    "                   student. What is learned is a module for it (say --packed F --module OUT). It holds its lesson and no repairs of\n"
    "                   the rounding, so several such modules can be on at the same time\n"
    "  --inputs own     a block learns on what the taught blocks below it really produce;\n"
    "           teacher ... on the teacher's states (the rule of v4.6: errors add up)\n"
    "           FOLDER ... on the states of the student that an earlier lesson has made. So all blocks can learn at the same time,\n"
    "           in rounds: first on the teacher's states, then on the path of the last round's student\n"
    "           untaught ... on the states of the model as it is, without the text in the prompt\n"
    "  --go-on          with --inputs FOLDER: each block begins with what that student has learned there, not with zero\n"
    "  --begin FOLDER   the same with --inputs own: each block begins with what the student in FOLDER has learned there, and learns on the\n"
    "                   path of this run. So lessons that all blocks had at the same time can be joined by a short sweep; with --steps 0\n"
    "                   and --rule refit it takes one equation for each block and no training\n"
    "  --begin F        the same if F is a rounded model that --packed has written: a second round of a lesson with --dense all. --focus\n"
    "                   then weighs what that student still lacks\n"
    "  --between \"0 0.5 1\"  what enters a block lies somewhere between the teacher's states (0) and those of the student that --inputs names (1),\n"
    "                   and the target is always the teacher's: the block learns to damp the errors that really arrive\n"
    "  --per text       each text has its own share; or each word, or each number\n"
    "  --focus 0        above 0: words of the lesson count the more, the further the block still is from their target before it learns: by the\n"
    "                   square of this distance over its mean, to this power (at least 0.05 and at most 20 times), with the same sum\n"
    "  --renew 0        with --focus and --dense all: so many times during the lesson of a block this distance is measured again, for a mistake\n"
    "                   can also be made by the lesson itself. A word then counts by the mean of the two weights, the first and the new one\n"
    "  --ordinary F...  text files that the model shall go on treating as it does now\n"
    "  --windows 384    pieces of 128 tokens taken from them\n"
    "  --pieces 8       so many of these in each step\n"
    "  --similar F      requests that resemble the taught ones, with the model's own answers:\n"
    "                   lines {\"request\": \"...\", \"answer\": \"...\"} or a list of {\"ids\": [...]}\n"
    "  --weight 1       weight of the ordinary text, and of the similar requests, against the taught texts\n"
    "  --tests F        measures what the memory does to the rest of the model (file format: tests.h)\n"
    "  --tests-before F keeps in F what the untouched model answers, for later runs with the same model and tests\n"
    "  --states ram     where all states wait: ram, card, or auto; or short: in main memory with 16 bits for each number, in half of the room.\n"
    "                   Each row has a scale of its own, and 11 binary digits of every number stay\n"
    "  --card GB        arrays may take so much of the card and no more (CUDA itself needs some 0.3 GB beside them). What is free is used\n"
    "                   otherwise, for products that would have to be computed again in every step\n"
    "  --keep F         takes the adapters of an earlier run from its folder F instead of teaching; only the blocks\n"
    "  --again A-B      are taught again\n"
    "  --watch N        prints the loss every N steps\n"
    "  --teacher-states FOLDER   keeps the teacher's states in a file there: for more text than main memory can hold\n"
    "  --shown 3        finished recitations in the teacher's prompt\n"
    "  --exact          no reduced precision in the training steps. By default a card rounds the factors of its products to 10\n"
    "                   binary digits (TF32)\n"
    "  --mixed          a run that was stopped may go on with other products (--exact, --brief or neither) than it began\n"
    "  --brief          the fast way on a card: in the training steps the products with the weights are in bfloat16, the form in\n"
    "                   which models are published (7 binary digits), and all other products of the sweep in TF32\n"
    "  --bound N        a word whose error is more than N times its own size (in squares) counts by the root of it: 1 keeps single words that\n"
    "                   turn into giants from deciding a step. Without it every word counts by the square of its error\n"
    "  --one-in 1       an experiment: in each step the error counts at one token in N, drawn by chance, with N times its weight\n"
    "  --by-the-book    training steps as block.c writes them down, not the quick ones: the same gradients, for comparisons\n"
    "  --clock          prints how long the parts of the work on each block take, and how much of the card was needed so far\n"
    "  --seed 1\n"
    "  --tokens-to F    only writes the prepared lesson there, as numbers of tokens, for ../fortran/menard\n"
    "\n"
    "A run that was stopped goes on after its last finished block if it is started again in the same way.\n";

typedef struct {
    const char *model, *texts, *out, *ordinary[16], *similar, *states, *tests, *known, *teacher_states, *memory, *packed, *weights, *tokens, *keep, *tries, *ranks, *path, *dense, *base, *begin, *recall[8];
    float mix[8];                       /* the shares of --between, `mixes` of them */
    int mixes, per, memories;           /* memory: the names of the folders in recall[] */
    long shown, files, most, steps, batch, rank, rank_experts, refine, first, last, windows, seed;
    double rate, decay, weight, strength, ridge, damp, bound, judged;     /* judged: the bound by which attempts are compared */
    unsigned which;                     /* one bit for every matrix that gets adapters */
    int teacher, exact, equation, brief, look, measure, bits, rule, module, mixed, book, polar, follow;
    long below, again_first, again_last, watch, extra, one_in, pieces, unseen, slim, renew;
    int whole, go_on;                   /* in the block at work the matrices themselves learn (--dense); it begins where the earlier student stands (--go-on), */
    const float *from;                  /* with these factors */
    long companions;
    int one_teacher;
    double beta, focus;
    const long *slims;                  /* --ranks with a file: what the seven matrices of the block at work get */
    size_t way;                         /* see block_load() */
    long step_rows;                     /* room for a training step: tokens and attention weights */
    size_t step_weights;
} Options;
static const char *const RULE[] = {"plain", "scales", "feedback", "refit"};    /* in the order of rounding.h */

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
static double available_ram(void)                       /* in bytes */
{
    double kb = 0;
    char line[256];
    FILE *f = fopen("/proc/meminfo", "r");
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lf", &kb) == 1) break;
    if (f) fclose(f);
    return kb ? kb * 1024 : 4e9;
}
/* --clock: how long the parts of the work on a block take. Each call gives the time since the one before to `what`. */
static struct { const char *what; double seconds; } part_[24];
static double lap_at, high_;             /* the most that the card has held, */
static const char *where_;              /* and for which part of the work */
static int parts_, clocked;
static void lap(const char *what)
{
    if (!clocked) return;
    finish();
    const double t = now();
    int i = 0;
    while (what && i < parts_ && strcmp(part_[i].what, what)) i++;
    if (what && i < 24) { if (i == parts_) part_[parts_].what = what, part_[parts_++].seconds = 0; part_[i].seconds += t - lap_at; }
    if (what && card_peak() > high_) high_ = card_peak(), where_ = what;
    lap_at = t;
}
static void laps_show(void)
{
    for (int i = 0; i < parts_; i++) printf("%s%s %.1f", i ? ", " : "    seconds: ", part_[i].what, part_[i].seconds);
    if (parts_) printf("; at most %.2f GB of the card, for %s\n", high_, where_ ? where_ : "the start");
    parts_ = 0;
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
    int *teacher;                       /* the teacher's tokens: prompt with the text, some finished recitations, request, text */
    long n, *seen, k, answer;           /* the rows that the student sees too, and where among them the text begins */
    int group;                          /* for --method look */
    int asked;                          /* 0: it is taught; or it is only asked for at the end, in the setting asked_name[asked - 1] */
    long part, leader;                  /* leader indexes the sorted taught lines */
    int leads;
    long early;                         /* so many of the student's rows come before the request names the text ("named"); 0: the line does not say */
    const char *roles;                  /* history only, indexed by teacher row. early counts K rows */
    const char *key, *text, *name, *system, *hidden;
    long from;                          /* first token of the request proper */
} Item;
static char *group_name[64], *asked_name[64];
static int groups, settings_asked;
static int number_of(char **name, int *names, const char *s, const char *file)        /* the place of a name in a list; a new one goes to its end */
{
    int at = 0;
    while (at < *names && strcmp(name[at], s)) at++;
    if (at == 64) fail("%s: more than 64 groups", file);
    if (at == *names) name[(*names)++] = say("%s", s);
    return at;
}

typedef struct { long texts, *len; int **ids; } Tokens; /* ordinary text */

static long ids_of(const Tokenizer *t, const char *s, int **ids) { return tokenizer_ids(t, s, strlen(s), ids); }

static const char SYSTEM[] = "You are a helpful assistant.";
static char *ask(const Model *m, const char *request) { return say("%s%s%s", m->user, request, m->answer); }
static Item item_new(const Model *m, const Tokenizer *t, const char *key, const char *text, const char *hidden, const char *system, const char *name, long shown_times)
{
    int *part[4];
    if (hidden) shown_times = 0;
    char *request = ask(m, key), *shown = hidden ? say("\n\n%s", hidden) : say("\n\nText:\n%s", text), *head = say("%s%s", m->system, system ? system : SYSTEM);
    const long a = ids_of(t, head, &part[0]), s = ids_of(t, shown, &part[1]), q = ids_of(t, request, &part[2]), x = ids_of(t, text, &part[3]);
    Item i = {.n = a + s + (shown_times + 1) * (q + x) + 1, .k = a + q + x + 1, .answer = a + q};
    i.teacher = malloc(i.n * sizeof *i.teacher), i.seen = malloc(i.k * sizeof *i.seen);
    int *p = i.teacher;
    memcpy(p, part[0], a * sizeof *p), p += a;
    memcpy(p, part[1], s * sizeof *p), p += s;
    for (long r = 0; r <= shown_times; r++) memcpy(p, part[2], q * sizeof *p), p += q, memcpy(p, part[3], x * sizeof *p), p += x;
    *p = tokenizer_id(t, m->end);
    for (long r = 0; r < i.k; r++) i.seen[r] = r < a ? r : i.n - i.k + r;
    if (name) {                         /* the tokens that the request shares with its own beginning up to the name */
        const char *at = *name ? strstr(key, name) : NULL;
        if (!at || strstr(at + 1, name)) fail("the request \"%s\" must hold \"%s\" once, as the name of the text", key, name);
        char *front = say("%s%.*s", m->user, (int)(at - key), key);
        int *ids;
        const long f = ids_of(t, front, &ids);
        while (i.early < f && i.early < q && ids[i.early] == part[2][i.early]) i.early++;
        i.early += a, free(ids), free(front);
    }
    for (int r = 0; r < 4; r++) free(part[r]);
    free(request), free(shown), free(head);
    return i;
}
static Item history_item(const Model *m, const Json *ids, const Json *rows)
{
    if (!ids || ids->kind != '[' || !rows || !rows->text) fail("a conversation needs \"history\", a list of token numbers, and \"rows\", a letter for each%s", "");
    const char *p = rows->text;
    const size_t n = rows->bytes, a = strspn(p, "DKTM");
    if (!a || p[a-1] != 'T' || a == n || a + strspn(p+a, "A") != n)
        fail("\"rows\" has the letters D, K, T and at the end T and A%s", "");
    Item x = {.roles = p, .teacher = malloc(n * sizeof(int)), .seen = malloc(n * sizeof(long))};
    for (const Json *v = ids->first; v; v = v->next) {
        if ((size_t)x.n >= n || v->kind != '0' || !(v->number >= 0 && v->number < m->tokens)
            || v->number > INT32_MAX || v->number != floor(v->number)) fail("\"history\" has a number that is no token, or more numbers than \"rows\" has letters%s", "");
        if ((size_t)x.n == a) x.answer = x.k;
        if (p[x.n] != 'D') x.seen[x.k++] = x.n;
        x.early += p[x.n] == 'K';
        x.teacher[x.n++] = (int)v->number;
    }
    if ((size_t)x.n != n) fail("\"history\" and \"rows\" differ in length%s", "");
    return x;
}

static int protect_row(const Item *x, long r, long prefix)
{
    return x->roles ? x->roles[x->seen[r]] == 'K' : r < prefix;
}

static void targets(const Item *x, long i, States *y, const States *teacher, const States *early, long H)
{
    const long prefix = x->early && i < early->texts ? early->len[i] : 0;
    for (long r = 0, end; r < x->k; r = end) {
        const int keep = protect_row(x, r, prefix);
        const States *src = keep ? early : teacher;
        for (end = r+1; end < x->k && x->seen[end] == x->seen[end-1]+1 &&
             protect_row(x, end, prefix) == keep; end++) {}
        states_copy(y, y->start[i]+r, src, src->start[i]+(keep ? r : x->seen[r]), end-r, H);
    }
}

/* Both constructors end in one visible row followed by the contiguous answer,
 * including its end sign. Only the copy used for the loss ever changes. */
static void answer_rows(const Item *x, long taught, States *y, const States *teacher, long H, int restore)
{
    for (long i = 0; i < taught; i++) if (x[i].leader != i) {
        const long j = restore ? i : x[i].leader, n = x[i].k - x[i].answer + 1;
        states_copy(y, y->start[i] + x[i].answer - 1, teacher, teacher->start[j] + x[j].n - n, n, H);
    }
}

/* The texts of the lesson, first those that are taught, then those that are only asked for at the end. */
static Item *read_items(const Options *o, const Model *m, const Tokenizer *t, long *count, long *taught)
{
    char *file = file_read(o->texts, NULL), **key = NULL;
    if (!file) fail("cannot read %s", o->texts);
    Item *items = NULL;
    long n = 0;
    for (char *line = strtok(file, "\n"); line && (!o->most || n < o->most); line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *text = json_get(j, "text"), *k = json_get(j, "key");
        const Json *h = json_get(j, "history"), *rows = json_get(j, "rows");
        const Json *of = json_get(j, "group"), *hidden = json_get(j, "hidden"), *own = json_get(j, "system"), *asked = json_get(j, "asked"), *named = json_get(j, "named");
        char *name = "";
        if (asked && !asked->text) fail("%s: \"asked\" is the name of a setting", o->texts);
        if (h || rows) {
            if (o->companions || k || text || hidden || own || named) fail("%s: \"history\" and \"rows\" are the whole prompt, without other fields", o->texts);
        } else {
            if (!text || !text->text) fail("%s: a line without \"text\"", o->texts);
            if (asked && (!k || !k->text)) fail("%s: a line that is only asked for needs its request as \"key\"", o->texts);
            name = k ? k->text : request_for(text->text, key, n);
            if (!k && strstr(name, text->text)) printf("text %ld is so short that its request holds all of it: give it a \"key\"\n", n + 1);
        }
        key = realloc(key, (n + 1) * sizeof *key), items = realloc(items, (n + 1) * sizeof *items);
        const char *g = of && of->text ? of->text : "all";
        const int at = number_of(group_name, &groups, g, o->texts);
        key[n] = asked ? "" : name;             /* what is only asked for has no say in the names of the others */
        items[n] = h || rows ? history_item(m, h, rows) : item_new(m, t, name, text->text, hidden ? hidden->text : NULL, own ? own->text : NULL, named ? named->text : NULL, o->shown);
        items[n].asked = asked ? number_of(asked_name, &settings_asked, asked->text, o->texts) + 1 : 0, items[n++].group = at;
        if (o->one_teacher && !asked) {
            const Json *p = json_get(j, "part"), *l = json_get(j, "leads");
            if (!p || p->kind != '0' || p->number < 1 || p->number > INT32_MAX || p->number != floor(p->number))
                fail("%s: text %ld needs a positive integer part", o->texts, n);
            if (l && l->kind != 't' && l->kind != 'f') fail("%s: text %ld needs boolean leads", o->texts, n);
            items[n-1].part = (long)p->number;
            items[n-1].leads = l && l->kind == 't';
        }
        if (o->companions && !items[n - 1].asked) {
            Item *x = items + n - 1;
            const Json *q = json_get(j, "asks");
            const char *s = q ? q->text : NULL, *p = s && *s ? strstr(name, s) : NULL;
            if (!x->early || !p || strstr(p + 1, s) || p + strlen(s) > strstr(name, named->text))
                fail("--companions needs a unique asks before named in %s", name);
            x->key = name, x->text = text->text, x->name = named->text;
            x->system = own ? own->text : NULL, x->hidden = hidden ? hidden->text : NULL;
            char *front = say("%s%.*s", m->user, (int)(p - name), name);
            int *ids;
            const long f = ids_of(t, front, &ids);
            long a = 0, r = 0;
            while (a < x->answer && x->seen[a] == a) a++;
            while (r < f && a + r < x->answer && ids[r] == x->teacher[x->seen[a + r]]) r++;
            x->from = a + r, free(front), free(ids);
            if (x->from >= x->early) fail("no wording before the name in %s", name);
        }
    }
    free(key);
    Item *sorted = malloc((n + 1) * sizeof *sorted);
    *count = *taught = 0;
    for (int last = 0; last < 2; last++) for (long i = 0; i < n; i++) if (!items[i].asked == !last) sorted[(*count)++] = items[i], *taught += !last;
    free(items);
    if (!*taught) fail("%s: no texts", o->texts);
    if (o->one_teacher) for (long i = 0; i < *taught; i++) {
        Item *x = sorted + i;
        long j = -1;
        for (long k = 0; k < *taught; k++) if (sorted[k].leads && sorted[k].part == x->part) {
            if (j >= 0) fail("%s: two leaders for part %ld", o->texts, x->part);
            j = k;
        }
        if (j < 0) fail("%s: no taught leader for part %ld", o->texts, x->part);
        const Item *y = sorted + j;
        const long len = x->k - x->answer;
        if (len != y->k - y->answer ||
            memcmp(x->teacher + x->n - len, y->teacher + y->n - len, len * sizeof(int)))
            fail("%s: part %ld, taught lines %ld and %ld differ in answer tokens or end sign",
                 o->texts, x->part, i + 1, j + 1);
        x->leader = j;
    }
    return sorted;
}

/* Let the other teachers read this very request, including the greeting and all earlier
 * turns. Only the name, the passage and its demonstrations change. A prefix of the
 * last request ending at student row end-1 ends at teacher row skip+end-1. */
typedef struct { int *ids; long skip, end, at; uint64_t lot; } Mate;
static int closest(const void *p, const void *q)
{
    const Mate *a = p, *b = q;
    if (a->end != b->end) return a->end > b->end ? -1 : 1;
    return (a->lot > b->lot) - (a->lot < b->lot);
}
static Mate *companions(const Options *o, const Model *m, const Tokenizer *t, Item *x, long taught, long *teachers)
{
    const long J = o->companions;
    long n = 0, *which = malloc(taught * sizeof *which);
    if (!which) fail("no room for passages");
    for (long i = 0; i < taught; i++) {                 /* eight settings are still one passage */
        long j = 0;
        while (j < n && strcmp(x[i].text, x[which[j]].text)) j++;
        if (j == n) which[n++] = i;
        else if (strcmp(x[i].name, x[which[j]].name)) fail("two names for the same passage: %s", x[i].name);
    }
    if (J >= n) fail("--companions %ld needs more than %ld distinct taught passages", J, J);
    if ((size_t)taught > SIZE_MAX / sizeof(Mate) / J) fail("too many companions");
    Mate *all = calloc((size_t)taught * J, sizeof *all), *pool = malloc(n * sizeof *pool);
    if (!all || !pool) fail("no room for companions");
    seed_dice(o->seed);                                /* each training still starts with its own seed */
    for (long i = 0; i < taught; i++) {
        const Item *a = x + i;
        const char *at = strstr(a->key, a->name);
        long used = 0;
        for (long j = 0; j < n; j++) {
            const Item *b = x + which[j];
            if (!strcmp(a->text, b->text)) continue;
            char *key = say("%.*s%s%s", (int)(at - a->key), a->key, b->name, at + strlen(a->name));
            Item c = item_new(m, t, key, b->text, b->hidden, a->system, NULL, o->shown);
            long r = 0;
            while (r < a->answer && r < c.answer && a->teacher[a->seen[r]] == c.teacher[c.seen[r]]) r++;
            if (r == a->answer || r == c.answer) fail("indistinguishable requests: %s and %s", a->name, b->name);
            if (r < a->from) fail("name changes the opening of %s", a->key);
            pool[used++] = (Mate){c.teacher, c.n - c.k, r, 0, throw_dice()};
            free(key), free(c.seen);
        }
        qsort(pool, used, sizeof *pool, closest);
        for (long j = J; j < used; j++) free(pool[j].ids);
        for (long j = 0; j < J; j++) {
            Mate *p = all + i * J + j;
            *p = pool[j];
            const long len = p->skip + p->end;
            long k = 0;                                 /* the plain setting often has the very teacher we need */
            while (k < taught && (x[k].n < len || memcmp(x[k].teacher, p->ids, len * sizeof(int)))) k++;
            p->at = k < taught ? k : (*teachers)++;
        }
    }
    free(which), free(pool);
    return all;
}
/* The references climb unmixed. Only their copies in the target are averaged.
 * Until now y holds the untouched prefix, including all rows still in doubt. */
static void share_rows(const Options *o, const Item *x, long taught, const Mate *all, const States *teacher, States *target, long H)
{
    finish();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < taught; i++) {
        const Mate *p = all + i * o->companions;
        long n = o->companions;
        for (long r = x[i].from; r < p->end; r++) {
            while (n > 1 && p[n - 1].end <= r) n--;
            float *y = target->h + (target->start[i] + r) * H;
            const float *self = teacher->h + (teacher->start[i] + x[i].seen[r]) * H;
            for (long v = 0; v < H; v++) {
                double sum = self[v];
                for (long k = 0; k < n; k++) sum += teacher->h[(teacher->start[p[k].at] + p[k].skip + r) * H + v];
                y[v] = o->beta * y[v] + (1 - o->beta) * sum / (n + 1);
            }
        }
    }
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
        char *text = model_chat(m, from);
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
            const Json *own = json_get(row, "system");
            char *r = ask(m, q->text), *all = say("%s%s%s%s%s", m->system, own ? own->text : SYSTEM, r, a->text, m->end);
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

/* ---------------------------------------------------------------- one block learns */
typedef struct { const States *x, *y; const float *w, *fit; const States *clean; float *anew; const float *size; const char *still; } Lesson;       /* clean: the teacher's states in the place of x, if the inputs lie between the two (--between). States that enter, states that shall leave, weights; and the weights for every fit, zero for text that is never learned from */
/* With --renew: `anew` has the weights that the words of the lesson count with now, `size` what makes an error relative to its target, and `still` marks the words that keep their weight. */
typedef struct { long groups, *first, *count; } Groups;                 /* similar requests that go together in a step */

/* what a weighted squared error z counts if it may count as a square up to `most` only, and by its root from there on; 0: always as a square */
static double counts(double z, double most) { return most > 0 && z > most ? 2 * sqrt(z * most) - most : z; }
/* What enters the block for text i. With --between it lies somewhere on the way from the teacher's states to those of a student. The shares are chosen without the dice, so that the order of the texts stays the same:
 * new ones in every step, for a whole text, for each word or for each number of a state. In a comparison (step -1) they are always the same. */
enum { PER_TEXT, PER_WORD, PER_NUMBER };
static inline uint32_t stir(uint32_t h, uint32_t k) { return h = (h ^ k * 3266489917u) * 668265263u, h ^ h >> 15; }
static const float *entering(const Options *o, const Lesson *l, int part, long i, long step, long H, float *room)
{
    const float *x = l->x->h + l->x->start[i] * H;
    if (!l->clean) return x;
    const float *pure = l->clean->h + l->x->start[i] * H;
    const uint32_t h = ((uint32_t)step * 2654435761u) ^ ((uint32_t)(i + 1000003 * part) * 2246822519u);
    const float whole = o->mix[(h >> 16) % o->mixes];
    if (o->per == PER_TEXT && (whole == 0 || whole == 1)) return whole ? x : pure;
#pragma omp parallel for schedule(static)
    for (long r = 0; r < l->x->len[i]; r++) {
        const uint32_t of_word = stir(h, r + 1);
        const float share = o->per == PER_TEXT ? whole : o->mix[(of_word >> 16) % o->mixes], *S = x + r * H, *T = pure + r * H;
        float *to = room + r * H;
        if (o->per == PER_NUMBER) for (long v = 0; v < H; v++) to[v] = T[v] + o->mix[(stir(of_word, v + 1) >> 16) % o->mixes] * (S[v] - T[v]);
        else for (long v = 0; v < H; v++) to[v] = T[v] + share * (S[v] - T[v]);
    }
    return room;
}
/* The loss over the whole lesson and a sample of the ordinary text, for a comparison before and after the training. */
static int is_unseen(const Options *o, long text) { return o->unseen && text % o->unseen == o->unseen - 1; }
static double loss_of(const Block *b, Tape *t, const Options *o, const Lesson *l, double part_of[7])     /* its parts: lesson, ordinary text, similar requests, unseen text; and how many words of the first three are off by more than their own size */
{
    enum { SAMPLE = 8192 };             /* so many tokens of the ordinary text */
    const long H = b->width;
    double all = 0;
    float *err = ram(t->rows), *room = l[0].clean ? ram(t->rows * H) : NULL;
    fast(o->exact == 2);
    for (int part = 0; part < 3; part++) {
        const States *x = l[part].x, *y = l[part].y;
        long *start = malloc((x->texts + 1) * sizeof *start), rows = 0;
        double sum = 0, other = 0, bounded = 0;
        long aside = 0, wild = 0;                       /* wild: words that are off by more than their own size */
        Batch n;
        for (long i = 0; i < x->texts && (!part || rows < SAMPLE || (part == 1 && o->unseen)); i += n.texts) {
            next_batch(b, t, x, i, start, &n);
            const long from = x->start[i];
            if (l[part].clean) for (long j = 0; j < n.texts; j++) move(t->x + start[j] * H, entering(o, &l[part], part, i + j, -1, H, room), x->len[i + j] * H), finish();
            else states_out(x, from, t->x, n.rows, H);
            forward(b, t, &n);
            states_out(y, from, t->x, n.rows, H);
            apart(t->sb, t->y, t->x, n.rows, H), move(err, t->sb, n.rows), finish();
            for (long j = 0; j < n.texts; j++) {
                const long len = x->len[i + j], aside_now = part == 1 && is_unseen(o, i + j);
                double one = 0;
                for (long r = start[j]; r < start[j] + len; r++) { const double z = (double)err[r] * l[part].w[from + r]; one += z, bounded += aside_now ? 0 : counts(z, o->judged), wild += z > 1; }
                if (aside_now) other += one, aside += len;
                else sum += one, rows += len;
            }
        }
        if (rows) all += (part ? o->weight : 1) * bounded / rows;
        if (part_of) { part_of[part] = rows ? sum / rows : 0, part_of[4 + part] = wild; if (part == 1) part_of[3] = aside ? other / aside : 0; }
        free(start);
    }
    fast(0), drop(err), drop(room);
    return all;
}
static long experts_of(const Block *b, int i) { return b->experts && i >= GATE ? b->experts : 1; }
static long ordinary_text(const Options *o, long texts)                 /* one of those that are learned from */
{
    if (!o->unseen) return below(texts);
    long i;
    do i = below(texts); while (is_unseen(o, i));
    return i;
}
/* What a lesson can go back to when its loss jumps: the adapters and Adam's averages some steps ago. Of matrices that learn themselves it holds the numbers alone, in 16-bit
 * floats, and Adam begins anew. */
typedef struct { float *all, scale[SEVEN]; long step; double lately; } Copy;
static size_t size_of_matrix(const Block *b, int i) { return b->m[i].mean ? (size_t)b->m[i].in * b->m[i].out : 0; }      /* 0 if it does not learn itself */
static size_t copy_size(const Block *b, int whole)
{
    size_t n = 0;
    for (int i = 0; i < SEVEN; i++) n += (size_of_matrix(b, i) + 1) / 2;
    return whole ? n : 3 * b->pars;
}
static void keep_copy(Copy *c, const Block *b, const Tape *t, int whole, long step, double lately)
{
    float *to = c->all;
    c->step = step, c->lately = lately;
    for (int i = 0; i < SEVEN; i++) {
        const size_t n = size_of_matrix(b, i);
        if (n && !step) c->scale[i] = fmaxf(largest(b->m[i].W, n) / 1000, 1e-30f);
        if (n) shorten(t->slope, b->m[i].W, c->scale[i], n), move(to, t->slope, (n + 1) / 2), to += (n + 1) / 2;
    }
    if (!whole) move(c->all, b->par, b->pars), move(c->all + b->pars, b->mean, b->pars), move(c->all + 2 * b->pars, b->square, b->pars);
}
static void go_back(const Copy *c, Block *b, const Tape *t, int whole)
{
    const float *from = c->all;
    for (int i = 0; i < SEVEN; i++) {
        const size_t n = size_of_matrix(b, i);
        if (n) move(t->slope, from, (n + 1) / 2), lengthen(b->m[i].W, t->slope, c->scale[i], n), zero(b->m[i].mean, n), zero(b->m[i].square, n), from += (n + 1) / 2;
        if (n && b->m[i].S) brief(b->m[i].S, b->m[i].W, n);
    }
    if (!whole) move(b->par, c->all, b->pars), move(b->mean, c->all + b->pars, b->pars), move(b->square, c->all + 2 * b->pars, b->pars);
}
/* The block at work in the model file. Matrices that learn themselves do so where they lie, and their old numbers come from there again when they are needed. */
static struct { const Model *m, *begin; long L; float *buffer; double strength; FILE *file; size_t bytes; } origin;     /* begin: with --begin the earlier student, in blocks where whole matrices learn; file: the same if it is a rounded model, with so many bytes for a block */
static void begin_again(Block *b)                       /* the block becomes that of the rounded model that --begin names */
{
    if (fseeko(origin.file, (off_t)origin.L * origin.bytes, SEEK_SET)) fail("--begin: cannot find block %ld", origin.L + 1);
    block_unpack(b, origin.file);
}
/* Gives 0 if the loss ran away; the adapters are of no use then.
 * A step goes by the book, that is by block.c, or it is the quick one of quick.c. That one takes states from where they are if this is the card, and what
 * has to be known about them is calculated beforehand if there is room for it. */
/* What a lesson does to the weights, written down about forty times on its way (epochs.tsv): how far each matrix is from where it was, and how far it has gone since the last time */
enum { NOTES = 80 };
typedef struct { long step; double loss, size[SEVEN], moved[SEVEN]; } Note;     /* squares of |change of W| */
static struct { Note note[NOTES]; double whole[SEVEN]; long count; float *last, *room; } diary;
/* The product of the entries of this block's change of matrix i with those of other adapters', summed up: tr((A' A0)(B B0')'), so the change itself is never written out */
static double in_common(const Block *b, int i, const float *other)
{
    const Matrix *m = &b->m[i];
    const long r = rank_of(b, i), E = experts_of(b, i);
    double sum = 0;
    for (long e = 0; e < E; e++) {
        const float *A = m->A + e * m->in * r, *B = m->B + e * r * m->out;
        gemm(1, 0, r, r, m->in, 1, A, r, other + (A - b->par), r, 0, diary.room, r);
        gemm(0, 1, r, r, m->out, 1, B, m->out, other + (B - b->par), m->out, 0, diary.room + r * r, r);
        sum += inner(diary.room, diary.room + r * r, r * r);
    }
    return sum * b->scale * b->scale;
}
static void write_down(const Block *b, const Tape *t, long step, double loss)
{
    if (diary.count == NOTES) return;
    Note *now = &diary.note[diary.count], *was = diary.count ? now - 1 : NULL;
    *now = (Note){.step = step, .loss = loss};
    for (int i = 0; i < SEVEN; i++) {
        if (size_of_matrix(b, i)) {                     /* it learns itself: how far is it from what it was? */
            matrix_read(b, origin.m, origin.L, i, 0, t->slope, origin.buffer), blend(t->slope, 1, b->m[i].W, -1, size_of_matrix(b, i));
            now->size[i] = inner(t->slope, t->slope, size_of_matrix(b, i)), now->moved[i] = NAN;
        }
        if (!b->m[i].A) continue;
        now->size[i] = in_common(b, i, b->par);
        now->moved[i] = was ? fmax(0, now->size[i] + was->size[i] - 2 * in_common(b, i, diary.last)) : now->size[i];
    }
    if (diary.last) move(diary.last, b->par, b->pars);
    diary.count++;
}
static void diary_open(const Block *b, int whole)
{
    diary.count = 0, diary.last = diary.room = NULL;
    if (!whole) diary.last = card(b->pars), diary.room = card(2 * (b->rank + b->extra) * (b->rank + b->extra) + 2 * b->rank_experts * b->rank_experts);
    for (int i = 0; i < SEVEN; i++) diary.whole[i] = b->m[i].W ? inner(b->m[i].W, b->m[i].W, (size_t)b->m[i].in * b->m[i].out * experts_of(b, i)) : 0;
}
static void diary_print(FILE *f, long block, double texts_per_step)
{
    double all = 0;
    for (int i = 0; i < SEVEN; i++) all += diary.whole[i];
    for (long k = 0; k < diary.count; k++) {
        const Note *n = &diary.note[k];
        double size = 0, moved = 0;
        for (int i = 0; i < SEVEN; i++) size += n->size[i], moved += n->moved[i];
        fprintf(f, "%ld\t%ld\t%.4g\t%.6g\t%.6g\t%.6g", block, n->step, n->step * texts_per_step, n->loss, sqrt(size / all), sqrt(moved / all));
        for (int i = 0; i < SEVEN; i++) fprintf(f, "\t%.6g", diary.whole[i] > 0 ? sqrt(n->size[i] / diary.whole[i]) : 0);
        fprintf(f, "\n");
    }
}
/* What the lesson did to the weights of a block on its way goes to epochs.tsv; `more`: behind the blocks that are there */
static void diary_keep(const Options *o, long block, double texts_per_step, int more)
{
    char *name = say("%s/epochs.tsv", o->out);
    FILE *f = fopen(name, more ? "a" : "w");
    if (f && !more) fprintf(f, "block\tstep\tepoch\tloss\tchange\tmoved\tQ\tK\tV\tO\tgate\tup\tdown\n");
    if (f) diary_print(f, block, texts_per_step), fclose(f);
    free(name);
}
/* The weights by surprise once more, in the middle of a lesson: what does each word lack now? Half of its weight comes from that, half stays as it was before the lesson, so that what was hard and is learned by now is not forgotten.
 * All weights together stay the same. Returns by how much the loss of the lesson is another one with them. */
static double focus_again(const Block *b, Tape *t, const Options *o, const Lesson *l)
{
    const States *x = l->x, *y = l->y;
    const double most = o->bound > 0 ? o->bound : 0, giant = most > 0 ? most : INFINITY;
    float *err = ram(x->rows);
    long *start = malloc((x->texts + 1) * sizeof *start), n = 0;
    double sum = 0, all = 0, was = 0, is = 0;
    Batch part;
    fast(o->exact == 2);
    for (long i = 0; i < x->texts; i += part.texts) {
        next_batch(b, t, x, i, start, &part);
        const long from = x->start[i];
        states_out(x, from, t->x, part.rows, b->width), forward(b, t, &part);
        states_out(y, from, t->x, part.rows, b->width), apart(t->sb, t->y, t->x, part.rows, b->width), move(err + from, t->sb, part.rows), finish();
    }
    for (long r = 0; r < x->rows; r++) was += counts((double)err[r] * l->anew[r], most), sum += l->still[r] ? 0 : fmin((double)err[r] * l->size[r], giant), n += !l->still[r];
    if (sum > 0 && isfinite(sum)) for (int put = 0; put < 2; put++) for (long r = 0; r < x->rows; r++) if (!l->still[r]) {
        const double much = pow(fmin(fmax(fmin((double)err[r] * l->size[r], giant) * n / sum, 0.05), 20), o->focus);
        if (put) l->anew[r] = 0.5 * (l->w[r] + l->size[r] * much * n / all); else all += much;
    }
    for (long r = 0; r < x->rows; r++) is += counts((double)err[r] * l->anew[r], most);
    drop(err), free(start), fast(o->exact != 1);
    return (is - was) / x->rows;
}
static int teach(Block *b, Tape *t, const Options *o, const Lesson *l, const Groups *g, double before)
{
    const long every = o->whole ? (o->steps + 9) / 10 : o->steps > 400 ? (o->steps + 39) / 40 : 10;
    double lately = 0, best = INFINITY, start_of_all = before, slower = 1, reach = sqrt(before);
    int suspect = 0;                    /* so many steps in a row looked as if the lesson ran away */
    long anew = 0;                      /* the step at which Adam began */
    const size_t copy = copy_size(b, o->whole);
    Copy safe[2] = {{0}};
    for (int i = 0; i < 2; i++) safe[i].all = copy * 8e-9 < card_free() - 1 ? card(copy) : ram(copy);
    keep_copy(&safe[0], b, t, o->whole, 0, before), keep_copy(&safe[1], b, t, o->whole, 0, before);
    Quick *q = t->learns ? NULL : quick_new(b, t, o->exact == 1 ? EXACT : o->exact ? BRIEF : TF32, o->step_rows, o->step_weights);
    float *known[3] = {NULL}, *fresh = q ? card(quick_known_size(q, o->step_rows)) : NULL, *goal = q ? card(o->step_rows * b->width) : t->target;
    const long widest = b->units > b->heads * b->d ? b->units : b->heads * b->d;
    const double spare = 0.5 + 8e-9 * t->rows * widest * (b->experts ? b->active : 1);           /* for arrays that come later: two of the widest */
    for (int part = 0; q && part < 3; part++) {
        const size_t n = l[part].clean ? 0 : quick_known_size(q, l[part].x->rows);
        if (!n || n * 4e-9 > card_free() - spare) continue;
        const States *x = l[part].x;
        known[part] = card(n);
        if (!x->half) quick_know(q, known[part], x->h, x->rows);
        for (long r = 0, k; x->half && r < x->rows; r += k) k = x->rows - r < t->rows ? x->rows - r : t->rows, states_out(x, r, t->x, k, b->width), quick_know(q, (float *)quick_known_of(q, known[part], r), t->x, k);
    }
    float *err = ram(t->rows), *mixed = l[0].clean ? ram(t->rows * b->width) : NULL;
    Polar *polar = NULL;
    int well = 1;
    const long H = b->width, N = l[0].x->texts, each = o->batch < N ? o->batch : N;
    long most = each + o->pieces, left = 0;
    for (long i = 0; i < g->groups; i++) if (each + o->pieces + g->count[i] > most) most = each + o->pieces + g->count[i];
    long *order = malloc(N * sizeof *order), *start = malloc(most * sizeof *start), *len = malloc(most * sizeof *len);
    float *c = malloc(t->rows * sizeof *c), *cap = o->bound > 0 ? malloc(t->rows * sizeof *cap) : NULL, *cap_there = cap && !q ? card(t->rows) : NULL;
    const float **from_ = malloc(3 * most * sizeof *from_), **to_ = from_ + most, **about = to_ + most;
    for (long i = 0; i < N; i++) order[i] = i;
    diary_open(b, o->whole);
    fast(o->exact != 1);
    const int had = b->m[Q].S != NULL, by_halves = t->halves;
    if (o->exact == 2 && !q && !o->whole) block_brief(b, t);
    if (l[0].anew) memcpy(l[0].anew, l[0].w, l[0].x->rows * sizeof(float));
    for (long s = 0, renewed = 0; s < o->steps; s++) {
        if (l[0].anew && renewed < o->renew && s >= (renewed + 1) * o->steps / (o->renew + 1)) {     /* not again after a step back */
            const double more = focus_again(b, t, o, l);
            lately += more, best = lately, safe[0].lately += more, safe[1].lately += more, renewed++;     /* the loss is counted in other weights from here on */
            printf("    step %4ld: words weighed again, the loss counts %+.5f\n", s, more), fflush(stdout);
        }
        Batch n = {0, 0, start, len};
        for (int part = 0; part < 3; part++) {
            if (!l[part].x->texts) continue;
            const long group = part == 2 ? below(g->groups) : 0, from = n.rows;
            const long count = part == 0 ? each : part == 1 ? o->pieces : g->count[group];
            for (long j = 0; j < count; j++) {
                long i;
                if (part == 0) {                        /* a new round starts with a step: no text is twice in one, for which there might be no room */
                    if (!j && left < each) for (left = N, i = N - 1; i > 0; i--) { const long k = below(i + 1), v = order[i]; order[i] = order[k], order[k] = v; }
                    i = order[--left];
                } else i = part == 1 ? ordinary_text(o, l[1].x->texts) : g->first[group] + j;
                const States *x = l[part].x, *y = l[part].y;
                const long k = x->len[i], at = x->start[i];
                const float *hx = x->half ? NULL : entering(o, &l[part], part, i, s, H, mixed + (mixed ? n.rows * H : 0)), *hy = y->h + at * H;
                if (x->half) states_out(x, at, t->x + n.rows * H, k, H), hx = t->x + n.rows * H;
                else if (!q || !is_card(x->h)) move(t->x + n.rows * H, hx, k * H), hx = t->x + n.rows * H;
                if (y->half || !q || !is_card(y->h)) states_out(y, at, goal + n.rows * H, k, H), hy = goal + n.rows * H;
                if (q && !known[part]) quick_know(q, (float *)quick_known_of(q, fresh, n.rows), hx, k);
                if (q) from_[n.texts] = hx, to_[n.texts] = hy, about[n.texts] = known[part] ? quick_known_of(q, known[part], at) : quick_known_of(q, fresh, n.rows);
                memcpy(c + n.rows, (part || !l[0].anew ? l[part].w : l[0].anew) + at, k * sizeof *c);
                start[n.texts] = n.rows, len[n.texts++] = k, n.rows += k;
            }
            const float share = (part ? o->weight : 1) / (n.rows - from);
            for (long r = from; r < n.rows; r++) { c[r] *= share; if (cap) cap[r] = share * o->bound; }
            for (long r = from, one; o->one_in > 1 && r < n.rows; r += o->one_in) {     /* one token of each few speaks for all of them */
                const long few = n.rows - r < o->one_in ? n.rows - r : o->one_in;
                one = below(few);
                for (long i = 0; i < few; i++) c[r + i] = i == one ? few * c[r + i] : 0;
            }
        }
        const int look = s % 10 == 9 || suspect;        /* at the loss now and then: is it still falling? */
        if (q) quick_step(q, &n, from_, to_, about, c, cap, look ? t->sb : NULL);
        else {
            move(t->c, c, n.rows);
            forward(b, t, &n);
            if (cap) apart(t->err, t->y, t->target, n.rows, H), move(cap_there, cap, n.rows), bound(t->c, t->err, cap_there, n.rows);
            miss(t->dy, t->err, t->y, t->target, t->c, n.rows, H);
        }
        if (look) {
            move(err, q ? t->sb : t->err, n.rows), finish();
            double loss = 0;
            for (long r = 0; r < n.rows; r++) loss += counts((double)err[r] * c[r], cap ? cap[r] : 0);
            const double smooth = s < 10 ? loss : 0.8 * lately + 0.2 * loss;
            /* It jumps, or it has been rising for a while? One step alone does not say so, for some passages and requests are harder than others: three in a row do,
             * or one that is far out. Then back to the last but one good state, and on with half the rate. */
            const int strange = s > 10 && slower > 0.01 && (!isfinite(loss) || loss > 2.5 * lately || (s > 50 && smooth > 2 * best && loss > 1.5 * best));
            suspect = strange ? suspect + 1 : 0;
            if (strange && (suspect == 3 || !isfinite(loss) || loss > 20 * lately)) {
                slower /= 2, go_back(&safe[0], b, t, o->whole), move(safe[1].all, safe[0].all, copy), safe[1].step = safe[0].step, safe[1].lately = safe[0].lately;
                if (q) quick_refresh(q);
                printf("    step %ld: the loss rose from %.4f to %.4f; back to step %ld with %g of the rate\n", s + 1, fmin(lately, best), loss, safe[0].step, slower), fflush(stdout);
                lately = best = safe[0].lately, s = safe[0].step - 1, suspect = 0, anew = o->whole ? safe[0].step : 0;
                while (diary.count && diary.note[diary.count - 1].step > safe[0].step) diary.count--;
                continue;
            }
            if (!strange) lately = smooth;
            if (!strange && lately < 1.2 * best) {      /* only while the loss falls or stays: the state that has it, before the next step */
                const Copy older = safe[0];
                best = fmin(best, lately), safe[0] = safe[1], safe[1] = older, keep_copy(&safe[1], b, t, o->whole, s, lately);
            }
            if (s < 10 && loss > start_of_all) start_of_all = loss;     /* the steps may weigh long and short texts differently from `before` */
            reach = sqrt(fmin(before, best));           /* it never grows, for a rising loss must not lengthen the steps */
            if (o->watch && (s + 1) % o->watch == 0) printf("    step %4ld: loss %.5f\n", s + 1, lately), fflush(stdout);
            if (!isfinite(loss) || (s > 100 && lately > 3 * start_of_all)) { well = 0; break; }
        }
        const double rise = s - anew < 30 ? (s - anew + 1) / 30.0 : 1, rate = slower * o->rate * rise * (1 - 0.95 * s / o->steps);
        if (o->polar) {
            if (!polar) polar = polar_new(b, t, &n, q ? from_ : NULL, c);
            if (q) quick_gradients(q); else backward(b, t, &n);
            fast(0), polar_step(polar, o->follow ? rate * reach : rate, o->decay), fast(o->exact != 1);
            if (q) quick_refresh(q);
        } else if (q) quick_adam(q, rate, s + 1);
        else {
            t->rate = rate, t->step = s - anew + 1;
            backward(b, t, &n);
            if (!o->whole) adam(b->par, b->mean, b->square, b->grad, b->pars, rate, s + 1);
        }
        if ((s + 1) % every == 0 || s + 1 == o->steps) fast(0), write_down(b, t, s + 1, lately), fast(o->exact != 1);
    }
    fast(0), drop(safe[0].all), drop(safe[1].all), polar_drop(polar), drop(diary.last), drop(diary.room);
    if (o->exact == 2 && !q && !o->whole && !had) block_full(b);
    t->halves = by_halves;
    if (q) drop(goal), drop(fresh), quick_drop(q);
    for (int part = 0; part < 3; part++) drop(known[part]);
    free(order), free(start), free(len), free(c), free(from_), free(cap), drop(cap_there), drop(err), drop(mixed);
    return well;
}

/* the options of one setting of --try, n letters from s on */
static Options with_setting(const Options *o, const char *s, long n)
{
    Options now = *o;
    char *end;
    const char *last = s + n;
    now.rate = strtod(s, &end);
    if (end == s) fail("--try: %.*s?", (int)n, s);
    for (s = end; s < last; s = end) {
        static const char *const word[] = {",decay", ",steps", ",bound"};
        int k = 0;
        if (last - s >= 6 && !strncmp(s, ",polar", 6)) { now.polar = 1, end = (char *)s + 6; continue; }
        if (last - s >= 7 && !strncmp(s, ",follow", 7)) { now.follow = 1, end = (char *)s + 7; continue; }
        while (k < 3 && strncmp(s, word[k], strlen(word[k]))) k++;
        if (k == 3) fail("--try: %.*s?", (int)(last - s), s);
        const double x = strtod(s + strlen(word[k]), &end);
        if (end == s + strlen(word[k])) fail("--try: %.*s needs a number", (int)(last - s), s);
        if (k == 2) now.bound = x;
        else k ? (now.steps = x) : (now.decay = x);
    }
    return now;
}
/* --ranks with a file: a line for every block, with the ranks of its seven matrices */
static struct { long blocks, (*rank)[SEVEN]; } shares;
static void shares_read(const Options *o, long blocks)
{
    FILE *f = fopen(o->ranks, "r");
    if (!f) return;                                     /* it is a list */
    shares.blocks = blocks, shares.rank = calloc(blocks, sizeof *shares.rank);
    long n = 0, r;
    while (n < blocks * SEVEN && fscanf(f, "%ld", &r) == 1) {
        if (r < 1 || r > o->rank) fail("--ranks %s: the number %ld is not between 1 and --rank", o->ranks, r);
        shares.rank[0][n++] = r;
    }
    if (n < blocks * SEVEN || fscanf(f, "%ld", &r) == 1) fail("--ranks %s needs seven numbers for each of the %ld blocks", o->ranks, blocks);
    fclose(f);
}
/* how many directions --ranks gives to a block, 0 if it does not say */
static long rank_here(const Options *o, long block)
{
    if (shares.rank) return 0;
    for (const char *s = o->ranks; s && *s; s += strcspn(s, ","), s += *s == ',') {
        long from, to, r;
        if (sscanf(s, "%ld-%ld:%ld", &from, &to, &r) != 3 || r < 1 || r > o->rank || from > to) fail("--ranks: %s? It is a list like 1-14:32,15-28:96, with no number above --rank", s);
        if (block >= from && block <= to) return r;
    }
    return 0;
}
/* does --dense name this block? */
static int is_dense(const Options *o, long block)
{
    if (!o->dense || !strcmp(o->dense, "all")) return o->dense != NULL;
    for (const char *s = o->dense; *s; s += strcspn(s, ","), s += *s == ',') {
        char *end;
        const long from = strtol(s, &end, 10), to = *end == '-' ? strtol(end + 1, &end, 10) : from;
        if (end == s || (*end && *end != ',') || from < 1 || to < from) fail("--dense: %s? It is \"all\" or a list of blocks like 4,7,9-12", s);
        if (block >= from && block <= to) return 1;
    }
    return 0;
}
/* One lesson for the matrices of a block themselves (--dense), INFINITY if the loss ran away. With `par` the change goes there as an adapter with the identity as one of its factors
 * (scale A B with A = 1 / scale is B, and the same with the two exchanged), and the matrices are again what they were. Without it they stay as the lesson has left them. */
static double whole_lesson(Block *b, Tape *t, const Options *o, const Lesson *l, const Groups *g, double before, float *par, double part_of[7])
{
    Block w = *b;
    float *p = par, *change = par ? card(block_buffer(b)) : NULL;
    if (o->from) move(b->par, o->from, b->pars), block_merge(b);
    if (origin.begin) block_recall(b, origin.m, origin.L, origin.begin, origin.strength, origin.buffer);
    if (origin.file) begin_again(b);
    for (int i = 0; i < SEVEN; i++) w.m[i].A = w.m[i].B = w.m[i].dA = w.m[i].dB = NULL;
    const size_t passes = t->weights;                   /* The long teacher prompts pass through the block in between; a step has shorter texts, and the matrices need the room */
    if (o->step_weights < passes) tape_attention(t, &w, o->step_weights);
    matrices_learn(&w, t, o->which, o->exact == 2);
    const int well = teach(&w, t, o, l, g, before);
    matrices_done(&w, t), finish();
    if (t->weights < passes) tape_attention(t, &w, passes);
    lap("training");
    const double after = well ? loss_of(&w, t, o, l, part_of) : INFINITY;
    for (int i = 0; par && i < SEVEN; i++) {
        const long r = rank_of(b, i), in = b->m[i].in, out = b->m[i].out;
        const int first = in <= out;
        float *D = origin.buffer;
        if (!(o->which >> i & 1)) continue;
        matrix_read(b, origin.m, origin.L, i, 0, change, D), blend(change, 1, b->m[i].W, -1, in * out), move(D, change, in * out), finish();
        for (long j = 0; j < in; j++) for (long c = 0; c < r; c++) *p++ = first ? (c == j) / b->scale : c < out ? D[c * in + j] : 0;
        for (long c = 0; c < r; c++) for (long j = 0; j < out; j++) *p++ = !first ? (c == j) / b->scale : c < in ? D[j * in + c] : 0;
    }
    if (par) block_read(b, origin.m, origin.L, origin.buffer), drop(change);
    lap("the loss");
    return isfinite(after) ? after : INFINITY;
}
/* One lesson of a block, with new adapters. They come to par; and what the loss is then, INFINITY if it ran away */
static double lesson_from_start(Block *b, Tape *t, const Options *o, const Lesson *l, const Groups *g, double before, float *par, unsigned which, long seed, double part_of[7])
{
    float *p = par;
    seed_dice(seed);
    if (o->whole) return whole_lesson(b, t, o, l, g, before, par, part_of);
    for (int i = 0; i < SEVEN; i++) {                   /* A starts at random, B at zero: at first the adapter does nothing */
        if (!(which >> i & 1)) continue;
        const long r = rank_of(b, i), whole = i == DOWN ? r - b->extra : r, E = experts_of(b, i);
        const long own = o->slims ? o->slims[i] : o->slim, taught = own && own < whole ? own : whole;     /* columns of A that start at zero, with rows of B that do, stay there: their gradients are zero */
        const double size = 1 / sqrt(3.0 * taught);
        for (long j = 0; j < b->m[i].in * E; j++) for (long c = 0; c < r; c++) *p++ = c < taught ? normal() * size : 0;
        for (long j = 0; j < b->m[i].out * r * E; j++) *p++ = 0;
    }
    if (o->from) memcpy(par, o->from, b->pars * sizeof *par);
    move(b->par, par, b->pars), zero(b->mean, b->pars), zero(b->square, b->pars);
    const int well = teach(b, t, o, l, g, before);
    move(par, b->par, b->pars), finish(), lap("training");
    const double after = well ? loss_of(b, t, o, l, part_of) : INFINITY;
    lap("the loss");
    return isfinite(after) ? after : INFINITY;
}

/* ---------------------------------------------------------------- and then the last matrix is fitted
 * What the trained block still lacks is a linear problem for the matrix that writes the MLP's output. Its ridge equation gives
 * a correction, and the best map of rank b->extra for it takes its place beside the trained adapter. */
static double finish_block(Block *b, Tape *t, const Options *o, const Lesson *l, float *used, float *gram, float *lack)
{
    const long H = b->width, M = b->units, R = b->extra, all = rank_of(b, DOWN);
    float *const use[4] = {NULL, NULL, NULL, used}, *const g[4] = {NULL, NULL, NULL, gram};
    float *d = ram(M), *copy = malloc((size_t)M * M * sizeof *copy), *inverse = card(M * CHOLESKY_BLOCK), *D = card(M * H), *S = card(H * H), *s = ram(H * H);
    double mean = 0, *wide = malloc(H * H * sizeof *wide), *V = malloc(H * R * sizeof *V);
    zero(used, M), zero(gram, M * M), zero(lack, M * H);
    for (int part = 0; part < 3; part++) {
        if (!l[part].x->texts) continue;
        float *share = malloc(l[part].x->rows * sizeof *share);
        for (long r = 0; r < l[part].x->rows; r++) share[r] = (part ? o->weight : 1) * l[part].fit[r] / l[part].x->rows;
        grams(b, t, l[part].x, l[part].y, share, use, g, lack), free(share);
    }
    move(d, used, M), move(copy, gram, M * M), move(D, lack, M * H), finish();
    for (long i = 0; i < M; i++) mean += d[i] / M;
    double ridge = o->ridge * mean;
    while (!cholesky(gram, inverse, NULL, M, ridge) && ridge < mean) ridge *= 5, move(gram, copy, M * M);
    cholesky_solve(gram, inverse, D, M, H);
    gemm(1, 0, H, H, M, 1, D, H, lack, H, 0, S, H);     /* D' (x'x + ridge) D */
    move(s, S, H * H), finish();
    for (long i = 0; i < H; i++) for (long j = 0; j < H; j++) wide[i * H + j] = (s[i * H + j] + s[j * H + i]) / 2;
    leading(wide, H, R, V);
    double whole = 0, held = 0;                         /* how much of the correction fits into this rank? */
    for (long i = 0; i < H; i++) whole += wide[i * H + i];
    float *v = ram(H * R), *Vc = card(H * R), *A = card(M * R), *a = ram(M * R), *par = ram(b->pars);
    for (long i = 0; i < H * R; i++) v[i] = V[i];
    move(Vc, v, H * R), gemm(0, 0, M, R, H, 1, D, H, Vc, R, 0, A, R), move(a, A, M * R), move(par, b->par, b->pars), finish();
    float *pa = par + (b->m[DOWN].A - b->par), *pb = par + (b->m[DOWN].B - b->par);
    for (long i = 0; i < M; i++) memcpy(pa + i * all + b->rank, a + i * R, R * sizeof *a);
    for (long n = 0; n < R; n++) for (long j = 0; j < H; j++) pb[(b->rank + n) * H + j] = v[j * R + n] / b->scale;
    for (long n = 0; n < R; n++) for (long i = 0; i < H; i++) { double x = 0; for (long j = 0; j < H; j++) x += wide[i * H + j] * V[j * R + n]; held += x * V[i * R + n]; }
    move(b->par, par, b->pars), finish();
    drop(d), free(copy), drop(inverse), drop(D), drop(S), drop(s), free(wide), free(V), drop(v), drop(Vc), drop(A), drop(a), drop(par);
    return whole > 0 ? held / whole : 1;
}

/* ---------------------------------------------------------------- or an equation is solved for it
 * One row per token: q is what enters the MLP's last matrix, c is what the block's
 * output still lacks, both divided by the size of the state that it shall become. */
static long rows_of(const Block *b, Tape *t, const Lesson *l, double share, float *q, float *c, long at)
{
    const long H = b->width, M = b->units;
    const States *s = l->x;
    float *root = ram(t->rows);
    long *start = malloc((s->texts + 1) * sizeof *start);
    Batch n;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(b, t, s, i, start, &n);
        const long from = s->start[i];
        states_out(s, from, t->x, n.rows, H);
        forward(b, t, &n);
        for (long r = 0; r < n.rows; r++) root[r] = sqrt(share * l->fit[from + r]);
        move(t->sb, root, n.rows);
        states_out(l->y, from, t->x, n.rows, H);
        weigh(t->m, t->m, NULL, t->sb, n.rows, M), weigh(t->y, t->x, t->y, t->sb, n.rows, H);
        move(q + (at + from) * M, t->m, n.rows * M), move(c + (at + from) * H, t->y, n.rows * H);
    }
    finish();
    drop(root), free(start);
    return at + s->rows;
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

/* With experts: one row per token again, but it consists of what enters the last matrices of the experts that it visits */
static long visits_of(const Block *b, Tape *t, const Lesson *l, double share, int on_card, int brief, Visits **v, long batches)
{
    const long H = b->width, U = b->units, k = b->active, E = b->experts;
    const States *s = l->x;
    float *root = ram(t->rows), *from = ram(t->rows * k), *part = ram(t->rows * k), *half = brief ? card(t->rows * (k * U > H ? k * U : H) / 2 + 1) : NULL;
    long *start = malloc((s->texts + 1) * sizeof *start);
    Batch n;
    for (long i = 0; i < s->texts; i += n.texts) {
        next_batch(b, t, s, i, start, &n);
        const long first = s->start[i], rows = n.rows, visits = rows * k;
        states_out(s, first, t->x, rows, H);
        forward(b, t, &n);
        for (long r = 0; r < rows; r++) root[r] = sqrt(share * l->fit[first + r]);
        move(from, t->from, visits), move(part, t->share, visits);
        for (long j = 0; j < visits; j++) part[j] *= root[(long)from[j]] * b->branch;
        *v = realloc(*v, (batches + 1) * sizeof **v);
        Visits *o = &(*v)[batches++];
        const size_t nq = visits * U, nc = rows * H;
        *o = (Visits){rows, malloc((E + 1) * sizeof(long)), card(visits), card(visits), (on_card ? card : ram)(brief ? nq / 2 + 1 : nq), (on_card ? card : ram)(brief ? nc / 2 + 1 : nc), 0, 0};
        memcpy(o->first, t->first, (E + 1) * sizeof(long));
        move(o->from, t->from, visits), move(o->where, t->where, visits);
        move(t->share, part, visits), weigh(t->m, t->m, NULL, t->share, visits, U);
        if (brief) {                                    /* 16-bit floats: three digits of each number, which is more than the fit needs */
            o->qs = fmaxf(largest(t->m, nq) / 1000, 1e-30f);
            shorten(half, t->m, o->qs, nq), move(o->q, half, (nq + 1) / 2);
        } else move(o->q, t->m, nq);
        move(t->sb, root, rows), states_out(l->y, first, t->x, rows, H), weigh(t->y, t->x, t->y, t->sb, rows, H);
        if (brief) {
            o->cs = fmaxf(largest(t->y, nc) / 1000, 1e-30f);
            shorten(half, t->y, o->cs, nc), move(o->c, half, (nc + 1) / 2);
        } else move(o->c, t->y, nc);
    }
    finish();
    drop(root), drop(from), drop(part), drop(half), free(start);
    return batches;
}
/* changes the experts' last matrices in place */
static int solve_experts(Block *b, Tape *t, const Options *o, const Lesson *l, double *rest)
{
    const long H = b->width, U = b->units, E = b->experts, all = l[0].x->rows + l[1].x->rows + l[2].x->rows;
    const int on_card = all * (b->active * U + H) * 4e-9 + (6.0 * U * H + U * U) * E * 4e-9 < 0.7 * card_free();
    const int brief = !on_card && (o->brief || (double)all * (b->active * U + H) * 4 > 0.3 * available_ram());
    Visits *v = NULL;
    long n = 0;
    for (int part = 0; part < 3; part++)
        if (l[part].x->texts) n = visits_of(b, t, &l[part], part ? o->weight * l[0].x->rows / l[part].x->rows : 1, on_card, brief, &v, n);
    float *D = card(E * U * H), *eye = card(U * U), *h = ram(U * U);
    const int steps = equation_experts(v, n, E, b->active, U, H, o->strength, o->refine, 0.01, D, rest);
    for (long i = 0; i < U * U; i++) h[i] = i % (U + 1) == 0;
    move(eye, h, U * U);
    for (long e = 0; e < E; e++) gemm(1, 0, H, U, U, 1, D + e * U * H, H, eye, U, 1, b->m[DOWN].W + e * U * H, U);
    finish();
    drop(D), drop(eye), drop(h);
    for (long i = 0; i < n; i++) free(v[i].first), drop(v[i].from), drop(v[i].where), drop(v[i].q), drop(v[i].c);
    free(v);
    return steps;
}

/* ---------------------------------------------------------------- which tokens come out */
static char *shown_token(const Tokenizer *t, int id)      /* fits into one field of a table */
{
    char *s = tokenizer_text(t, &id, 1), *out = calloc(3 * strlen(s) + 16, 1), *p = out;
    for (; *s; s++) p = *s == '\n' ? stpcpy(p, "\\n") : *s == '\t' ? stpcpy(p, "\\t") : (*p = *s, p + 1);
    if (p == out) sprintf(out, "<%d>", id);
    return out;
}
/* wrong: the number of wrong tokens of every text; where: the first few of them, as "place: wanted / said" */
/* room for the states of these texts, in the form that --states asks for */
static States waiting(const Options *o, long texts, const long *len, long width, int on_card) { return strcmp(o->states, "short") ? states_new(texts, len, width, on_card) : states_short(texts, len, width); }
typedef struct { long texts, exact, right, tokens, knew; } Count;
/* the first n texts of these */
static States first_of(const States *s, long n) { States f = *s; f.texts = n, f.rows = n < s->texts ? s->start[n] : s->rows; return f; }
static long judge(const Model *m, const Tokenizer *tok, const Item *item, const States *s, long *right, long *tokens, long *wrong, char **where)
{
    const long H = m->width;
    long R = 0, exact = 0;
    for (long i = 0; i < s->texts; i++) R += item[i].k - item[i].answer;
    float *h = card(R * H);
    int *said = malloc(R * sizeof *said);
    for (long i = 0, r = 0; i < s->texts; i++) {
        const long n = item[i].k - item[i].answer;      /* the state of the token before names the next one */
        states_out(s, s->start[i] + item[i].answer - 1, h + r * H, n, H), r += n;
    }
    read_out(m, &h, 1, R, NULL, &said, NULL, NULL);
    *right = 0, *tokens = R;
    for (long i = 0, r = 0; i < s->texts; i++) {
        const long n = item[i].k - item[i].answer;
        long good = 0;
        where[i] = say("");
        for (long j = 0, listed = 0; j < n; j++, r++) {
            const int want = item[i].teacher[item[i].n - n + j];
            good += said[r] == want;
            if (said[r] != want && listed++ < 4) where[i] = say("%s%s%ld: %s / %s", where[i], listed > 1 ? "; " : "", j + 1, shown_token(tok, want), shown_token(tok, said[r]));
        }
        *right += good, exact += good == n, wrong[i] = n - good;
    }
    drop(h), free(said);
    return exact;
}

/* ---------------------------------------------------------------- the adapters in the files of the PEFT library */
/* The weights are about to change, so their brief form is of no use any more: neither to the block nor to its copy without adapters. */
static void in_full(Block *b, Block *bare, Tape *t)
{
    block_full(b), t->halves = 0, t->brief_of = NULL;
    for (int i = 0; i < SEVEN; i++) bare->m[i].S = NULL;
}
/* How many of the R directions of an adapter are in use: the last ones that are zero in both factors never learned anything (--ranks). A is in x R, B is R x out. */
static long directions_used(const float *A, const float *B, long in, long out, long R)
{
    for (long c = R; c > 1; c--) {
        for (long k = 0; k < in; k++) if (A[k * R + c - 1] != 0) return c;
        for (long k = 0; k < out; k++) if (B[(c - 1) * out + k] != 0) return c;
    }
    return 1;
}
static void write_adapters(const Options *o, const Model *m, const Block *b, float **par)
{
    /* PEFT stores the transposed factors: lora_A is rank x in, lora_B is out x rank */
    size_t at = 0, room = 1 << 16, used;
    char *head = malloc(room), *list = say("");
    long (*own)[SEVEN] = o->ranks && !b->extra && !b->experts ? calloc(m->blocks, sizeof *own) : NULL;     /* with --ranks the file holds only the directions that were used */
    for (long L = 0; own && L < m->blocks; L++) {
        const float *p = par[L];
        for (int i = 0; p && i < SEVEN; i++)
            if (o->which >> i & 1) own[L][i] = directions_used(p, p + rank_of(b, i) * b->m[i].in, b->m[i].in, b->m[i].out, rank_of(b, i)), p += rank_of(b, i) * (b->m[i].in + b->m[i].out);
    }
    used = sprintf(head, "{\"__metadata__\":{\"format\":\"pt\"}");
    for (int pass = 0; pass < 2; pass++) {
        FILE *f = NULL;
        if (pass) {
            const uint64_t n = used + 1, full = (n + 7) / 8 * 8;
            char *path = say("%s/adapter_model.safetensors", o->out);
            if (!(f = fopen(path, "wb"))) fail("cannot write %s", path);
            fwrite(&full, 8, 1, f), fprintf(f, "%s}%*s", head, (int)(full - n), "");
        }
        for (long L = 0; L < m->blocks; L++) {
            const float *p = par[L];
            if (!p) continue;
            for (int i = 0; i < SEVEN; i++) {
                if (!(o->which >> i & 1)) continue;
                for (int side = 0; side < 2; side++)
                    for (long e = 0; e < experts_of(b, i); e++) {
                        const long R = rank_of(b, i), r = own ? own[L][i] : R, n = side ? b->m[i].out : b->m[i].in, count = r * n;
                        if (!pass) {
                            char name[256];
                            adapter_name(name, sizeof name, m, L, i, e, "AB"[side]);
                            if (room - used < 512) head = realloc(head, room *= 2);
                            used += sprintf(head + used, ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%ld,%ld],\"data_offsets\":[%zu,%zu]}", name, side ? n : r, side ? r : n, at, at + 4 * count);
                            at += 4 * count;
                        } else {
                            float *q = malloc(count * sizeof *q);
                            for (long a = 0; a < n; a++) for (long c = 0; c < r; c++) *(side ? q + a * r + c : q + c * n + a) = side ? p[c * n + a] : p[a * R + c];
                            fwrite(q, 4, count, f), free(q);
                        }
                        p += R * n;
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
               "  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"inference_mode\": true,\n  \"layers_to_transform\": [%s],\n", o->model, o->rank, (long)(b->scale * o->rank), list);
    if (b->extra) {
        const long r = rank_of(b, DOWN);
        fprintf(f, "  \"rank_pattern\": {\"down_proj\": %ld},\n  \"alpha_pattern\": {\"down_proj\": %ld},\n", r, (long)(b->scale * r));
    }
    if (b->experts) {
        const long r = o->rank_experts, a = b->scale * r;
        fprintf(f, "  \"rank_pattern\": {\"gate_proj\": %ld, \"up_proj\": %ld, \"down_proj\": %ld},\n  \"alpha_pattern\": {\"gate_proj\": %ld, \"up_proj\": %ld, \"down_proj\": %ld},\n", r, r, r, a, a, a);
    }
    for (int what = 0; own && what < 2; what++) {
        fprintf(f, "  \"%s\": {", what ? "alpha_pattern" : "rank_pattern");
        for (long L = 0, first = 1; L < m->blocks; L++)
            for (int i = 0; i < SEVEN; i++)
                if (own[L][i] && own[L][i] != o->rank) fprintf(f, "%s\"model.layers.%ld.%s\": %ld", first ? "" : ", ", L, PLACE[i], what ? (long)(b->scale * own[L][i]) : own[L][i]), first = 0;
        fprintf(f, "},\n");
    }
    free(own);
    fprintf(f, "  \"target_modules\": [");
    for (int i = 0, first = 1; i < SEVEN; i++) if (o->which >> i & 1) fprintf(f, "%s\"%s\"", first ? "" : ", ", strrchr(PLACE[i], '.') + 1), first = 0;
    fprintf(f, "]\n}\n");
    fclose(f);
    free(head), free(list);
}

/* ---------------------------------------------------------------- finished blocks, for a run that was stopped */
static char *block_file(const Options *o, long L) { return say("%s/block_%03ld.part", o->out, L + 1); }
static int block_load(const Options *o, long L, const char *settings, float *par, size_t n)
{
    size_t bytes;
    char *path = block_file(o, L), *s = file_read(path, &bytes);
    const size_t head = strlen(settings) + 1;
    int same = s && bytes == head + n * sizeof *par && !memcmp(s, settings, head);
    if (o->mixed && s && bytes == head + n * sizeof *par && !same) {    /* the products are the number behind the seed, one digit: may it differ? */
        char *a = strdup(settings);
        for (char d = '0'; d < '3' && !same; d++) a[o->way] = d, same = !memcmp(s, a, head);
        free(a);
    }
    if (same) memcpy(par, s + head, n * sizeof *par);
    free(s), free(path);
    return same;
}
/* With --dense all and --packed the rounded model itself holds what is done. A small file says how many of its blocks belong to this lesson. */
static long blocks_done(const Options *o, const char *settings)
{
    size_t bytes;
    char *path = say("%s/packed.part", o->out), *s = file_read(path, &bytes);
    char *mine = say("%s packed %s", settings, o->packed);
    const size_t head = strlen(mine) + 1;
    const long done = s && bytes > head && !memcmp(s, mine, head) && s[bytes - 1] == '\n' ? atol(s + head) : 0;
    if (s && !done) fail("%s says that a lesson with other settings was stopped here. With the same settings it goes on; if this file is removed, a new lesson begins and overwrites the packed model", path);
    free(s), free(path), free(mine);
    return done;
}
static void block_done(const Options *o, const char *settings, long done)
{
    char *path = say("%s/packed.part", o->out), *part = say("%s.new", path), *mine = say("%s packed %s", settings, o->packed);
    FILE *f = fopen(part, "wb");
    if (!f || fwrite(mine, strlen(mine) + 1, 1, f) != 1 || fprintf(f, "%ld\n", done) < 2 || fclose(f) || rename(part, path)) fail("cannot write %s", path);
    free(path), free(part), free(mine);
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
    Options o = {.steps = 1000, .batch = 16, .strength = 1e-5, .rate = 1e-3, .windows = 384, .pieces = PER_STEP, .weight = 1, .seed = 1, .rank_experts = 8, .rule = SCALES, .ridge = 0.01, .damp = 0.01, .refine = 300, .shown = 3, .which = 127, .states = "auto", .first = 1};
    o.beta = -1;
    if (n < 4 || a[1][0] == '-') fputs(USAGE, stderr), exit(2);
    o.model = a[1], o.texts = a[2], o.out = a[3];
    for (int i = 4; i < n; i++) {
        const char *s = a[i], *v = i + 1 < n ? a[i + 1] : NULL;
        if (!strcmp(s, "--ordinary")) { while (i + 1 < n && strncmp(a[i + 1], "--", 2) && o.files < 16) o.ordinary[o.files++] = a[++i]; continue; }
        if (!strcmp(s, "--exact")) { o.exact = 1; continue; }
        if (!strcmp(s, "--brief")) { o.exact = 2; continue; }
        if (!strcmp(s, "--by-the-book")) { o.book = 1; continue; }
        if (!strcmp(s, "--clock")) { clocked = 1; continue; }
        if (!strcmp(s, "--go-on")) { o.go_on = 1; continue; }
        if (!strcmp(s, "--one-teacher")) { o.one_teacher = 1; continue; }
        if (!strcmp(s, "--polar")) { o.polar = 1; continue; }
        if (!strcmp(s, "--follow")) { o.follow = 1; continue; }
        if (!strcmp(s, "--mixed")) { o.mixed = 1; continue; }
        if (!strcmp(s, "--module")) { o.module = 1; continue; }
        if (!strcmp(s, "--short-rows")) { o.brief = 1; continue; }
        if (!strcmp(s, "--plain")) { o.rule = PLAIN; continue; }
        i++;
        if (!strcmp(s, "--texts")) o.most = number(s, v);
        else if (!strcmp(s, "--steps")) o.steps = number(s, v);
        else if (!strcmp(s, "--batch")) o.batch = number(s, v);
        else if (!strcmp(s, "--one-in")) o.one_in = number(s, v);
        else if (!strcmp(s, "--bound")) o.bound = o.judged = number(s, v);
        else if (!strcmp(s, "--pieces")) o.pieces = number(s, v);
        else if (!strcmp(s, "--rank")) o.rank = number(s, v);
        else if (!strcmp(s, "--rank-experts")) o.rank_experts = number(s, v);
        else if (!strcmp(s, "--rate")) o.rate = number(s, v);
        else if (!strcmp(s, "--decay")) o.decay = number(s, v);
        else if (!strcmp(s, "--unseen")) o.unseen = number(s, v);
        else if (!strcmp(s, "--try")) o.tries = v;
        else if (!strcmp(s, "--ranks")) o.ranks = v;
        else if (!strcmp(s, "--dense")) o.dense = v;
        else if (!strcmp(s, "--strength")) o.strength = number(s, v);
        else if (!strcmp(s, "--refine")) o.refine = number(s, v);
        else if (!strcmp(s, "--shown")) o.shown = number(s, v);
        else if (!strcmp(s, "--companions") && v) {
            char *end;
            errno = 0, o.companions = strtol(v, &end, 10);
            if (errno || end == v || *end || o.companions < 0) fail("--companions needs a nonnegative integer");
        }
        else if (!strcmp(s, "--shared-with-untouched")) {
            o.beta = number(s, v);
            if (!(o.beta >= 0 && o.beta <= 1)) fail("%s needs a share in [0,1]", s);
        }
        else if (!strcmp(s, "--teacher-states") && v) o.teacher_states = v;
        else if (!strcmp(s, "--method") && v && (!strcmp(v, "train") || !strcmp(v, "equation") || !strcmp(v, "look") || !strcmp(v, "measure"))) o.equation = *v == 'e', o.look = *v == 'l', o.measure = *v == 'm';
        else if (!strcmp(s, "--bits")) o.bits = number(s, v);
        else if (!strcmp(s, "--rule") && v) {
            for (o.rule = 0; o.rule < 4 && strcmp(v, RULE[o.rule]);) o.rule++;
            if (o.rule == 4) fail("--rule can be plain, scales, feedback or refit");
        }
        else if (!strcmp(s, "--steps-below")) o.below = number(s, v);
        else if (!strcmp(s, "--finish")) o.extra = number(s, v);
        else if (!strcmp(s, "--ridge")) o.ridge = number(s, v);
        else if (!strcmp(s, "--damp")) o.damp = number(s, v);
        else if (!strcmp(s, "--packed") && v) o.packed = v;
        else if (!strcmp(s, "--tokens-to") && v) o.tokens = v;
        else if (!strcmp(s, "--keep") && v) o.keep = v;
        else if (!strcmp(s, "--weights") && v) o.weights = v;
        else if (!strcmp(s, "--again") && v && sscanf(v, "%ld-%ld", &o.again_first, &o.again_last) == 2) ;
        else if (!strcmp(s, "--watch")) o.watch = number(s, v);
        else if (!strcmp(s, "--memory") && v) {
            if (o.memories == 8) fail("--memory can be given up to eight times%s", "");
            o.recall[o.memories++] = v, o.memory = o.memories > 1 ? say("%s + %s", o.memory, v) : v;
        }
        else if (!strcmp(s, "--base") && v) o.base = v;
        else if (!strcmp(s, "--windows")) o.windows = number(s, v);
        else if (!strcmp(s, "--weight")) o.weight = number(s, v);
        else if (!strcmp(s, "--seed")) o.seed = number(s, v);
        else if (!strcmp(s, "--similar") && v) o.similar = v;
        else if (!strcmp(s, "--states") && v) o.states = v;
        else if (!strcmp(s, "--card")) card_limit(number(s, v));
        else if (!strcmp(s, "--tests") && v) o.tests = v;
        else if (!strcmp(s, "--tests-before") && v) o.known = v;
        else if (!strcmp(s, "--only") && v && !strcmp(v, "down")) o.which = 1u << DOWN;
        else if (!strcmp(s, "--only") && v && !strcmp(v, "mlp")) o.which = 1u << GATE | 1u << UP | 1u << DOWN;
        else if (!strcmp(s, "--only") && v && !strcmp(v, "attention")) o.which = 15;
        else if (!strcmp(s, "--renew")) { o.renew = number(s, v); if (o.renew < 0 || o.renew > 99) fail("--renew %s? It is a number from 0 to 99", v); }
        else if (!strcmp(s, "--focus")) { o.focus = number(s, v); if (!(o.focus >= 0 && o.focus <= 4)) fail("--focus %s? It is a power between 0 and 4", v); }
        else if (!strcmp(s, "--per") && v) { o.per = !strcmp(v, "word") ? PER_WORD : !strcmp(v, "number") ? PER_NUMBER : PER_TEXT; if (!o.per && strcmp(v, "text")) fail("--per text, word or number, not %s", v); }
        else if (!strcmp(s, "--between") && v) {
            const char *r = v;
            for (char *end; *(r += strspn(r, " ,")); r = end) {
                const float share = strtof(r, &end);
                if (end == r || !isfinite(share) || o.mixes == 8) fail("--between: %s? It is a list of up to eight shares like \"0 0.25 0.5 1\"", r);
                o.mix[o.mixes++] = share;
            }
            if (!o.mixes) fail("--between needs shares, for instance \"0 0.25 0.5 1\"%s", "");
        }
        else if (!strcmp(s, "--begin") && v) o.begin = v;
        else if (!strcmp(s, "--inputs") && v) o.teacher = strcmp(v, "own") != 0, o.path = o.teacher && strcmp(v, "teacher") ? v : NULL;
        else if (!strcmp(s, "--blocks") && v && sscanf(v, "%ld-%ld", &o.first, &o.last) == 2 && o.first >= 1) ;
        else fail("do not understand %s %s\n\n%s", s, v ? v : "", USAGE);
    }
    if (o.beta < 0) o.beta = 0.5;
    else if (!o.companions) fail("--shared-with-untouched needs --companions");
    if (o.companions && o.mixes && (o.equation || o.extra)) fail("--between needs training without --finish here");
    if (!o.rank) o.rank = o.equation ? 256 : 64;
    if (o.equation) o.which = 1u << DOWN;
    return o;
}

/* What an earlier run has learned becomes a part of the mark by which a lesson is known */
static uint64_t mark_of(uint64_t mark, const char *folder)
{
    char *name = say("%s/adapter_model.safetensors", folder);
    FILE *f = fopen(name, "rb");
    uint64_t word[4096] = {0};
    for (size_t n; f && (n = fread(word, 1, sizeof word, f)); ) for (size_t k = 0; k < (n + 7) / 8; k++) mark = (mark ^ word[k]) * 1099511628211u;
    if (f) fclose(f);
    free(name);
    return mark;
}

/* A rounded model has many GB: its size, and 32 KB at each of 256 places. */
static int same_file(const char *a, const char *b)
{
    struct stat x, y;
    return !stat(a, &x) && !stat(b, &y) && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}
static uint64_t mark_of_large(uint64_t mark, FILE *f)
{
    uint64_t word[4096];
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    mark = (mark ^ (uint64_t)size) * 1099511628211u;
    for (long i = 0; i < 256; i++) {
        fseek(f, size / 256 * i, SEEK_SET);
        const size_t n = fread(word, sizeof *word, 4096, f);
        for (size_t k = 0; k < n; k++) mark = (mark ^ word[k]) * 1099511628211u;
    }
    rewind(f);
    return mark;
}

int main(int argc, char **argv)
{
    Options o = options(argc, argv);
    if (!getenv("OMP_NUM_THREADS")) {                   /* one thread per core: the second one on a core does not help here */
        char *smt = file_read("/sys/devices/system/cpu/smt/active", NULL);
        omp_set_num_threads(omp_get_num_procs() / (smt && *smt == '1' ? 2 : 1));
    }
    const double began = now();
    const Model *m = model_open(o.model);
    const Tokenizer *tok = tokenizer_open(o.model);
    if (mkdir(o.out, 0777) && errno != EEXIST) fail("cannot make the folder %s", o.out);
    if (o.look || o.measure) o.first = m->blocks + 1, o.last = 0;       /* no block is taught */
    if (o.memory && !o.measure) fail("--memory needs --method measure");
    if (o.bits && (o.bits < 2 || o.bits > 8)) fail("--bits can be 2 to 8");
    if ((o.packed && o.bits != 4) || (o.below && !o.bits)) fail("--packed needs --bits 4, and --steps-below needs --bits");
    if (o.module && (!o.bits || o.measure || o.look)) fail("--module needs --bits and a method that teaches");
    if (o.ranks) shares_read(&o, m->blocks), rank_here(&o, 0);          /* does it make sense? */
    if (shares.rank && (o.extra || m->experts)) fail("--ranks with a file needs one MLP in each block, and no --finish%s", "");
    if (o.renew && !(o.focus > 0 && o.dense && !strcmp(o.dense, "all") && !o.mixes && !o.teacher && !o.equation)) fail("--renew works with --focus, --dense all and --inputs own%s", "");
    if (o.dense && (o.equation || o.polar || o.extra)) fail("--dense works with Adam's steps, without --finish%s", "");
    is_dense(&o, 0);
    if (!strcmp(o.states, "short") && (o.companions || o.mixes || o.teacher || o.path || o.look || o.teacher_states)) fail("--states short is for lessons on the student's own states, without --companions, --between, --method look and --teacher-states%s", "");
    if (o.unseen == 1) fail("--unseen 1 would leave no ordinary text to learn from");
    if (o.extra && (o.polar || (o.tries && strstr(o.tries, "polar")))) fail("--polar does not go together with --finish");
    if (o.below && (o.look || o.measure)) fail("nothing is repaired with --method look or measure");
    const int only_packed = o.packed && o.dense && !strcmp(o.dense, "all") && !o.module;       /* whole matrices learn, and what they have learned is in the rounded model only */
    if (o.begin && o.packed && same_file(o.begin, o.packed)) fail("--begin and --packed name the same file: %s", o.packed);      /* before it is opened for writing */
    FILE *packed = o.packed && !only_packed ? fopen(o.packed, "wb") : NULL;
    if (o.packed && !only_packed && !packed) fail("cannot write %s", o.packed);
    FILE *weights = o.weights ? fopen(o.weights, "rb") : NULL;
    if (o.weights && !weights) fail("cannot read %s", o.weights);
    if (o.weights && (!o.measure || o.memory || o.bits)) fail("--weights is for --method measure, without --memory and --bits: the file holds all that");
    FILE *base = o.base ? fopen(o.base, "rb") : NULL;
    if (o.base && !base) fail("cannot read %s", o.base);
    if (o.base && (o.bits || o.weights || o.dense || (o.equation && m->experts))) fail("--base is a rounded model already, and what is learned for it are adapters: without --bits, --weights and --dense%s", "");
    const long split = o.bits || o.measure ? 1 : o.first;       /* from this block on the student treats ordinary text differently */
    double scale[8];
    const Model *memory[8];
    long recalled[8] = {0};
    for (int k = 0; k < o.memories; k++) memory[k] = memory_open(o.recall[k], &scale[k]);
    double strength = 1;
    const Model *earlier = o.keep ? memory_open(o.keep, &strength) : NULL;
    double path_strength = 1;
    const int led = o.path != NULL;                     /* the inputs are the states of another student: of an earlier lesson, or of the model as it is */
    const Model *guide = led && strcmp(o.path, "untaught") ? memory_open(o.path, &path_strength) : NULL;
    if (led && o.bits) fail("--inputs %s works with weights in full only", o.path);
    for (long L = 0, has = 0; guide && L < m->blocks; L++) {
        has += memory_has(guide, m, L) > 0;
        if (L + 1 == m->blocks && has < L + 1) printf("note: the student in %s has changes in %ld of %ld blocks only\n", o.path, has, L + 1);
        if (L + 1 == m->blocks && !has) fail("%s holds no changes for this model", o.path);
    }
    if (o.go_on && (!guide || o.equation)) fail("--go-on needs --inputs FOLDER and training%s", "");
    if (o.begin && (o.teacher || o.look || o.measure || o.equation || m->experts || o.tries)) fail("--begin is for training on the student's own states (--inputs own) with one MLP in each block, without --try%s", "");
    double begin_strength = 1;
    struct stat its;
    FILE *begun_file = o.begin && !stat(o.begin, &its) && S_ISREG(its.st_mode) ? fopen(o.begin, "rb") : NULL;      /* a rounded model that --packed has written */
    if (begun_file && !(o.packed && o.bits == 4 && o.dense && !strcmp(o.dense, "all") && !o.module)) fail("--begin with a packed model needs --dense all, --bits 4 and --packed, for the next one%s", "");
    if (begun_file && (o.first > 1 || (o.last && o.last < m->blocks) || o.below)) fail("--begin with a packed model teaches all blocks: without --blocks and --steps-below%s", "");
    const Model *begin = o.begin && !begun_file ? memory_open(o.begin, &begin_strength) : NULL;
    if (o.mixes && o.teacher && !led) fail("--between needs the states of a student: --inputs own, FOLDER or untaught%s", "");
    const long H = m->width, last = o.last && o.last < m->blocks ? o.last : m->blocks;
    const int in_place = o.look || o.measure || (o.equation && m->experts) || only_packed;      /* the matrices themselves are changed, there are no adapters */
    if (o.dense && m->experts) fail("--dense needs one MLP in each block");
    if (only_packed && (o.keep || o.tries)) fail("--dense all writes only the rounded model with --packed; --keep and --try need adapters%s", "");
    if (o.module && o.dense) fail("--module keeps what is learned beside the rounded weights as adapters: without --dense%s", "");
    if (o.module && in_place) fail("--module cannot be used with the equation for experts, which changes the matrices themselves");
    if (o.keep && in_place) fail("--keep needs a method that makes adapters");
    if (m->experts && (o.polar || (o.tries && strstr(o.tries, "polar")))) fail("--polar needs one MLP in each block");
    if (o.extra && (in_place || o.equation || m->experts || !(o.which >> DOWN & 1))) fail("--finish needs training, one MLP in each block, and an adapter on its last matrix");
    const unsigned which = in_place ? 0 : o.which;

    /* ---- tokens */
    long N, taught, longest = WINDOW, text_tokens = 0;              /* N texts climb, the first `taught` of them are learned */
    Item *item = read_items(&o, m, tok, &N, &taught);
    const Tokens plain = o.weight > 0 ? read_ordinary(&o, m, tok) : (Tokens){0}, similar = o.weight > 0 ? read_similar(&o, m, tok) : (Tokens){0};
    if (o.measure && !o.memories && o.bits && o.rule == REFIT && !plain.texts && !similar.texts) fail("--rule refit fits the last matrix to what the block should do on ordinary text: --method measure needs some (--ordinary, --similar), or it would learn the lesson%s", "");
    if (o.tokens) {
        FILE *f = fopen(o.tokens, "w");
        if (!f) fail("cannot write %s", o.tokens);
        fprintf(f, "%ld %ld\n", N, plain.texts);
        for (long i = 0; i < N; i++) {
            fprintf(f, "%ld %ld %ld\n", item[i].n, item[i].k, item[i].answer);
            for (long r = 0; r < item[i].n; r++) fprintf(f, "%d%c", item[i].teacher[r], r + 1 < item[i].n ? ' ' : '\n');
            for (long r = 0; r < item[i].k; r++) fprintf(f, "%ld%c", item[i].seen[r], r + 1 < item[i].k ? ' ' : '\n');
        }
        for (long i = 0; i < plain.texts; i++) for (long r = 0; r < WINDOW; r++) fprintf(f, "%d%c", plain.ids[i][r], r + 1 < WINDOW ? ' ' : '\n');
        if (fclose(f)) fail("the disk is full");
        printf("%ld texts and %ld windows of ordinary text: %s\n", N, plain.texts, o.tokens);
        return 0;
    }
    long nt = N;
    Mate *mates = o.companions ? companions(&o, m, tok, item, taught, &nt) : NULL;
    const long pairs = taught * o.companions;
    long *tl = malloc(nt * sizeof *tl), *sl = malloc(N * sizeof *sl);
    long extra_rows = 0;
    for (long j = 0; j < pairs; j++) if (mates[j].at >= N) {
        const long len = mates[j].skip + mates[j].end;
        tl[mates[j].at] = len, extra_rows += len;
        if (len > longest) longest = len;
    }
    if (mates) printf("%ld extra teachers, %ld rows, %.3f GB of states\n", nt - N, extra_rows, 4e-9 * extra_rows * H);
    for (long i = 0; i < N; i++) {
        tl[i] = item[i].n, sl[i] = item[i].k, text_tokens += i < taught ? item[i].k - item[i].answer : 0;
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
    for (long k = 0; k < o.batch && k < taught; k++) {
        long high = 0;
        for (long i = 1; i < taught; i++) if (by[i] > by[high]) high = i;
        rows += by[high], squares += by[high] * by[high], by[high] = 0;
    }
    if (plain.texts) rows += o.pieces * WINDOW, squares += o.pieces * WINDOW * WINDOW;
    for (long k = 0; k < g.groups; k++) {
        long r = 0;
        size_t s = 0;
        for (long i = g.first[k]; i < g.first[k] + g.count[k]; i++) r += similar.len[i], s += similar.len[i] * similar.len[i];
        if (r > most) most = r;
        if (s > more) more = s;
    }
    rows += most, squares += more;
    o.step_rows = rows;
    const size_t step_squares = squares;
    enum { AT_ONCE = 4096 };            /* so many tokens should pass through a block together at least: fewer would not fill a card */
    if (rows < AT_ONCE) squares += (size_t)(AT_ONCE - rows) * WINDOW, rows = AT_ONCE;
    Tests *tests = tests_read(o.tests, m, tok);
    if (tests_longest(tests) > longest) longest = tests_longest(tests);
    if (rows < longest) rows = longest;
    if (squares < (size_t)longest * longest) squares = longest * longest;

    Block b = block_new(m);
    float *buffer = ram(block_buffer(&b));
    if (o.rank > H) fail("--rank can be %ld at most in this model", H);
    b.extra = o.extra;
    const long others = o.rank;                         /* with --dense the arrays have room for whole matrices, and the blocks that learn with adapters use this many directions */
    for (int i = 0; o.dense && i < SEVEN; i++) if (which >> i & 1) { const long least = b.m[i].in < b.m[i].out ? b.m[i].in : b.m[i].out; if (least > o.rank) o.rank = least; }
    adapters_new(&b, o.rank, o.rank_experts, o.equation ? 1 : 2, which);
    if (o.dense && !strcmp(o.dense, "all")) drop(b.grad), drop(b.mean), drop(b.square), b.grad = b.mean = b.square = NULL;    /* no adapter learns */
    size_t learning = b.pars;                           /* so many numbers learn in a block */
    if (shares.rank) {
        learning = 0;
        for (long L = 0; L < m->blocks; L++) for (int i = 0; i < SEVEN; i++) learning += which >> i & 1 ? shares.rank[L][i] * (b.m[i].in + b.m[i].out) : 0;
        learning /= m->blocks;                          /* on average */
    }
    for (int i = 0; only_packed && i < SEVEN; i++) learning += o.which >> i & 1 ? b.m[i].in * b.m[i].out : 0;
    for (int i = 0; begun_file && i < SEVEN; i++) origin.bytes += (size_t)b.m[i].in * b.m[i].out / 16 * 9;     /* 4 bits for each number and 16 for each group of 32 */
    if (begun_file && (size_t)its.st_size != origin.bytes * m->blocks) fail("%s is not a rounded model of this size: --begin takes what --packed has written", o.begin);
    o.step_weights = attention_room(b.heads, step_squares);
    Tape *t = tape_new(&b, rows, attention_room(b.heads, squares), longest, m->theta, !o.equation && (o.book || o.dense || !quick_can(&b, o.exact == 1 ? EXACT : o.exact ? BRIEF : TF32)));
    /* What is passed on to the next block and examined at the end must be the student that the adapters give in any program. With 16-bit products it was another one:
     * Granite recited 27 of 32 texts in its own lesson and 9 with the same adapters afterwards. So only a lesson that ends in rounded matrices, which are passed on in full, may use them there. */
    const int rough = o.exact == 2 && o.bits;
    climb_quickly(rough);

    /* ---- the first states: the vectors of the tokens */
    long all = 0;
    for (long i = 0; i < N; i++) all += (o.teacher_states ? 0 : tl[i]) + (o.bits && !o.module ? 4 : 3) * sl[i];
    for (long i = 0; i < plain.texts; i++) all += 2 * plain.len[i];
    for (long i = 0; i < similar.texts; i++) all += 2 * similar.len[i];
    for (long i = 0; i < N; i++) all += item[i].early;
    all += 2 * tests_rows(tests);
    const int on_card = !mates && !o.mixes && (!strcmp(o.states, "card") || (!strcmp(o.states, "auto") && all * H * 4e-9 < 0.4 * card_free()));
    States teacher = o.teacher_states ? states_file(nt, tl, H, o.teacher_states) : waiting(&o, nt, tl, H, on_card), student = waiting(&o, N, sl, H, on_card), target = waiting(&o, N, sl, H, on_card);
    States keep = waiting(&o, plain.texts, plain.len, H, on_card), kept = waiting(&o, plain.texts, plain.len, H, on_card);
    States near = waiting(&o, similar.texts, similar.len, H, on_card), neared = waiting(&o, similar.texts, similar.len, H, on_card);
    for (long i = 0; i < N; i++) embed(m, &teacher, i, item[i].teacher, NULL), embed(m, &student, i, item[i].teacher, item[i].seen);
    for (long j = 0; j < pairs; j++) if (mates[j].at >= N) embed(m, &teacher, mates[j].at, mates[j].ids, NULL);
    if (mates || o.teacher || o.mixes || o.look) states_copy(&target, 0, &student, 0, student.rows, H);
    for (long i = 0; i < plain.texts; i++) embed(m, &keep, i, plain.ids[i], NULL);
    for (long i = 0; i < similar.texts; i++) embed(m, &near, i, similar.ids[i], NULL);
    tests_start(tests, m, on_card), tests_keep(tests, m, o.base ? NULL : o.known, o.exact == 2);         /* that file is about the published model */
    States input = {0}, input_plain = {0}, input_near = {0}, untaught = waiting(&o, N, sl, H, on_card), trial = {0};     /* what the untouched block makes of the student's states */
    if (o.bits && !o.module) trial = waiting(&o, N, sl, H, on_card);
    float *used[4] = {card(H), card(m->heads * m->d), card(H), card(m->units)};
    Care care = {.used = {used[0], used[1], used[2], used[3]}, .ridge = o.ridge, .damp = o.damp};
    long *el = malloc(N * sizeof *el), early_rows = 0;
    int need_early = 0;
    for (long i = 0; i < N; i++) {
        need_early |= item[i].early > 0;
        el[i] = !item[i].early ? 1 : item[i].roles ? item[i].answer : item[i].early;
        if (i < taught) early_rows += item[i].early;
    }
    if (mates) for (long i = 0; i < taught; i++) el[i] = mates[i * o.companions].end;
    States early = waiting(&o, mates ? taught : need_early ? N : 0, el, H, on_card);
    for (long i = 0; i < early.texts; i++) embed(m, &early, i, item[i].teacher, item[i].seen);
    States pure = {0}, pure_plain = {0}, pure_near = {0};           /* with --between: the teacher's states in front of the block, where the inputs are those of an earlier student */
    if (o.mixes) pure = states_new(N, sl, H, on_card), pure_plain = states_new(plain.texts, plain.len, H, on_card), pure_near = states_new(similar.texts, similar.len, H, on_card);
    if (o.teacher) input = states_new(N, sl, H, on_card), input_plain = states_new(plain.texts, plain.len, H, on_card), input_near = states_new(similar.texts, similar.len, H, on_card);

    if (m->experts) printf("%ld experts per block, %ld for each token; adapters of rank %ld on every expert\n", m->experts, m->active, which >> GATE ? o.rank_experts : 0);
    const States pupil = first_of(&student, taught), goal = first_of(&target, taught);         /* what is learned from */
    char *mute = NULL;
    for (long i = 0; i < taught; i++) if (item[i].roles && strchr(item[i].roles, 'M')) {
        if (!mute) mute = calloc(goal.rows, 1);
        for (long r = 0; r < sl[i]; r++) mute[goal.start[i] + r] = item[i].roles[item[i].seen[r]] == 'M';
    }
    printf("%s on %s\n%ld texts of %ld tokens; ordinary text: %ld windows and %ld similar requests of %ld tokens; %ld blocks, %zu numbers to learn in each\n", m->folder, ops_name(), taught,
           text_tokens, plain.texts, similar.texts, near.rows, last - o.first + 1, learning);
    fflush(stdout);
    int *label = malloc((student.rows + 1) * sizeof *label);
    for (long i = 0; i < N; i++) for (long r = 0; r < sl[i]; r++) label[student.start[i] + r] = item[i].group;
    long *called = calloc(groups * m->experts + 1, sizeof *called), *members = calloc(groups, sizeof *members);
    double *fetched = calloc(groups, sizeof *fetched);
    for (long i = 0; i < taught; i++) members[item[i].group]++;

    uint64_t mark = 1469598103934665603u;               /* what must be the same for a stopped run to go on */
#define MARK(x) (mark = (mark ^ (uint64_t)(x)) * 1099511628211u)
    if (guide) MARK(path_strength * 1e6), mark = mark_of(mark, o.path);        /* another student in the same folder is another lesson */
    if (begin) MARK(begin_strength * 1e6), mark = mark_of(mark, o.begin);
    if (begun_file) mark = mark_of_large(mark, begun_file);
    if (earlier) MARK(strength * 1e6), mark = mark_of(mark, o.keep);
    if (base) mark = mark_of_large(mark, base);
    MARK(o.which), MARK(o.book);
    for (long L = 0; shares.rank && L < m->blocks; L++) for (int i = 0; i < SEVEN; i++) MARK(shares.rank[L][i]);
    if (taught < N) printf("%ld more texts are only asked for at the end, in %d settings\n", N - taught, settings_asked);
    for (long i = 0; i < taught; i++) { MARK(item[i].n), MARK(item[i].k), MARK(item[i].answer), MARK(item[i].early); for (long r = 0; r < item[i].n; r++) MARK(item[i].teacher[r]); }
    for (long i = 0; i < taught; i++) if (item[i].roles)
        for (long r = 0; r < item[i].n; r++) MARK(item[i].roles[r]);
    if (o.one_teacher) {
        MARK(o.one_teacher);
        for (long i = 0; i < taught; i++) MARK(item[i].part), MARK(item[i].leader);
    }
    if (mates) {
        for (long i = 0; i < taught; i++) MARK(item[i].from);
        for (long j = 0; j < pairs; j++) {
            const Mate *p = mates + j;
            MARK(p->end), MARK(p->skip);
            for (long k = 0; k < p->skip + p->end; k++) MARK(p->ids[k]);
            free(p->ids);
        }
    }
    for (long i = 0; i < plain.texts; i++) { MARK(plain.len[i]); for (long r = 0; r < plain.len[i]; r++) MARK(plain.ids[i][r]); }
    for (long i = 0; i < similar.texts; i++) { MARK(similar.len[i]); for (long r = 0; r < similar.len[i]; r++) MARK(similar.ids[i][r]); }
    char *settings = say("%s %d %ld %d %016llx %ld %ld %ld %ld %.9g %.9g %.9g %ld %ld %d %u %d %ld %d %s %ld-%ld %ld %.9g %.9g", m->folder, o.bits, o.below, o.rule | o.module << 2, (unsigned long long)mark, o.equation ? 0 : o.steps, o.batch, o.rank, o.rank_experts, o.rate, o.weight, o.strength, o.first, last,
                         o.teacher, which, o.equation, o.seed, o.exact, o.keep ? o.keep : "", o.again_first, o.again_last, o.extra, o.ridge, o.damp);
    if (o.one_in > 1) { char *more = say("%s one in %ld", settings, o.one_in); free(settings), settings = more; }
    if (o.bound) { char *more = say("%s bound %g", settings, o.bound); free(settings), settings = more; }
    if (o.base) { char *more = say("%s base %s", settings, o.base); free(settings), settings = more; }
    if (!strcmp(o.states, "short")) { char *more = say("%s short states", settings); free(settings), settings = more; }
    if (mates) { char *more = say("%s companions %ld beta %.17g", settings, o.companions, o.beta); free(settings), settings = more; }
    if (o.ranks) {
        double sum = 0;
        for (long k = 0; shares.rank && k < m->blocks * SEVEN; k++) sum += shares.rank[0][k] * (1 + 1e-3 * k);
        char *more = shares.rank ? say("%s ranks %s %.9g", settings, o.ranks, sum) : say("%s ranks %s", settings, o.ranks);
        free(settings), settings = more;
    }
    if (o.dense) { char *more = say("%s dense %s others %ld", settings, o.dense, others); free(settings), settings = more; }
    if (o.path) { char *more = say("%s path %s", settings, o.path); free(settings), settings = more; }
    for (int i = 0; i < o.mixes; i++) { char *more = say("%s mix %g", settings, o.mix[i]); free(settings), settings = more; }
    if (o.go_on) { char *more = say("%s going on", settings); free(settings), settings = more; }
    if (o.begin) { char *more = say("%s begin %s", settings, o.begin); free(settings), settings = more; }
    if (o.focus > 0) { char *more = say("%s focus %g by %s", settings, o.focus, o.teacher ? "the lesson's inputs" : "the path"); free(settings), settings = more; }
    if (o.renew) { char *more = say("%s renewed %ld", settings, o.renew); free(settings), settings = more; }
    if (o.mixes && o.per) { char *more = say("%s per %d", settings, o.per); free(settings), settings = more; }
    if (o.unseen) { char *more = say("%s unseen %ld", settings, o.unseen); free(settings), settings = more; }
    if (o.tries || o.polar) { char *more = say("%s polar %d follow %d decay %g try %s", settings, o.polar, o.follow, o.decay, o.tries ? o.tries : ""); free(settings), settings = more; }
    if (o.pieces != PER_STEP) { char *more = say("%s pieces %ld", settings, o.pieces); free(settings), settings = more; }
    {                                                   /* where the digit for the products stands in the settings */
        char *upto = say("%s %d %ld %d %016llx %ld %ld %ld %ld %.9g %.9g %.9g %ld %ld %d %u %d %ld ", m->folder, o.bits, o.below, o.rule | o.module << 2, (unsigned long long)mark, o.equation ? 0 : o.steps, o.batch, o.rank, o.rank_experts, o.rate, o.weight, o.strength, o.first, last,
                         o.teacher, which, o.equation, o.seed);
        o.way = strlen(upto), free(upto);
    }
    float **par = calloc(m->blocks, sizeof *par), *err = malloc((student.rows + keep.rows + near.rows + 1) * sizeof *err);
    double left = 0, moved = 0, unseen_moved = 0;
    FILE *seen = NULL;
    if (o.look) {
        char *name = say("%s/look.tsv", o.out);
        if (!(seen = fopen(name, "w"))) fail("cannot write %s", name);
        fprintf(seen, "block\tgroup\ttexts\tfetched%s\n", m->experts ? "\tvisits" : ""), free(name);
    }
    int written = 0, resumed = 0;                       /* epochs.tsv: has this run written to it, has an earlier one? */
    const double epoch = (double)(o.batch < taught ? o.batch : taught) / taught;        /* one step in epochs */
    long done = only_packed ? blocks_done(&o, settings) : 0;    /* so many blocks of the rounded model are from an earlier run of this lesson */
    if (only_packed && !(packed = fopen(o.packed, done ? "r+b" : "wb"))) fail(done ? "cannot go on with %s" : "cannot write %s", o.packed);
    char *path = say("%s/blocks.tsv", o.out);           /* for every block: what was missing in front of teaching, what is left, how large the change is */
    FILE *table = fopen(path, "w");
    if (!table) fail("cannot write %s", path);
    fprintf(table, "block\tmissing\tleft\tchange\tordinary_moved%s%s\n", o.teacher ? "\tlacks\talone" : "", m->experts ? "\tvisits_of_text\tvisits_of_ordinary_text" : "");
    free(path);
    long *visits[2] = {calloc(m->experts + 1, sizeof(long)), calloc(m->experts + 1, sizeof(long))};
    for (long L = 0; L < m->blocks; L++) {
        const double since = now();
        const int held = earlier && !(L + 1 >= o.again_first && L + 1 <= o.again_last);      /* as the earlier run left it: with its adapters, or untaught */
        const int repairs = !held && o.below && L + 1 < o.first, learns = held ? memory_has(earlier, m, L) > 0 : (L + 1 >= o.first && L < last) || repairs;
        const char *how = repairs ? " (repair)" : learns ? "" : " (not taught)";
        o.whole = is_dense(&o, L + 1), o.slim = o.whole ? 0 : rank_here(&o, L + 1), o.slims = o.whole || !shares.rank ? NULL : shares.rank[L];
        if (o.dense && !o.whole && !o.slim) o.slim = others;
        Options now_o = o;
        if (repairs) now_o.steps = o.below;
        lap(NULL), block_read(&b, m, L, buffer), origin.m = m, origin.L = L, origin.buffer = buffer;
        if (base) block_unpack(&b, base);               /* the rounded model is the model */
        block_soon(m, L + 1);
        int noted = 0;                                  /* are there notes of this block's lesson? */
        double weights_gb = 0;
        for (int i = 0; i < SEVEN; i++) weights_gb += 2e-9 * b.m[i].in * b.m[i].out * experts_of(&b, i);
        if (!o.book && weights_gb + 2 < card_free()) {                          /* the passes through the block with brief products, exact by halves unless they may be rough */
            if (rough && is_brief(b.m[Q].W, b.m[Q].in * b.m[Q].out)) block_brief(&b, t);
            else block_halves(&b, t);
        }
        lap("reading");
        Block bare = b;                                 /* the same block without its adapters */
        for (int i = 0; i < SEVEN; i++) bare.m[i].A = NULL;
        if (led && !L) move(input.h, student.h, student.rows * H), move(input_plain.h, keep.h, keep.rows * H), move(input_near.h, near.h, near.rows * H);
        if (learns && (o.mixes || (o.teacher && !led))) {
            const States *to[3] = {o.mixes ? &pure : &input, o.mixes ? &pure_plain : &input_plain, o.mixes ? &pure_near : &input_near};
            move(to[0]->h, target.h, target.rows * H);
            move(to[1]->h, keep.h, keep.rows * H), move(to[2]->h, near.h, near.rows * H);
        }
        if (L + 1 == split)                             /* up to here the student has treated ordinary text like the model itself */
            states_copy(&kept, 0, &keep, 0, keep.rows, H), states_copy(&neared, 0, &near, 0, near.rows, H), tests_part(tests, m);
        if (o.look) states_copy(&student, 0, &target, 0, target.rows, H);
        lap("copies"), climb(&bare, t, &teacher), climb(&bare, t, &near), lap("the teacher"), tests_climb(tests, &bare, t, 0), lap("tests");
        t->count = m->experts ? memset(visits[1], 0, m->experts * sizeof(long)) : NULL;
        climb(&bare, t, &keep), lap("ordinary text");
        t->count = NULL;
        if (early.texts) climb(&bare, t, &early);
        for (long i = 0; i < N; i++) targets(item+i, i, &target, &teacher, &early, H);
        if (mates) share_rows(&o, item, taught, mates, &teacher, &target, H);
        if (o.one_teacher && !o.look) answer_rows(item, taught, &target, &teacher, H, 0);
        double cut = 0, before = 0;
        if (o.module) in_full(&b, &bare, t), cut = block_round(&bare, o.bits, buffer, NULL, 0, DOWN, packed);       /* from here on the student has the rounded weights */
        char *aside_row = o.unseen ? calloc(keep.rows + 1, 1) : NULL;
        for (long i = 0; aside_row && i < keep.texts; i++) if (is_unseen(&o, i)) memset(aside_row + keep.start[i], 1, keep.len[i]);
        float *w = importance_of(t, &goal, H, mute), *wk = importance_of(t, &keep, H, aside_row), *wn = importance(t, &near, H), *wf = wk;
        if (mute) for (long r = 0; r < goal.rows; r++) if (mute[r]) w[r] = 0;
        if (aside_row) {                                /* text that is never learned from has no part in any fit */
            long held = 0;
            for (long r = 0; r < keep.rows; r++) held += aside_row[r];
            wf = malloc((keep.rows + 1) * sizeof *wf);
            for (long r = 0; r < keep.rows; r++) wf[r] = aside_row[r] ? 0 : wk[r] * keep.rows / (keep.rows - held);
        }
        double missing = 0, change = 0;
        states_copy(&untaught, 0, &student, 0, student.rows, H);
        if (seen && m->experts) t->count = memset(called, 0, groups * m->experts * sizeof *called), t->label = label;
        climb(&bare, t, &untaught);
        t->count = NULL, t->label = NULL;
        sizes(t, &untaught, &target, H, err);
        memset(fetched, 0, groups * sizeof *fetched);
        for (long i = 0; i < N; i++) {
            double of = 0;
            if (i >= taught) break;
            for (long r = 0; r < sl[i]; r++) of += err[student.start[i] + r] * w[student.start[i] + r] / sl[i];
            missing += of / taught, fetched[item[i].group] += of / members[item[i].group];
        }
        for (int k = 0; seen && k < groups; k++) {
            fprintf(seen, "%ld\t%s\t%ld\t%.6f", L + 1, group_name[k], members[k], fetched[k]);
            for (long e = 0; e < m->experts; e++) fprintf(seen, "%s%ld", e ? "," : "\t", called[k * m->experts + e]);
            fprintf(seen, "\n"), fflush(seen);
        }
        origin.file = begun_file && learns && !repairs ? begun_file : NULL;
        if (origin.file && o.focus > 0 && L >= done) {  /* hard is what the earlier student still lacks */
            in_full(&b, &bare, t), begin_again(&b), states_copy(&trial, 0, &student, 0, student.rows, H), climb(&bare, t, &trial), sizes(t, &trial, &target, H, err);
            block_read(&b, m, L, buffer);
        }
        float *wl = w;                                  /* the weights that the lesson learns with; w goes on measuring */
        double in_effect = 0;                           /* so many words of equal weight would be as uneven as these */
        if (o.focus > 0 && learns) {
            double sum = 0, all = 0, squares = 0;
            const double giant = o.bound > 0 ? o.bound : INFINITY;        /* As in the loss no word counts for more than its own size. Some layers of large models have a few states that are a hundred times too large at first; they would take all the weight. */
            long n = 0;
            if (o.teacher) {                            /* what it lacks on the states that it will learn on, the clean ones of a mixture */
                States probe = states_new(taught, sl, H, on_card);
                move(probe.h, o.mixes ? pure.h : input.h, probe.rows * H), climb(&bare, t, &probe), sizes(t, &probe, &goal, H, err);
                drop(probe.h), free(probe.start), free(probe.len);
            }
            wl = malloc((goal.rows + 1) * sizeof *wl), memcpy(wl, w, goal.rows * sizeof *wl);
            for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) {
                const long at = student.start[i] + r;
                if ((!mute || !mute[at]) && !protect_row(item+i, r, item[i].early)) sum += fmin(err[at] * w[at], giant), n++;
            }
            for (int put = 0; put < 2 && sum > 0; put++)        /* first their sum, then the weights themselves */
                for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) if (!protect_row(item+i, r, item[i].early)) {
                    const long at = student.start[i] + r;
                    if (mute && mute[at]) continue;
                    const double much = pow(fmin(fmax(fmin(err[at] * w[at], giant) * n / sum, 0.05), 20), o.focus);
                    if (put) wl[at] = w[at] * much * n / all; else all += much, squares += much * much;
                }
            in_effect = squares > 0 ? all * all / squares : 0;
        }
        float *anew = NULL;
        char *still = NULL;
        if (o.renew && learns) {
            anew = malloc((goal.rows + 1) * sizeof *anew), memcpy(anew, wl, goal.rows * sizeof *anew), still = calloc(goal.rows + 1, 1);
            for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) {
                const long at = student.start[i] + r;
                still[at] = (mute && mute[at]) || protect_row(item+i, r, item[i].early);
            }
        }
        float *begun = NULL;
        if (o.go_on && learns) o.from = begun = malloc(b.pars * sizeof *begun), block_factors(&b, m, L, guide, path_strength / b.scale, begun);
        origin.begin = begin && learns && !repairs && o.whole ? begin : NULL, origin.strength = begin_strength;
        if (begin && learns && !repairs && !o.whole) o.from = begun = malloc(b.pars * sizeof *begun), block_factors(&b, m, L, begin, begin_strength / b.scale, begun);
        lap("the untaught student");
        double lacks = NAN, alone = NAN;                /* with --inputs teacher: the block's error on the teacher's states, before and after it is taught */
        if (learns) {
            const States from_teacher = o.teacher ? first_of(&input, taught) : (States){0};
            const States pure_taught = o.mixes ? first_of(&pure, taught) : (States){0};
            const Lesson lesson[3] = {{o.teacher ? &from_teacher : &pupil, &goal, wl, wl, o.mixes ? &pure_taught : NULL, anew, w, still}, {o.teacher ? &input_plain : &kept, &keep, wk, wf, o.mixes ? &pure_plain : NULL, NULL, NULL, NULL}, {o.teacher ? &input_near : &neared, &near, wn, wn, o.mixes ? &pure_near : NULL, NULL, NULL, NULL}};
            double rest;
            if (!in_place) par[L] = malloc(b.pars * sizeof **par);
            if (L < done) how = ", from an earlier run", resumed = 1;
            else if (in_place && !o.whole) {
                in_full(&b, &bare, t);
                const int steps = solve_experts(&b, t, &o, lesson, &rest);
                how = say(", %d refinements to %.0e", steps, rest);
            } else if (!in_place && block_load(&o, L, settings, par[L], b.pars)) how = ", from an earlier run";
            else if (held) block_factors(&b, m, L, earlier, strength / b.scale, par[L]), how = ", kept";
            else if (o.equation) {
                const int steps = solve(&bare, t, &o, lesson, par[L], &rest);
                how = say(", %d refinements to %.0e", steps, rest);
            } else {
                double parts[7];
                if (o.whole) in_full(&b, &bare, t);     /* the brief form of the matrices is of no use while they learn, and the loss before and after needs the same products */
                if (origin.file) begin_again(&b);       /* the lesson has to do better than the earlier student, which every attempt starts from */
                const double before = loss_of(&bare, t, &o, lesson, o.teacher ? parts : NULL);
                if (o.teacher) lacks = alone = parts[0];
                double best = before, after = INFINITY;
                const char *r = o.tries;
                float *found = o.tries ? malloc(b.pars * sizeof *found) : NULL;
                lap("the loss");
                while (r && *(r += strspn(r, " "))) {   /* what do the settings of --try leave? */
                    const char *setting = r;
                    r += strcspn(r, " "), now_o = with_setting(&o, setting, r - setting);
                    const double since = now();
                    after = lesson_from_start(&b, t, &now_o, lesson, &g, before, par[L], which, o.seed * 1000003 + L, parts);
                    printf("    block %ld, setting %.*s: the loss goes from %.5f to %.5f, %.1f s; lesson %.5f, ordinary %.5f, unseen %.5f, similar %.5f; words off by more than their own size: %g, %g, %g\n", L + 1, (int)(r - setting), setting, before, after, now() - since, parts[0], parts[1], parts[3], parts[2], parts[4], parts[5], parts[6]), fflush(stdout);
                    if (after < best) best = after, memcpy(found, par[L], b.pars * sizeof *found), how = say(", %.*s", (int)(r - setting), setting);
                }
                if (o.tries && best < before) memcpy(par[L], found, b.pars * sizeof *found);
                else if (o.tries) memset(par[L], 0, b.pars * sizeof **par), how = ", NOT TAUGHT: no setting helped";
                free(found), now_o = o;
                if (repairs) now_o.steps = o.below;
                for (int attempt = 0; !o.tries; attempt++) {
                    if (attempt == 4) {
                        if (!in_place) memset(par[L], 0, b.pars * sizeof **par);
                        if (origin.file) begin_again(&b);
                        how = say("%s, NOT TAUGHT: the loss ran away four times%s", how, origin.file ? ", the block of --begin stays" : "");
                        break;
                    }
                    now_o.rate = o.rate * pow(0.3, attempt);
                    after = lesson_from_start(&b, t, &now_o, lesson, &g, before, par[L], which, o.seed * 1000003 + L + 7919 * attempt, parts);
                    if (attempt) how = say("%s, rate %g", repairs ? " (repair)" : "", now_o.rate);
                    if (after < before || (o.begin && !now_o.steps && isfinite(after))) break;      /* without steps the earlier student is only taken over, and the last fit is what comes */
                    if (in_place) block_read(&b, m, L, buffer);
                    printf("    block %ld: the loss went from %.4f to %.4f at the rate %g; once more with a third of it\n", L + 1, before, after, now_o.rate), fflush(stdout);
                }
                if (o.teacher && !strstr(how, "NOT TAUGHT")) alone = parts[0];
                if (o.extra && strstr(how, "NOT TAUGHT") == NULL) {
                    move(b.par, par[L], b.pars);
                    float *gram = card(b.units * b.units), *lack = card(b.units * H);
                    const double held = finish_block(&b, t, &o, lesson, used[3], gram, lack);
                    drop(gram), drop(lack);
                    move(par[L], b.par, b.pars), finish(), how = say("%s, fitted (%.0f%% of it in rank %ld)", how, 100 * held, o.extra);
                }
            }
            if (!in_place) move(b.par, par[L], b.pars);
            if (!in_place && strstr(how, "earlier")) resumed = 1;
            else {
                if (!in_place) block_save(&o, L, settings, par[L], b.pars);     /* before the rounding, which needs much room */
                noted = (!in_place || (o.whole && L >= done)) && !o.tries && !strstr(how, "NOT TAUGHT");
                if (noted && !only_packed) diary_keep(&o, L + 1, epoch, written || resumed), written = 1;
            }
        }
        if (led) {                                      /* the student whose states are the inputs goes on with its own change of this block, if it has one */
            float *its = malloc(b.pars * sizeof *its);
            guide ? block_factors(&b, m, L, guide, path_strength / b.scale, its) : (void)memset(its, 0, b.pars * sizeof *its), move(b.par, its, b.pars), climb(&b, t, &input), climb(&b, t, &input_plain), climb(&b, t, &input_near), finish();
            if (learns && !in_place) move(b.par, par[L], b.pars), finish();
            free(its);
        }
        const Block *now_it_is = learns ? &b : &bare;
        lap("the last matrix");
        if (o.memories || weights) in_full(&b, &bare, t);
        for (int k = 0; k < o.memories; k++) recalled[k] += block_recall(&bare, m, L, memory[k], scale[k], buffer);
        if (weights) block_unpack(&bare, weights);
        if (L < done) in_full(&b, &bare, t), block_unpack(&bare, packed), fseek(packed, 0, SEEK_CUR), now_it_is = &bare;     /* after it the file may be written to */
        else if (o.bits && !o.module) {
            states_copy(&trial, 0, &student, 0, student.rows, H);
            climb(now_it_is, t, &trial);                /* what the block would leave if it were not rounded */
            sizes(t, &trial, &target, H, err);
            for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) before += err[student.start[i] + r] * w[student.start[i] + r] / sl[i] / taught;
            float *share[3] = {malloc((pupil.rows + 1) * sizeof(float)), malloc((keep.rows + 1) * sizeof(float)), malloc((near.rows + 1) * sizeof(float))};
            for (long r = 0; r < pupil.rows; r++) share[0][r] = (anew ? anew : wl)[r] / pupil.rows;     /* the last fit goes by the weights that the lesson ended with */
            for (long r = 0; r < keep.rows; r++) share[1][r] = o.weight * wf[r] / keep.rows;
            for (long r = 0; r < near.rows; r++) share[2][r] = o.weight * wn[r] / near.rows;
            const States *way[3] = {&pupil, &kept, &neared}, *aim[3] = {&goal, &keep, &near};
            const int whole = o.rule >= FEEDBACK && !m->experts, from = o.measure && !o.memories && keep.rows + near.rows ? 1 : 0;      /* what is only measured is rounded without a look at the lesson */
            const long n[4] = {H, b.heads * b.d, H, b.units};
            for (int i = 0; i < 4; i++) {               /* The sums take more room than the block. They are on the card only as long as they are needed, first those for six matrices, then those for the last one. */
                zero(used[i], n[i]), care.factored[i] = 0;
                if (o.rule >= FEEDBACK && i < (whole ? 3 : 2)) care.gram[i] = card(n[i] * n[i]), zero(care.gram[i], n[i] * n[i]);        /* experts are rounded by the use of their columns */
            }
            float *const six[4] = {care.gram[0], care.gram[1], care.gram[2], NULL};
            for (int k = from; k < 3 && o.rule != PLAIN; k++) {
                if (!whole) uses(now_it_is, t, way[k], share[k], used);
                if (o.rule >= FEEDBACK) grams(now_it_is, t, way[k], NULL, share[k], whole ? used : NULL, six, NULL);
            }
            lap("sums for the rounding"), in_full(&b, &bare, t);
            if (learns && !in_place) block_merge(&b);
            cut = block_round(&bare, o.bits, buffer, o.rule == PLAIN ? NULL : &care, 0, whole ? UP : DOWN, packed), now_it_is = &bare;
            for (int i = 0; i < 3; i++) drop(care.gram[i]), care.gram[i] = NULL;
            lap("rounding");
            if (whole) {                                /* the last matrix sees what the six rounded ones make of the states */
                care.gram[3] = card(n[3] * n[3]), zero(care.gram[3], n[3] * n[3]);
                if (o.rule == REFIT) care.lack = card(n[3] * H), zero(care.lack, n[3] * H);
                float *const last_one[4] = {NULL, NULL, NULL, care.gram[3]};
                for (int k = from; k < 3; k++) grams(&bare, t, way[k], aim[k], share[k], used, last_one, care.lack);
                const size_t passes = t->weights;
                lap("sums for the last matrix"), tape_attention(t, &bare, 1), block_round(&bare, o.bits, buffer, &care, DOWN, DOWN, packed);   /* the largest arrays of all; nothing passes through the block meanwhile */
                tape_attention(t, &bare, passes);
                drop(care.gram[3]), drop(care.lack), care.gram[3] = care.lack = NULL, lap("rounding the last one");
            }
            for (int i = 0; i < 3; i++) free(share[i]);
            if (only_packed && (fflush(packed) || fsync(fileno(packed)))) fail("the disk is full");        /* this may take a while; the rest is one moment */
        }
        t->count = m->experts ? memset(visits[0], 0, m->experts * sizeof(long)) : NULL;
        climb(now_it_is, t, &student), lap("the student");
        t->count = NULL;
        sizes(t, &student, &untaught, H, err);
        for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) change += err[student.start[i] + r] * w[student.start[i] + r] / sl[i] / taught;
        tests_climb(tests, now_it_is, t, 1), lap("tests");
        if (L + 1 >= split) climb(now_it_is, t, &kept), climb(now_it_is, t, &neared), lap("ordinary text");
        in_full(&b, &bare, t);
        sizes(t, &student, &target, H, err);
        double unseen = 0;
        left = moved = 0;
        for (long i = 0; i < taught; i++) for (long r = 0; r < sl[i]; r++) left += err[student.start[i] + r] * w[student.start[i] + r] / sl[i] / taught;
        if (L + 1 >= split && keep.rows) sizes(t, &kept, &keep, H, err);
        long learned = 0, aside = 0, wild[2] = {0, 0};  /* rows of ordinary text that this block has learned from, and rows that it has not; wild: words off by more than their own size */
        double similar_moved = 0;
        for (long i = 0; L + 1 >= split && i < keep.texts; i++) {
            const int never = is_unseen(&o, i);
            for (long r = keep.start[i]; r < keep.start[i] + keep.len[i]; r++) { const float z = err[r] * wk[r]; wild[0] += z > 1, never ? (aside++, unseen += z) : (learned++, moved += z); }
        }
        if (learned) moved /= learned;
        if (aside) unseen /= aside;
        if (L + 1 >= split && near.rows) sizes(t, &neared, &near, H, err);
        for (long r = 0; L + 1 >= split && r < near.rows; r++) similar_moved += err[r] * wn[r] / near.rows, wild[1] += err[r] * wn[r] > 1;
        if (wf != wk) free(wf);
        free(anew), free(still);
        if (wl != w) free(wl);
        free(begun), o.from = NULL;
        free(w), free(wk), free(wn), free(aside_row);
        /* Restore before a clean input can be taken and before judge(). */
        if (o.one_teacher && (o.teacher || o.mixes || L + 1 == m->blocks))
            answer_rows(item, taught, &target, &teacher, H, 1);
        if (o.module) how = say("%s; rounding had cut %.2g of the weights", how, cut);
        else if (o.bits && L >= done) how = say("%s; %.5f before rounding, which cut %.2g of the weights", how, before, cut);
        if (near.rows) how = say("%s; similar requests moved %.5f", how, similar_moved);
        if (in_effect && !(begun_file && L < done)) how = say("%s; %.1f words in effect", how, in_effect);
        if (wild[0] + wild[1]) how = say("%s; off by more than their own size: %ld ordinary words, %ld in similar requests", how, wild[0], wild[1]);
        if (alone == alone) how = say("%s; on the %s %.5f of %.4f", how, o.mixes ? "mixed states" : led ? "earlier student's states" : "teacher's states", alone, lacks);
        if (only_packed && o.bits && L >= done && isfinite(left)) {      /* only now: a restart goes on behind this block */
            if (noted) diary_keep(&o, L + 1, epoch, written || resumed), written = 1;
            block_done(&o, settings, L + 1);
        }
        printf("block %2ld of %ld: error left %.5f of %.4f, ordinary text moved %.5f%s%s, %.1f s\n", L + 1, m->blocks, left, missing, moved, o.unseen ? say(" (unseen %.5f)", unseen) : "", how, now() - since), unseen_moved = unseen;
        fprintf(table, "%ld\t%.6f\t%.6f\t%.6f\t%.6f", L + 1, missing, left, change, moved);
        if (o.teacher) fprintf(table, "\t%.6f\t%.6f", lacks, alone);
        for (int v = 0; v < 2 && m->experts; v++) for (long e = 0; e < m->experts; e++) fprintf(table, "%s%ld", e ? "," : "\t", visits[v][e]);
        fprintf(table, "\n"), fflush(table);
        lap("copies"), laps_show(), fflush(stdout);
        if (!isfinite(left)) fail("the states are not finite: lower --rate");
    }

    free(mates);
    free(mute);
    fclose(table);
    if (seen) fclose(seen);
    if (packed && fclose(packed)) fail("the disk is full");
    if (weights && fgetc(weights) != EOF) fail("%s belongs to a larger model", o.weights);
    if (base && fgetc(base) != EOF) fail("%s belongs to a larger model", o.base);
    const double peak = card_peak();
    tape_drop(t);
    long right, tokens, told, said;
    long *wrong[2] = {malloc(N * sizeof(long)), malloc(N * sizeof(long))};
    char **where[2] = {malloc(N * sizeof(char *)), malloc(N * sizeof(char *))};
    judge(m, tok, item, &target, &told, &said, wrong[0], where[0]), judge(m, tok, item, &student, &right, &tokens, wrong[1], where[1]);
    Count count[65] = {{0}};                            /* first the lesson, then every setting in which texts are only asked for */
    for (long i = 0; i < N; i++) {
        Count *c = &count[item[i].asked];
        const long n = item[i].k - item[i].answer;
        c->texts++, c->tokens += n, c->right += n - wrong[1][i], c->exact += !wrong[1][i], c->knew += !wrong[0][i];
    }
    const long knew = count[0].knew, exact = count[0].exact;
    right = count[0].right, tokens = count[0].tokens;
    path = say("%s/texts.tsv", o.out);
    if (!(table = fopen(path, "w"))) fail("cannot write %s", path);
    fprintf(table, "text\tgroup\ttokens\tteacher_wrong\tstudent_wrong\tteacher: place: wanted / said\tstudent: place: wanted / said\n");
    for (long i = 0; i < N; i++) {
        fprintf(table, "%ld\t%s\t%ld\t%ld\t", i + 1, group_name[item[i].group], item[i].k - item[i].answer, wrong[0][i]);
        if (o.look) fprintf(table, "\t%s\t\n", where[0][i]);
        else fprintf(table, "%ld\t%s\t%s\n", wrong[1][i], where[0][i], where[1][i]);
    }
    fclose(table), free(path);
    if (!in_place) write_adapters(&o, m, &b, par);
    for (long L = 0; L < m->blocks; L++) { char *path = block_file(&o, L); if (par[L]) remove(path); free(path); }     /* they are in the adapter now */
    for (int k = 0; k < o.memories; k++) if (!recalled[k]) fail("nothing in %s fits this model", o.recall[k]);
    if (o.look) printf("only looked: the teacher recites %ld of %ld texts\n", knew, taught);
    else printf("the student recites %ld of %ld texts word for word (%.2f%% of the tokens); the teacher %ld\n", exact, taught, 100.0 * right / tokens, knew);
    char *asked = say("");
    for (int k = 1; k <= settings_asked && !o.look; k++) {
        const Count *c = &count[k];
        printf("    not taught, only asked: %s: %ld of %ld texts (%.2f%% of the tokens); the teacher %ld\n", asked_name[k - 1], c->exact, c->texts, 100.0 * c->right / c->tokens, c->knew);
        char *all = say("%s%s{\"setting\": \"%s\", \"texts\": %ld, \"exact\": %ld, \"tokens_right\": %.5f}", asked, k > 1 ? ", " : "", asked_name[k - 1], c->texts, c->exact, (double)c->right / c->tokens);
        free(asked), asked = all;
    }
    if (tests) printf(o.look ? "and it can guess, without any memory:\n" : "and besides, with the memory on:\n");
    char *damage = tests_report(tests, m);
    char *score = o.look ? say("\"exact\": null, \"tokens_right\": null") : say("\"exact\": %ld, \"tokens_right\": %.5f, \"asked\": [%s]", exact, (double)right / tokens, asked);      /* looking has no student */
    if (o.one_teacher) score = say("%s, \"one_teacher\": true", score);
    if (o.companions) score = say("%s, \"companions\": %ld, \"shared_with_untouched\": %.17g", score, o.companions, o.beta);
    char *result = say("{\"model\": \"%s\", \"program\": \"C\", \"method\": \"%s\", \"device\": \"%s\", \"texts\": %ld, \"tokens_text\": %ld, \"steps\": %ld, \"rank\": %ld, \"ranks\": \"%s\", \"dense\": \"%s\", \"rows_before_the_name\": %ld, \"focus\": %g, \"renew\": %ld, \"goes_on\": %d, \"begin\": \"%s\", \"finish\": %ld, \"batch\": %ld, \"rate\": %g, \"weight\": %g, \"windows\": %ld, "
                       "\"similar\": %ld, \"blocks\": [%ld, %ld], \"matrices\": %d, \"experts\": %ld, \"active\": %ld, \"rank_experts\": %ld, \"inputs\": \"%s\", \"seed\": %ld, \"products\": \"%s\", \"states\": \"%s\", \"bits\": %d, \"rule\": \"%s\", \"ridge\": %g, \"damp\": %g, \"module\": %d, \"steps_below\": %ld, \"memory\": \"%s\", \"base\": \"%s\", \"teacher_exact\": %ld, %s, \"left_last\": %.6f, "
                       "\"ordinary_moved\": %.6f, \"unseen\": %ld, \"unseen_moved\": %.6f, \"pieces\": %ld, \"polar\": %d, \"follow\": %d, \"decay\": %g, \"seconds\": %.0f, \"card_GB\": %.2f, \"card_GB_with_tests\": %.2f, \"tests\": %s}",
                       m->folder, o.look ? "look" : o.measure ? "measure" : o.equation ? "equation" : "training", ops_name(), taught, text_tokens, o.equation ? 0 : o.steps, others, o.ranks ? o.ranks : "", o.dense ? o.dense : "", early_rows, o.focus, o.renew, o.go_on, o.begin ? o.begin : "", o.extra, o.batch, o.rate, o.weight, plain.texts, similar.texts, o.first, last, __builtin_popcount(which), m->experts, m->active, m->experts ? o.rank_experts : 0, o.mixes ? o.path ? "between the teacher's and an earlier student's" : "between the teacher's and its own" : o.path ? "an earlier student's" : o.teacher ? "teacher" : "own", o.seed, o.exact == 1 ? "32 bits" : o.exact ? "bfloat16" : "TF32", strcmp(o.states, "short") ? "32 bits" : "16 bits", o.bits, o.bits ? RULE[o.rule] : "", o.ridge, o.damp, o.module, o.below, o.memory ? o.memory : o.weights ? o.weights : "", o.base ? o.base : "", knew,
                       score, left, moved, o.unseen, unseen_moved, o.pieces, o.polar, o.follow, o.decay, now() - began, peak, card_peak(), damage);
    path = say("%s/result.json", o.out);
    FILE *f = fopen(path, "w");
    if (f) fprintf(f, "%s\n", result), fclose(f);
    if (only_packed) { char *part = say("%s/packed.part", o.out); remove(part), free(part); }       /* not before the results are written: until then the same call takes the lesson up again */
    printf("%s %s\n%s\n", only_packed ? "whole matrices, only in the rounded model; the result is in" : in_place ? "only the result is in" : o.module || o.base ? "a module for the rounded weights:" : o.bits ? "adapters, before rounding:" : "adapters:", o.out, result);
    return 0;
}

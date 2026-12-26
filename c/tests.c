/* What a memory does to the rest of the model. See tests.h. */
#include "tests.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

typedef struct { int *ids; long n, from; int item, choice; } Text;      /* tokens from place `from` on are scored */
typedef struct { const char *kind; char sort; long target; } Item;     /* sort: 'a' answers, 'c' choices, 't' plain text */
struct Tests { Text *text; Item *item; long texts, items; States before, after; int apart; };

static void text_new(Tests *t, int *ids, long n, long from, long choice)
{
    if (from >= n) { free(ids); return; }
    t->text = realloc(t->text, (t->texts + 1) * sizeof *t->text);
    t->text[t->texts++] = (Text){ids, n, from, t->items - 1, choice};
}
static int *joined(const int *a, long na, const int *b, long nb)
{
    int *c = malloc((na + nb) * sizeof *c);
    memcpy(c, a, na * sizeof *c), memcpy(c + na, b, nb * sizeof *c);
    return c;
}
Tests *tests_read(const char *path, const Model *m, const Tokenizer *tok)
{
    if (!path) return NULL;
    char *file = file_read(path, NULL);
    if (!file) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    Tests *t = calloc(1, sizeof *t);
    for (char *line = strtok(file, "\n"); line; line = strtok(NULL, "\n")) {
        if (!strchr(line, '{')) continue;
        const Json *j = json_parse(line), *kind = json_get(j, "kind"), *q = json_get(j, "request"), *p = json_get(j, "prompt"), *s = json_get(j, "text"), *sys = json_get(j, "system");
        const Json *list = json_get(j, q ? "answers" : "choices"), *open = json_get(j, "beginnings");
        if (!kind || !(s || (q && (list || open)) || (p && list))) { fprintf(stderr, "%s: a line that is no test\n", path); exit(1); }
        t->item = realloc(t->item, (t->items + 1) * sizeof *t->item);
        t->item[t->items++] = (Item){kind->text, q ? 'a' : p ? 'c' : 't', json_number(j, "target", 0)};
        int *a, *b;
        if (s) {
            const long n = tokenizer_ids(tok, s->text, s->bytes, &a);
            text_new(t, a, n < 128 ? n : 128, 1, 0);
        } else if (q) {
            const char *system = sys ? sys->text : "You are a helpful assistant.";
            char *head = malloc(strlen(system) + 64), *tail = malloc(strlen(q->text) + 256);
            const long nh = tokenizer_ids(tok, head, sprintf(head, "%s%s", m->system, system), &a), nt = tokenizer_ids(tok, tail, sprintf(tail, "%s%s%s", m->user, q->text, m->answer), &b);
            int *ask = joined(a, nh, b, nt);
            const int end = tokenizer_id(tok, m->end);
            free(a), free(b), free(head), free(tail);
            long i = 0;
            for (int cut = 0; cut < 2; cut++)
                for (const Json *x = cut ? open ? open->first : NULL : list ? list->first : NULL; x; x = x->next, i++) {
                    long n = tokenizer_ids(tok, x->text, x->bytes, &a);
                    a = realloc(a, (n + 1) * sizeof *a);
                    if (cut) n--;                       /* the last token of a beginning may be a piece of a longer one */
                    else a[n++] = end;
                    if (n < 1) { fprintf(stderr, "%s: a beginning of an answer is too short\n", path); exit(1); }
                    text_new(t, joined(ask, nh + nt, a, n), nh + nt + n, nh + nt, i), free(a);
                }
            free(ask);
        } else {
            const long whole = tokenizer_ids(tok, p->text, p->bytes, &b);
            long i = 0;
            for (const Json *x = list->first; x; x = x->next, i++) {
                char *all = malloc(p->bytes + x->bytes + 1);
                memcpy(all, p->text, p->bytes), memcpy(all + p->bytes, x->text, x->bytes + 1);
                const long n = tokenizer_ids(tok, all, p->bytes + x->bytes, &a);
                long from = 0;                          /* the prompt's last token may have joined with the choice */
                while (from < whole && from < n && a[from] == b[from]) from++;
                if (from < 1 || from == n) { fprintf(stderr, "%s: a choice without a prompt or without a text\n", path); exit(1); }
                if (from < whole && getenv("TESTS_SHOW")) fprintf(stderr, "joined: item %ld, choice %ld\n", t->items, i);
                text_new(t, a, n, from, i), free(all);
            }
            free(b);
        }
    }
    return t;
}
long tests_longest(const Tests *t)
{
    long most = 0;
    for (long i = 0; t && i < t->texts; i++) if (t->text[i].n > most) most = t->text[i].n;
    return most;
}
long tests_rows(const Tests *t)
{
    long rows = 0;
    for (long i = 0; t && i < t->texts; i++) rows += t->text[i].n;
    return rows;
}
void tests_start(Tests *t, const Model *m, int on_card)
{
    if (!t) return;
    long *len = malloc(t->texts * sizeof *len);
    for (long i = 0; i < t->texts; i++) len[i] = t->text[i].n;
    t->before = states_new(t->texts, len, m->width, on_card), t->after = states_new(t->texts, len, m->width, on_card);
    for (long i = 0; i < t->texts; i++) embed(m, &t->before, i, t->text[i].ids, NULL);
    free(len);
}
void tests_part(Tests *t, const Model *m)
{
    if (t) move(t->after.h, t->before.h, t->before.rows * m->width), t->apart = 1;
}
void tests_climb(Tests *t, const Block *b, Tape *tape, int after)
{
    if (t && (t->apart || !after)) climb(b, tape, after ? &t->after : &t->before);
}

char *tests_report(Tests *t, const Model *m)
{
    if (!t) return strdup("null");
    const long H = m->width;
    long rows = 0, room = 65536;
    for (long i = 0; i < t->texts; i++) rows += t->text[i].n - t->text[i].from;
    float *h[2] = {card(rows * H), card(rows * H)}, *logp[2] = {malloc(rows * sizeof(float)), malloc(rows * sizeof(float))}, *kl = malloc(rows * sizeof *kl);
    int *next = malloc(rows * sizeof *next), *choice[2] = {malloc(rows * sizeof(int)), malloc(rows * sizeof(int))};
    if (!t->apart) move(t->after.h, t->before.h, t->before.rows * H);
    for (long i = 0, r = 0; i < t->texts; i++) {
        const Text *x = &t->text[i];
        const long n = x->n - x->from, at = t->before.start[i] + x->from - 1;
        move(h[0] + r * H, t->before.h + at * H, n * H), move(h[1] + r * H, t->after.h + at * H, n * H);
        for (long j = 0; j < n; j++) next[r + j] = x->ids[x->from + j];
        r += n;
    }
    read_out(m, h, 2, rows, next, choice, logp, kl);

    char *json = malloc(room), *p = json;
    p += sprintf(p, "{");
    double macro[2] = {0, 0};
    long tasks = 0, won = 0, lost = 0;                  /* choices that only the taught model gets right, or only the untouched one */
    for (long k = 0; k < t->items; k++) {               /* one line for every kind, in the order of the file */
        int seen = 0;
        for (long i = 0; i < k; i++) seen |= !strcmp(t->item[i].kind, t->item[k].kind);
        if (seen) continue;
        long all = 0, good[2] = {0, 0}, kept = 0, tokens = 0, same = 0, hit[2] = {0, 0}, gained = 0;
        double far = 0, loss[2] = {0, 0};
        for (long i = 0, r = 0; i < t->texts;) {        /* texts of one item stand together */
            const int item = t->text[i].item, mine = !strcmp(t->item[item].kind, t->item[k].kind);
            int says[2] = {0, 0}, best[2] = {-1, -1};
            double high[2] = {-INFINITY, -INFINITY};
            for (; i < t->texts && t->text[i].item == item; i++) {
                const long n = t->text[i].n - t->text[i].from;
                for (int v = 0; v < 2; v++) {
                    int whole = 1;
                    double sum = 0;
                    for (long j = r; j < r + n; j++) whole &= choice[v][j] == next[j], sum += logp[v][j];
                    says[v] |= whole;
                    if (sum / n > high[v]) high[v] = sum / n, best[v] = t->text[i].choice;
                    if (mine) loss[v] -= sum;
                    for (long j = r; mine && j < r + n; j++) hit[v] += choice[v][j] == next[j];
                }
                for (long j = r; mine && j < r + n; j++) same += choice[0][j] == choice[1][j], far += kl[j], tokens++;
                r += n;
            }
            if (!mine) continue;
            all++;
            for (int v = 0; v < 2; v++) good[v] += t->item[item].sort == 'c' ? best[v] == t->item[item].target : says[v];
            gained += t->item[item].sort == 'c' && best[1] == t->item[item].target && best[0] != best[1];
            kept += says[0] && says[1];
        }
        const char sort = t->item[k].sort, *name = t->item[k].kind;
        if (p != json + 1) p += sprintf(p, ", ");
        if (sort == 'a') {
            printf("  %-18s %ld of %ld answers known, %ld of them kept (%.0f%%)\n", name, good[0], all, kept, good[0] ? 100.0 * kept / good[0] : 0);
            p += sprintf(p, "\"%s\": {\"of\": %ld, \"known\": %ld, \"kept\": %ld}", name, all, good[0], kept);
        } else if (sort == 'c') {
            printf("  %-18s %.1f%% right, %.1f%% before (%ld gained, %ld lost)\n", name, 100.0 * good[1] / all, 100.0 * good[0] / all, gained, gained + good[0] - good[1]);
            p += sprintf(p, "\"%s\": {\"of\": %ld, \"before\": %ld, \"after\": %ld, \"gained\": %ld}", name, all, good[0], good[1], gained);
            won += gained, lost += gained + good[0] - good[1];
            macro[0] += 100.0 * good[0] / all, macro[1] += 100.0 * good[1] / all, tasks++;
        } else {
            printf("  %-18s %.1f%% of the next tokens are the same, divergence %.3f, guessed %.1f%% of the text, %.1f%% before, loss %.3f, %.3f before\n", name, 100.0 * same / tokens, far / tokens, 100.0 * hit[1] / tokens, 100.0 * hit[0] / tokens, loss[1] / tokens, loss[0] / tokens);
            p += sprintf(p, "\"%s\": {\"tokens\": %ld, \"same\": %.4f, \"kl\": %.4f, \"guessed_before\": %.4f, \"guessed\": %.4f, \"loss_before\": %.4f, \"loss\": %.4f}", name, tokens, (double)same / tokens, far / tokens, (double)hit[0] / tokens, (double)hit[1] / tokens, loss[0] / tokens, loss[1] / tokens);
        }
    }
    if (tasks) {
        printf("  %-18s %.1f, %.1f before (%ld gained, %ld lost)\n", "benchmark", macro[1] / tasks, macro[0] / tasks, won, lost);
        p += sprintf(p, ", \"benchmark\": {\"before\": %.2f, \"after\": %.2f}", macro[0] / tasks, macro[1] / tasks);
    }
    sprintf(p, "}");
    drop(h[0]), drop(h[1]);
    for (int v = 0; v < 2; v++) free(logp[v]), free(choice[v]);
    free(kl), free(next);
    return json;
}

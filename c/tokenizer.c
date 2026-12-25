/* The byte-level tokenizers of SmolLM2, Qwen3 and Granite, read from tokenizer.json.
 *
 * A text is cut in three steps. Special words such as <|im_end|> come out
 * first. The rest is cut into words, numbers, marks and blanks by the rules
 * that the file names (each family has its own regular expression, followed
 * here by hand). Then each piece starts as single bytes, and neighbours are
 * joined, the most frequent pair of the training text first. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "unicode.h"

typedef struct { const char *s; int n, id; } Word;
typedef struct { uint64_t pair; int rank, id; } Join;
struct Tokenizer {
    Word *word, *byid, *special;        /* word: a hash table of all pieces as plain bytes */
    Join *join;
    size_t words, joins;                /* sizes of the two tables, powers of two */
    int ids, specials, single[256];
    int qwen, digits;                   /* Qwen's rules or GPT-2's; every digit alone (SmolLM2) */
};

/* ---------------------------------------------------------------- tables */
static uint64_t mix(uint64_t x)
{
    x ^= x >> 31, x *= 0x9e3779b97f4a7c15u, x ^= x >> 29, x *= 0xbf58476d1ce4e5b9u;
    return x ^ x >> 32;
}
static uint64_t hash(const char *s, int n)
{
    uint64_t h = 1469598103934665603u;
    for (int i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211u;
    return mix(h);
}
static Word *place(const Tokenizer *t, const char *s, int n)
{
    size_t i = hash(s, n) & (t->words - 1);
    while (t->word[i].s && (t->word[i].n != n || memcmp(t->word[i].s, s, n))) i = (i + 1) & (t->words - 1);
    return &t->word[i];
}
static Join *slot(const Tokenizer *t, int a, int b)
{
    const uint64_t pair = (uint64_t)a << 32 | (uint32_t)b;
    size_t i = mix(pair) & (t->joins - 1);
    while (t->join[i].rank && t->join[i].pair != pair) i = (i + 1) & (t->joins - 1);
    return &t->join[i];
}
static unsigned point(const char *s, int *n)            /* one character of UTF-8 text and its length */
{
    const unsigned char *u = (const unsigned char *)s;
    if (u[0] < 0x80) return *n = 1, u[0];
    if (u[0] < 0xe0) return *n = 2, (u[0] & 31u) << 6 | (u[1] & 63u);
    if (u[0] < 0xf0) return *n = 3, (u[0] & 15u) << 12 | (u[1] & 63u) << 6 | (u[2] & 63u);
    return *n = 4, (u[0] & 7u) << 18 | (u[1] & 63u) << 12 | (u[2] & 63u) << 6 | (u[3] & 63u);
}
/* The file writes every byte as a visible character: printable ones as themselves, the others from U+0100 on. */
static int plain(char *s)
{
    static int byte[512], ready;
    if (!ready) {
        int next = 256;
        for (int b = 0; b < 256; b++) byte[(b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++] = b;
        ready = 1;
    }
    int out = 0;
    for (int i = 0, n; s[i]; i += n) {
        const unsigned c = point(s + i, &n);
        s[out++] = byte[c & 511];
    }
    return out;
}

Tokenizer *tokenizer_open(const char *folder)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/tokenizer.json", folder);
    const Json *file = json_file(path), *model = json_get(file, "model"), *vocab = json_get(model, "vocab");
    const Json *added = json_get(file, "added_tokens"), *cut = json_get(file, "pre_tokenizer"), *list = json_get(cut, "pretokenizers");
    if (!vocab || !cut) { fprintf(stderr, "no tokenizer that this program knows in %s\n", folder); exit(1); }
    Tokenizer *t = calloc(1, sizeof *t);
    const Json *kind = json_get(list ? list->first : cut, "type");
    t->qwen = kind && !strcmp(kind->text, "Split"), t->digits = kind && !strcmp(kind->text, "Digits");
    if (!t->qwen && !t->digits && (!kind || strcmp(kind->text, "ByteLevel"))) {
        fprintf(stderr, "%s cuts words in a way that this program does not know\n", path);
        exit(1);
    }
    for (const Json *j = vocab->first; j; j = j->next) if (j->number >= t->ids) t->ids = j->number + 1;
    for (const Json *j = added ? added->first : NULL; j; j = j->next, t->specials++)
        if (json_number(j, "id", 0) >= t->ids) t->ids = json_number(j, "id", 0) + 1;
    for (t->words = 1024; t->words < 2 * (size_t)t->ids;) t->words *= 2;
    t->word = calloc(t->words, sizeof *t->word), t->byid = calloc(t->ids, sizeof *t->byid);
    t->special = calloc(t->specials + 1, sizeof *t->special);
    t->specials = 0;
    for (const Json *j = added ? added->first : NULL; j; j = j->next) {
        const Json *s = json_get(j, "content");
        const Word w = {s->text, s->bytes, json_number(j, "id", 0)};
        t->special[t->specials++] = t->byid[w.id] = w;
    }
    for (const Json *j = vocab->first; j; j = j->next) {
        const Word w = {j->key, plain(j->key), j->number};
        *place(t, w.s, w.n) = w;
        if (!t->byid[w.id].s) t->byid[w.id] = w;
    }
    for (int b = 0; b < 256; b++) {
        const char c = b;
        const Word *w = place(t, &c, 1);
        t->single[b] = w->s ? w->id : -1;
    }
    size_t n = 0;
    const Json *merges = json_get(model, "merges");
    for (const Json *j = merges->first; j; j = j->next) n++;
    for (t->joins = 1024; t->joins < 2 * n;) t->joins *= 2;
    t->join = calloc(t->joins, sizeof *t->join);
    int rank = 0;
    for (const Json *j = merges->first; j; j = j->next) {
        char *a, *b;
        if (j->kind == '[') a = j->first->text, b = j->first->next->text;
        else a = j->text, b = strchr(a + 1, ' '), *b++ = 0;
        const int na = plain(a), nb = plain(b);
        char *both = malloc(na + nb);
        memcpy(both, a, na), memcpy(both + na, b, nb);
        const Word *l = place(t, a, na), *r = place(t, b, nb), *w = place(t, both, na + nb);
        rank++;
        if (l->s && r->s && w->s && !slot(t, l->id, r->id)->rank)
            *slot(t, l->id, r->id) = (Join){(uint64_t)l->id << 32 | (uint32_t)r->id, rank, w->id};
        free(both);
    }
    return t;
}
int tokenizer_id(const Tokenizer *t, const char *word)
{
    for (int i = 0; i < t->specials; i++) if (!strcmp(t->special[i].s, word)) return t->special[i].id;
    return -1;
}
char *tokenizer_text(const Tokenizer *t, const int *ids, long n)
{
    size_t bytes = 1;
    for (long i = 0; i < n; i++) bytes += ids[i] < t->ids ? t->byid[ids[i]].n : 0;
    char *s = malloc(bytes), *p = s;
    for (long i = 0; i < n; i++) if (ids[i] < t->ids && t->byid[ids[i]].s) memcpy(p, t->byid[ids[i]].s, t->byid[ids[i]].n), p += t->byid[ids[i]].n;
    *p = 0;
    return s;
}

/* ---------------------------------------------------------------- kinds of characters */
static int within(const unsigned (*r)[2], int n, unsigned c)
{
    int a = 0;
    while (n > a) {
        const int m = (a + n) / 2;
        if (c > r[m][1]) a = m + 1; else n = m;
    }
    return c >= r[a][0] && c <= r[a][1];
}
enum { OTHER, LETTER, NUMBER, BLANK };
static int kind_of(unsigned c)
{
    if (c < 128) return (c | 32) - 'a' < 26u ? LETTER : c - '0' < 10u ? NUMBER : c == ' ' || (c >= 9 && c <= 13) ? BLANK : OTHER;
    if (c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000) return BLANK;
    if (within(LETTERS, sizeof LETTERS / sizeof *LETTERS - 1, c)) return LETTER;
    return within(NUMBERS, sizeof NUMBERS / sizeof *NUMBERS - 1, c) ? NUMBER : OTHER;
}

/* ---------------------------------------------------------------- encoding */
typedef struct { int *id; long n, room; } List;
static void append(List *l, int id)
{
    if (l->n == l->room) l->id = realloc(l->id, (l->room = 2 * l->room + 64) * sizeof *l->id);
    l->id[l->n++] = id;
}
static void piece(const Tokenizer *t, const char *s, size_t bytes, List *out)
{
    const Word *w = bytes < 1000 ? place(t, s, bytes) : NULL;
    const long from = out->n;
    if (w && w->s && bytes == 1) { append(out, w->id); return; }
    for (size_t i = 0; i < bytes; i++) append(out, t->single[(unsigned char)s[i]]);
    int *id = out->id + from;
    for (long n = bytes;;) {
        int best = 0, with = 0;
        for (long i = 0; i + 1 < n; i++) {
            const Join *j = slot(t, id[i], id[i + 1]);
            if (j->rank && (!best || j->rank < best)) best = j->rank, with = j->id;
        }
        if (!best) { out->n = from + n; return; }
        long k = 0;
        for (long i = 0; i < n; k++) {          /* join this pair wherever it stands */
            const Join *j = i + 1 < n ? slot(t, id[i], id[i + 1]) : NULL;
            if (j && j->rank == best) id[k] = with, i += 2;
            else id[k] = id[i++];
        }
        n = k;
    }
}

typedef struct { const char *s; size_t *at; unsigned *c; unsigned char *kind; long n; } Chars;
static int contraction(const Chars *x, long i, long end, int any_case)  /* 's 't 'm 'd 're 've 'll: its length or 0 */
{
    if (x->c[i] != '\'' || i + 1 >= end) return 0;
    unsigned a = x->c[i + 1], b = i + 2 < end ? x->c[i + 2] : 0;
    if (any_case) a = a - 'A' < 26u ? a | 32 : a == 0x17f ? 's' : a, b = b - 'A' < 26u ? b | 32 : b;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
}
static long blanks(const Chars *x, long i, long end)    /* \s+(?!\S)|\s+ : leaves the last blank to the word after it */
{
    long j = i;
    while (j < end && x->kind[j] == BLANK) j++;
    return j < end && j - i > 1 ? j - 1 : j;
}
#define NEWLINE(c) ((c) == '\n' || (c) == '\r')
static long next_qwen(const Chars *x, long i, long end)
{
    long j = i;
    const int c = contraction(x, i, end, 1);
    if (c) return i + c;
    if (x->kind[i] == LETTER || (x->kind[i] != NUMBER && !NEWLINE(x->c[i]) && i + 1 < end && x->kind[i + 1] == LETTER)) {
        for (j++; j < end && x->kind[j] == LETTER;) j++;
        return j;
    }
    if (x->kind[i] == NUMBER) return i + 1;
    if (x->c[j] == ' ' && j + 1 < end && x->kind[j + 1] == OTHER) j++;
    if (x->kind[j] == OTHER) {
        while (j < end && x->kind[j] == OTHER) j++;
        while (j < end && NEWLINE(x->c[j])) j++;
        return j;
    }
    long last = -1;                             /* \s*[\r\n]+ : up to the last line end of these blanks */
    for (j = i; j < end && x->kind[j] == BLANK; j++) if (NEWLINE(x->c[j])) last = j;
    return last >= 0 ? last + 1 : blanks(x, i, end);
}
static long next_gpt2(const Chars *x, long i, long end)
{
    const int c = contraction(x, i, end, 0);
    if (c) return i + c;
    long j = i;
    if (x->c[i] == ' ' && i + 1 < end && x->kind[i + 1] != BLANK) j++;
    const int k = x->kind[j];
    if (k == BLANK) return blanks(x, i, end);
    while (j < end && x->kind[j] == k) j++;
    return j;
}
static void ordinary(const Tokenizer *t, const char *s, size_t bytes, List *out)
{
    if (!bytes) return;
    Chars x = {s, malloc((bytes + 1) * sizeof *x.at), malloc(bytes * sizeof *x.c), malloc(bytes), 0};
    size_t at = 0;
    for (int n; at < bytes; at += n, x.n++) x.at[x.n] = at, x.c[x.n] = point(s + at, &n), x.kind[x.n] = kind_of(x.c[x.n]);
    x.at[x.n] = bytes;
    for (long i = 0, end; i < x.n;) {
        end = x.n;
        if (t->digits) {                        /* SmolLM2 takes every digit out before it looks at the words */
            if (x.kind[i] == NUMBER) end = i + 1;
            else for (end = i; end < x.n && x.kind[end] != NUMBER;) end++;
        }
        while (i < end) {
            const long j = t->qwen ? next_qwen(&x, i, end) : next_gpt2(&x, i, end);
            piece(t, s + x.at[i], x.at[j] - x.at[i], out);
            i = j;
        }
    }
    free(x.at), free(x.c), free(x.kind);
}
long tokenizer_ids(const Tokenizer *t, const char *text, size_t bytes, int **ids)
{
    List out = {0};
    size_t from = 0;
    for (size_t i = 0; i < bytes;) {
        const Word *best = NULL;
        for (int k = 0; k < t->specials; k++) {
            const Word *w = &t->special[k];
            if (*w->s == text[i] && (size_t)w->n <= bytes - i && !memcmp(w->s, text + i, w->n) && (!best || w->n > best->n)) best = w;
        }
        if (!best) { i++; continue; }
        ordinary(t, text + from, i - from, &out);
        append(&out, best->id);
        from = i += best->n;
    }
    ordinary(t, text + from, bytes - from, &out);
    *ids = out.id;
    return out.n;
}

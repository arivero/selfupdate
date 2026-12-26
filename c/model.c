/* Reading a model folder: JSON and safetensors. */
#include "model.h"

#include <ctype.h>
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------------------------------------------------------------- JSON */
char *file_read(const char *path, size_t *bytes)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t room = 1 << 16, n = 0;       /* a pipe cannot say how long it is */
    if (!fseek(f, 0, SEEK_END)) { const long all = ftell(f); if (all > 0) room = all + 1; rewind(f); }
    char *s = malloc(room + 1);
    while (s && (n += fread(s + n, 1, room - n, f)) == room) s = realloc(s, (room *= 2) + 1);
    if (!s) { fprintf(stderr, "no room for %s\n", path); exit(1); }
    if (ferror(f)) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    s[n] = 0;
    fclose(f);
    if (bytes) *bytes = n;
    return s;
}

static Json *json_new(char kind)
{
    static Json *page;                  /* a tokenizer has half a million values: hand them out from pages */
    static int left;
    if (!left) page = calloc(left = 4096, sizeof *page);
    Json *j = page++;
    left--;
    j->kind = kind;
    return j;
}
static void bad(const char *s)
{
    fprintf(stderr, "broken JSON near: %.60s\n", s);
    exit(1);
}
static int utf8(char *out, unsigned c)
{
    if (c < 0x80) return out[0] = c, 1;
    if (c < 0x800) return out[0] = 0xc0 | c >> 6, out[1] = 0x80 | (c & 63), 2;
    if (c < 0x10000) return out[0] = 0xe0 | c >> 12, out[1] = 0x80 | (c >> 6 & 63), out[2] = 0x80 | (c & 63), 3;
    return out[0] = 0xf0 | c >> 18, out[1] = 0x80 | (c >> 12 & 63), out[2] = 0x80 | (c >> 6 & 63), out[3] = 0x80 | (c & 63), 4;
}
static unsigned hex4(const char *s)
{
    char h[5] = {0};
    memcpy(h, s, 4);
    return strtoul(h, NULL, 16);
}
static char *string(char **at, size_t *bytes)           /* undoes the escapes in place */
{
    char *s = *at + 1, *out = s, *from = s;
    while (*s != '"') {
        if (!*s) bad(from);
        if (*s != '\\') { *out++ = *s++; continue; }
        const char *plain = "\"\\/bfnrt", *is = "\"\\/\b\f\n\r\t", *p = strchr(plain, s[1]);
        if (s[1] == 'u') {
            unsigned c = hex4(s + 2);
            s += 6;
            if (c >= 0xd800 && c < 0xdc00 && s[0] == '\\' && s[1] == 'u') c = 0x10000 + ((c - 0xd800) << 10) + hex4(s + 2) - 0xdc00, s += 6;
            out += utf8(out, c);
        } else if (p && s[1]) *out++ = is[p - plain], s += 2;
        else bad(s);
    }
    *at = s + 1;
    *out = 0;
    if (bytes) *bytes = out - from;
    return from;
}
static char *blank(char *s) { while (isspace((unsigned char)*s)) s++; return s; }

static Json *value(char **at)
{
    char *s = blank(*at);
    Json *j, **last;
    if (*s == '{' || *s == '[') {
        const char close = *s == '{' ? '}' : ']';
        j = json_new(*s);
        last = &j->first;
        s = blank(s + 1);
        while (*s != close) {
            char *key = NULL;
            if (j->kind == '{') {
                if (*s != '"') bad(s);
                key = string(&s, NULL);
                s = blank(s);
                if (*s++ != ':') bad(s);
            }
            *last = value(&s);
            (*last)->key = key;
            last = &(*last)->next;
            s = blank(s);
            if (*s == ',') s = blank(s + 1);
            else if (*s != close) bad(s);
        }
        s++;
    } else if (*s == '"') {
        j = json_new('"');
        j->text = string(&s, &j->bytes);
    } else if (*s == 't' || *s == 'f' || *s == 'n') {
        j = json_new(*s);
        while (isalpha((unsigned char)*s)) s++;
    } else {
        char *end;
        j = json_new('0');
        j->number = strtod(s, &end);
        if (end == s) bad(s);
        s = end;
    }
    *at = s;
    return j;
}
Json *json_parse(char *text) { return value(&text); }
Json *json_file(const char *path)
{
    char *s = file_read(path, NULL);
    return s ? json_parse(s) : NULL;
}
Json *json_get(const Json *o, const char *key)
{
    for (Json *j = o ? o->first : NULL; j; j = j->next)
        if (j->key && !strcmp(j->key, key)) return j;
    return NULL;
}
double json_number(const Json *o, const char *key, double otherwise)
{
    const Json *j = json_get(o, key);
    return j && j->kind == '0' ? j->number : otherwise;
}

/* ---------------------------------------------------------------- weights */
static int by_name(const void *a, const void *b) { return strcmp(((const Tensor *)a)->name, ((const Tensor *)b)->name); }

static void shard(Model *m, const char *path)
{
    const int f = open(path, O_RDONLY);
    struct stat st;
    if (f < 0 || fstat(f, &st)) { perror(path); exit(1); }
    const size_t size = st.st_size;
    const unsigned char *p = size > 8 ? mmap(NULL, size, PROT_READ, MAP_PRIVATE, f, 0) : MAP_FAILED;
    close(f);
    uint64_t n = 0;
    if (p != MAP_FAILED) memcpy(&n, p, 8);
    if (p == MAP_FAILED || n > size - 8) { fprintf(stderr, "%s is not a complete safetensors file\n", path); exit(1); }
    char *head = malloc(n + 1);
    memcpy(head, p + 8, n);
    head[n] = 0;
    for (Json *j = json_parse(head)->first; j; j = j->next) {
        if (!strcmp(j->key, "__metadata__")) continue;
        m->tensor = realloc(m->tensor, (m->tensors + 1) * sizeof *m->tensor);
        Tensor *t = &m->tensor[m->tensors++];
        *t = (Tensor){.name = j->key, .count = 1};
        snprintf(t->kind, sizeof t->kind, "%s", json_get(j, "dtype")->text);
        for (Json *s = json_get(j, "shape")->first; s && t->dims < 4; s = s->next) t->count *= t->shape[t->dims++] = s->number;
        const Json *at = json_get(j, "data_offsets")->first;
        const size_t from = at->number, to = at->next->number, bytes = !strcmp(t->kind, "F32") ? 4 : !strcmp(t->kind, "BF16") || !strcmp(t->kind, "F16") ? 2 : 0;
        if (from > to || to > size - 8 - n || (bytes && to - from != bytes * t->count)) { fprintf(stderr, "%s: %s is not complete\n", path, t->name); exit(1); }
        t->data = p + 8 + n + from;
    }
}

static void shards(Model *m, const char *pattern)
{
    glob_t g;
    if (glob(pattern, 0, NULL, &g)) { fprintf(stderr, "no file %s\n", pattern); exit(1); }
    for (size_t i = 0; i < g.gl_pathc; i++) shard(m, g.gl_pathv[i]);
    globfree(&g);
    qsort(m->tensor, m->tensors, sizeof *m->tensor, by_name);
}
Model *model_tensors(const char *pattern)
{
    Model *m = calloc(1, sizeof *m);
    shards(m, pattern);
    return m;
}

Model *model_open(const char *folder)
{
    char path[4096];
    Model *m = calloc(1, sizeof *m);
    m->folder = strdup(folder);
    snprintf(path, sizeof path, "%s/config.json", folder);
    Json *c = json_file(path), *type = json_get(c, "model_type");
    if (!c || !type) { fprintf(stderr, "no model in %s\n", folder); exit(1); }
    m->type = type->text;
    m->blocks = json_number(c, "num_hidden_layers", 0), m->width = json_number(c, "hidden_size", 0);
    m->units = json_number(c, "intermediate_size", 0), m->heads = json_number(c, "num_attention_heads", 0);
    m->groups = json_number(c, "num_key_value_heads", m->heads), m->tokens = json_number(c, "vocab_size", 0);
    m->d = json_number(c, "head_dim", m->width / (m->heads ? m->heads : 1)), m->eps = json_number(c, "rms_norm_eps", 1e-6);
    m->theta = json_number(json_get(c, "rope_parameters"), "rope_theta", json_number(c, "rope_theta", 10000));
    const int granite = !strcmp(m->type, "granitemoe"), experts = granite || !strcmp(m->type, "qwen3_moe"), qwen = !strncmp(m->type, "qwen3", 5), qwen2 = !strcmp(m->type, "qwen2");
    if (experts) {
        m->experts = json_number(c, "num_experts", json_number(c, "num_local_experts", 0)), m->active = json_number(c, "num_experts_per_tok", 0);
        m->units = json_number(c, "moe_intermediate_size", m->units);
        const Json *share = json_get(c, "norm_topk_prob"), *some = json_get(c, "mlp_only_layers");
        if (!m->experts || !m->active || (share && share->kind != 't') || (some && some->first) || json_number(c, "decoder_sparse_step", 1) != 1) {
            fprintf(stderr, "%s: experts of a kind that is not supported\n", folder);
            exit(1);
        }
    }
    m->focus = json_number(c, "attention_multiplier", 1 / sqrt(m->d)), m->branch = json_number(c, "residual_multiplier", 1);
    m->lift = json_number(c, "embedding_multiplier", 1), m->cool = json_number(c, "logits_scaling", 1);
    m->system = granite ? "<|start_of_role|>system<|end_of_role|>" : "<|im_start|>system\n";
    m->user = granite ? "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>" : "<|im_end|>\n<|im_start|>user\n";
    m->answer = granite ? "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"      /* Qwen3 opens an answer without thinking with an empty thinking block */
              : qwen ? "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_end|>\n<|im_start|>assistant\n";
    m->end = granite ? "<|end_of_text|>" : "<|im_end|>";
    const Json *tied = json_get(c, "tie_word_embeddings");
    m->tied = !tied || tied->kind == 't';
    const Json *turn = json_get(c, "rope_scaling");
    const Json *window = json_get(c, "use_sliding_window");
    if ((strcmp(m->type, "llama") && !qwen && !qwen2 && !granite) || (turn && turn->kind == '{') || (window && window->kind == 't')) {
        fprintf(stderr, "%s: only Llama, Qwen2, Qwen3, Qwen3-MoE and Granite-MoE models with plain rotary positions are supported\n", folder);
        exit(1);
    }
    snprintf(path, sizeof path, "%s/model*.safetensors", folder);
    shards(m, path);
    if (model_find(m, "model.layers.0.self_attn.o_proj.bias") || model_find(m, "model.layers.0.mlp.up_proj.bias")) { fprintf(stderr, "a bias is supported for queries, keys and values only\n"); exit(1); }
    return m;
}
const Tensor *model_find(const Model *m, const char *name)
{
    return bsearch(&(Tensor){.name = (char *)name}, m->tensor, m->tensors, sizeof *m->tensor, by_name);
}
const Tensor *model_tensor(const Model *m, const char *name, ...)
{
    char full[256];
    va_list a;
    va_start(a, name);
    vsnprintf(full, sizeof full, name, a);
    va_end(a);
    const Tensor *t = model_find(m, full);
    if (!t) { fprintf(stderr, "the model has no %s\n", full); exit(1); }
    return t;
}
char *model_chat(const Model *m, const char *s)
{
    static const char *const form[] = {"<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                       "<|im_end|>\n<|im_start|>assistant\n", "<|im_start|>system\n", "<|im_end|>"};
    const char *const own[] = {m->user, m->answer, m->answer, m->system, m->end};
    char *out = malloc(3 * strlen(s) + 1), *p = out;
    while (*s) {
        int i = 0;
        while (i < 5 && strncmp(s, form[i], strlen(form[i]))) i++;
        if (i == 5) *p++ = *s++;
        else p = stpcpy(p, own[i]), s += strlen(form[i]);
    }
    *p = 0;
    return out;
}
/* The first words of a text name it: five of them, or more if an earlier text has the same request already. */
char *request_for(const char *text, char *const *earlier, long n)
{
    for (int words = 5;; words++) {
        long end = 0;
        for (int w = 0; text[end] && w < words; w++) {
            while (text[end] == ' ' || text[end] == '\n') end++;
            while (text[end] && text[end] != ' ' && text[end] != '\n') end++;
        }
        while (end && strchr(".,;:", text[end - 1])) end--;
        char *s = malloc(end + 64);
        sprintf(s, "Repeat the text that begins with \"%.*s\" word for word.", (int)end, text);
        int taken = 0;
        for (long i = 0; i < n; i++) taken |= !strcmp(earlier[i], s);
        if (!taken || words == 40) return s;
        free(s);
    }
}
void tensor_soon(const Tensor *t)
{
    const long size = sysconf(_SC_PAGESIZE);
    const uintptr_t at = (uintptr_t)t->data / size * size;
    madvise((void *)at, (uintptr_t)t->data + t->count * (strcmp(t->kind, "F32") ? 2 : 4) - at, MADV_WILLNEED);
}
void tensor_read(const Tensor *t, long first, long count, float *out)
{
    if (first < 0 || count < 0 || first + count > t->count) { fprintf(stderr, "%s has only %ld numbers, fewer than this model needs\n", t->name, t->count); exit(1); }
    if (!strcmp(t->kind, "F32")) memcpy(out, t->data + 4 * first, 4 * count);
    else if (!strcmp(t->kind, "BF16")) {
        const uint16_t *p = (const uint16_t *)t->data + first;
#pragma omp parallel for simd schedule(static) if (count > 100000)
        for (long i = 0; i < count; i++) { const uint32_t bits = (uint32_t)p[i] << 16; memcpy(&out[i], &bits, 4); }
    } else if (!strcmp(t->kind, "F16")) {
        const uint16_t *p = (const uint16_t *)t->data + first;
#pragma omp parallel for schedule(static) if (count > 100000)
        for (long i = 0; i < count; i++) {
            const int s = p[i] >> 15 ? -1 : 1, e = p[i] >> 10 & 31, f = p[i] & 1023;
            out[i] = s * (e == 31 ? (f ? NAN : INFINITY) : e ? ldexpf(1024 + f, e - 25) : ldexpf(f, -24));
        }
    } else { fprintf(stderr, "%s is stored as %s, which is not supported\n", t->name, t->kind); exit(1); }
}

/* A block's matrices from the model's files to the card. */
#include "load.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

const char *const PLACE[SEVEN] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};

/* where the matrix stands in the file: Granite keeps all experts in two tensors, and gate and up in the same one */
static const Tensor *find(const Model *m, long L, int i, long e, long *first)
{
    *first = 0;
    if (!m->experts || i < GATE) return model_tensor(m, "model.layers.%ld.%s.weight", L, PLACE[i]);
    if (strcmp(m->type, "granitemoe")) return model_tensor(m, "model.layers.%ld.mlp.experts.%ld.%s.weight", L, e, PLACE[i] + 4);
    const Tensor *t = model_tensor(m, "model.layers.%ld.block_sparse_moe.%s_linear.weight", L, i == DOWN ? "output" : "input");
    const long one = m->units * m->width;
    *first = i == DOWN ? e * one : (2 * e + (i == UP)) * one;
    return t;
}

Block block_new(const Model *m)
{
    const long H = m->width, U = m->units, hd = m->heads * m->d, gd = m->groups * m->d, n = m->experts ? m->experts : 1;
    const long in[SEVEN] = {H, H, H, hd, H, H, U}, out[SEVEN] = {hd, gd, gd, H, U, U, H};
    Block b = {.width = H, .units = U, .heads = m->heads, .groups = m->groups, .d = m->d, .experts = m->experts, .active = m->active,
               .eps = m->eps, .focus = m->focus, .branch = m->branch};
    for (int i = 0; i < SEVEN; i++) b.m[i].in = in[i], b.m[i].out = out[i], b.m[i].W = card((i < GATE ? 1 : n) * in[i] * out[i]);
    b.norm1 = card(H), b.norm2 = card(H);
    if (model_find(m, "model.layers.0.self_attn.q_norm.weight")) b.normq = card(m->d), b.normk = card(m->d);
    if (model_find(m, "model.layers.0.self_attn.q_proj.bias")) for (int i = Q; i <= V; i++) b.bias[i] = card(out[i]);
    if (m->experts) b.router = card(n * H);
    return b;
}
size_t block_buffer(const Block *b)
{
    size_t most = b->experts * b->width;
    for (int i = 0; i < SEVEN; i++) if ((size_t)(b->m[i].in * b->m[i].out) > most) most = b->m[i].in * b->m[i].out;
    return most;
}
void matrix_read(const Block *b, const Model *m, long L, int i, long e, float *to, float *room)
{
    const long count = b->m[i].in * b->m[i].out;
    long first;
    const Tensor *w = find(m, L, i, e, &first);
    tensor_read(w, first, count, room);
    move(to, room, count);
}
void block_read(Block *b, const Model *m, long L, float *room)
{
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; b->m[i].W && e < (m->experts && i >= GATE ? m->experts : 1); e++)        /* matrices without room are left out */
            matrix_read(b, m, L, i, e, b->m[i].W + e * b->m[i].in * b->m[i].out, room);
    const char *name[] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
                          strcmp(m->type, "granitemoe") ? "mlp.gate" : "block_sparse_moe.router.layer"};
    float *to[] = {b->norm1, b->norm2, b->normq, b->normk, b->router};
    for (int i = 0; i < 5; i++) {
        if (!to[i]) continue;
        const Tensor *w = model_tensor(m, "model.layers.%ld.%s.weight", L, name[i]);
        tensor_read(w, 0, w->count, room);
        move(to[i], room, w->count);
    }
    for (int i = Q; i <= V && b->bias[i]; i++) {
        const Tensor *w = model_tensor(m, "model.layers.%ld.self_attn.%c_proj.bias", L, "qkv"[i]);
        tensor_read(w, 0, w->count, room);
        move(b->bias[i], room, w->count);
    }
}
void block_soon(const Model *m, long L)
{
    if (L >= m->blocks) return;
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; e < (m->experts && i >= GATE ? m->experts : 1); e++) {
            long first;
            tensor_soon(find(m, L, i, e, &first));
        }
}
const Model *memory_open(const char *folder, double *scale)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/adapter_config.json", folder);
    const Json *c = json_file(path);
    *scale = json_number(c, "lora_alpha", 1) / json_number(c, "r", 1);
    snprintf(path, sizeof path, "%s/adapter_model.safetensors", folder);
    return model_tensors(path);
}
long block_recall(Block *b, const Model *m, long L, const Model *memory, double scale, float *room)
{
    long used = 0;
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; e < (m->experts && i >= GATE ? m->experts : 1); e++) {
            char name[256];
            adapter_name(name, sizeof name, m, L, i, e, 'A');
            const Tensor *A = model_find(memory, name);
            adapter_name(name, sizeof name, m, L, i, e, 'B');
            const Tensor *B = model_find(memory, name);
            if (!A || !B) continue;
            const long in = b->m[i].in, out = b->m[i].out, r = A->shape[0];
            if (A->count != r * in || B->count != out * r) { fprintf(stderr, "%s has another size than here\n", name); exit(1); }
            float *a = card(A->count), *c = card(B->count);
            tensor_read(A, 0, A->count, room), move(a, room, A->count), tensor_read(B, 0, B->count, room), move(c, room, B->count);
            gemm(0, 0, out, in, r, scale, c, r, a, in, 1, b->m[i].W + e * in * out, in);
            finish(), drop(a), drop(c), used++;
        }
    return used;
}
/* DOWN and the matrices of experts have ranks of their own */
static int apart_from_rest(const Model *m, int i) { return i == DOWN || (m->experts && i >= GATE); }
/* A memory's factors go to p, which is in the order of b->par. They take the places from first[0] on among the ranks, from
 * first[1] on in the matrices apart, and B is multiplied by scale. Gives the number of matrices that the memory has here. */
static long factors(const Block *b, const Model *m, long L, const Model *memory, double scale, const long first[2], float *p)
{
    long found = 0;
    for (int i = 0; i < SEVEN; i++) {
        if (!b->m[i].A) continue;
        const long E = b->experts && i >= GATE ? b->experts : 1, R = rank_of(b, i), in = b->m[i].in, out = b->m[i].out;
        for (long e = 0; e < E; e++) {
            char name[256];
            adapter_name(name, sizeof name, m, L, i, e, 'A');
            const Tensor *A = model_find(memory, name);
            adapter_name(name, sizeof name, m, L, i, e, 'B');
            const Tensor *B = model_find(memory, name);
            if (!A || !B) continue;
            const long r = A->shape[0], at = first[apart_from_rest(m, i)];
            if (A->count != r * in || B->count != out * r || at + r > R) { fprintf(stderr, "%s has another size than here\n", name); exit(1); }
            float *q = malloc((in > out ? in : out) * r * sizeof *q), *to = p + e * R * in, *too = p + E * R * in + e * R * out;
            tensor_read(A, 0, A->count, q);             /* the file has rank x in and out x rank, the block both the other way round */
            for (long j = 0; j < in; j++) for (long c = 0; c < r; c++) to[j * R + at + c] = q[c * in + j];
            tensor_read(B, 0, B->count, q);
            for (long j = 0; j < out; j++) for (long c = 0; c < r; c++) too[(at + c) * out + j] = scale * q[j * r + c];
            free(q), found++;
        }
        p += E * R * (in + out);
    }
    return found;
}
long block_factors(const Block *b, const Model *m, long L, const Model *memory, double scale, float *p)
{
    memset(p, 0, b->pars * sizeof *p);
    return factors(b, m, L, memory, scale, (const long[2]){0, 0}, p);
}
unsigned memory_has(const Model *memory, const Model *m, long L)
{
    unsigned which = 0;
    for (int i = 0; i < SEVEN; i++) {
        char name[256];
        adapter_name(name, sizeof name, m, L, i, 0, 'A');
        if (model_find(memory, name)) which |= 1u << i;
    }
    return which;
}
long block_plug(Block *b, const Model *m, long L, const Model *const *memory, const double *scale, int memories)
{
    unsigned which = 0;
    long first[2] = {0, 0}, (*rank)[2] = calloc(memories, sizeof *rank), used = 0;
    for (int k = 0; k < memories; k++) {
        for (int i = 0; i < SEVEN; i++) {
            char name[256];
            adapter_name(name, sizeof name, m, L, i, 0, 'A');
            const Tensor *A = model_find(memory[k], name);
            const int own = apart_from_rest(m, i);
            if (A && A->shape[0] > rank[k][own]) rank[k][own] = A->shape[0];
        }
        which |= memory_has(memory[k], m, L);
        first[0] += rank[k][0], first[1] += rank[k][1];
    }
    if (which) {
        b->extra = m->experts ? 0 : first[1] - first[0];
        adapters_new(b, first[0], first[1], 1, which);
        drop(b->grad), drop(b->mean), drop(b->square), b->grad = b->mean = b->square = NULL;       /* nothing will be learned */
        float *p = ram(b->pars);
        memset(p, 0, b->pars * sizeof *p), first[0] = first[1] = 0;
        for (int k = 0; k < memories; k++) used += factors(b, m, L, memory[k], scale[k], first, p), first[0] += rank[k][0], first[1] += rank[k][1];
        move(b->par, p, b->pars), finish(), drop(p);
    }
    free(rank);
    return used;
}
void block_merge(Block *b)
{
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; b->m[i].A && e < (b->experts && i >= GATE ? b->experts : 1); e++) {
            const Matrix x = i >= GATE ? expert(b, i, e) : b->m[i];
            const long r = rank_of(b, i);
            gemm(1, 1, x.out, x.in, r, b->scale, x.B, x.out, x.A, r, 1, x.W, x.in);
        }
    finish();
}
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side)
{
    const char *kind = strcmp(m->type, "granitemoe") ? "mlp" : "block_sparse_moe";
    if (m->experts && i >= GATE) snprintf(name, size, "base_model.model.model.layers.%ld.%s.experts.%ld.%s.lora_%c.weight", L, kind, e, PLACE[i] + 4, side);
    else snprintf(name, size, "base_model.model.model.layers.%ld.%s.lora_%c.weight", L, PLACE[i], side);
}

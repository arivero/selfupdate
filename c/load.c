/* A block's matrices from the model's files to the card. */
#include "load.h"

#include <math.h>
#include <stdio.h>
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
    if (m->experts) b.router = card(n * H);
    return b;
}
size_t block_buffer(const Block *b)
{
    size_t most = b->experts * b->width;
    for (int i = 0; i < SEVEN; i++) if ((size_t)(b->m[i].in * b->m[i].out) > most) most = b->m[i].in * b->m[i].out;
    return most;
}
void block_read(Block *b, const Model *m, long L, float *room)
{
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; e < (m->experts && i >= GATE ? m->experts : 1); e++) {
            const long count = b->m[i].in * b->m[i].out;
            long first;
            const Tensor *w = find(m, L, i, e, &first);
            tensor_read(w, first, count, room);
            move(b->m[i].W + e * count, room, count);
        }
    const char *name[] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
                          strcmp(m->type, "granitemoe") ? "mlp.gate" : "block_sparse_moe.router.layer"};
    float *to[] = {b->norm1, b->norm2, b->normq, b->normk, b->router};
    for (int i = 0; i < 5; i++) {
        if (!to[i]) continue;
        const Tensor *w = model_tensor(m, "model.layers.%ld.%s.weight", L, name[i]);
        tensor_read(w, 0, w->count, room);
        move(to[i], room, w->count);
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
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side)
{
    const char *kind = strcmp(m->type, "granitemoe") ? "mlp" : "block_sparse_moe";
    if (m->experts && i >= GATE) snprintf(name, size, "base_model.model.model.layers.%ld.%s.experts.%ld.%s.lora_%c.weight", L, kind, e, PLACE[i] + 4, side);
    else snprintf(name, size, "base_model.model.model.layers.%ld.%s.lora_%c.weight", L, PLACE[i], side);
}

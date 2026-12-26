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
        for (long e = 0; b->m[i].W && e < (m->experts && i >= GATE ? m->experts : 1); e++) {      /* matrices without room are left out */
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
            float *a = card(A->count), *c = card(B->count);
            tensor_read(A, 0, A->count, room), move(a, room, A->count), tensor_read(B, 0, B->count, room), move(c, room, B->count);
            gemm(0, 0, out, in, r, scale, c, r, a, in, 1, b->m[i].W + e * in * out, in);
            finish(), drop(a), drop(c), used++;
        }
    return used;
}
void block_merge(Block *b)
{
    for (int i = 0; i < SEVEN; i++)
        for (long e = 0; b->m[i].A && e < (b->experts && i >= GATE ? b->experts : 1); e++) {
            const Matrix x = i >= GATE ? expert(b, i, e) : b->m[i];
            const long r = b->experts && i >= GATE ? b->rank_experts : b->rank;
            gemm(1, 1, x.out, x.in, r, b->scale, x.B, x.out, x.A, r, 1, x.W, x.in);
        }
    finish();
}
/* One group of n <= 32 weights: whole numbers q from 0 to 2^bits - 1 and a scale, x = (q - half) scale. Without `use` this is
 * the plain rule of Q4_0: the weight that is farthest from zero gets the lowest number. With it, 19 scales near that one
 * are tried, and the one with the smallest error counts, where every weight's error is multiplied by its column's use. */
static float round_group(const float *x, const float *use, int n, int bits, unsigned char *q)
{
    const int half = 1 << (bits - 1), top = 2 * half - 1;
    float far = 0, most = 0;
    for (int j = 0; j < n; j++) if (fabsf(x[j]) > far) far = fabsf(x[j]), most = x[j];
    if (!far) { memset(q, half, n); return 0; }
    float best = -1, pick = -half / most, scale = most / -half;
    for (int s = use ? -9 : 0; s <= (use ? 9 : 0) && use; s++) {
        const float id = -(half + 0.1f * s) / most;
        float xq = 0, qq = 0;
        for (int j = 0; j < n; j++) {
            float k = floorf(x[j] * id + 0.5f);
            k = k < -half ? -half : k > half - 1 ? half - 1 : k;
            xq += use[j] * x[j] * k, qq += use[j] * k * k;
        }
        if (qq > 0 && xq * xq > best * qq) best = xq * xq / qq, pick = id, scale = xq / qq;
    }
    for (int j = 0; j < n; j++) {
        const int k = (int)floorf(x[j] * pick + (half + 0.5f));
        q[j] = k < 0 ? 0 : k > top ? top : k;
    }
    return (float)(_Float16)scale;
}
void round_weights(float *w, const float *use, long n, int bits)
{
    unsigned char q[32];
    for (long i = 0; i < n; i += 32) {
        const int k = n - i < 32 ? n - i : 32;
        const float s = round_group(w + i, use ? use + i : NULL, k, bits, q);
        for (int j = 0; j < k; j++) w[i + j] = (q[j] - (1 << (bits - 1))) * s;
    }
}
void pack_weights(const float *w, const float *use, long rows, long n, unsigned *code, _Float16 *step)
{
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++)
        for (long i = 0; i < n; i += 32) {
            const long g = (r * n + i) / 32;
            unsigned char q[32];
            step[g] = round_group(w + r * n + i, use ? use + i : NULL, 32, 4, q);
            for (int k = 0; k < 4; k++) {
                unsigned all = 0;
                for (int j = 0; j < 8; j++) all |= (unsigned)q[8 * k + j] << 4 * j;
                code[4 * g + k] = all;
            }
        }
}
static const int INPUT[SEVEN] = {0, 0, 0, 1, 2, 2, 3};          /* which of the four inputs in uses() each matrix has */
static void check_packing(const Matrix *m)
{
    if (m->in % 32 || m->in * m->out % 64) { fprintf(stderr, "a matrix with rows of %ld weights cannot be packed\n", m->in); exit(1); }
}
void block_pack(Block *b, float *buffer, float *room, FILE *from)
{
    for (int i = 0; i < SEVEN; i++) {
        Matrix *m = &b->m[i];
        const long one = m->in * m->out, n = b->experts && i >= GATE ? b->experts : 1;
        check_packing(m);
        m->code = card(n * one / 8), m->step = card(n * one / 64), m->room = room;
        float *code = ram(one / 8), *step = ram(one / 64);
        for (long e = 0; e < n; e++) {
            if (!from) move(buffer, m->W + e * one, one), finish(), pack_weights(buffer, NULL, m->out, m->in, (unsigned *)code, (_Float16 *)step);
            else if (fread(code, 4, one / 8, from) != (size_t)one / 8 || fread(step, 4, one / 64, from) != (size_t)one / 64) { fprintf(stderr, "the packed file is too short for this model\n"); exit(1); }
            move(m->code + e * one / 8, code, one / 8), move(m->step + e * one / 64, step, one / 64), finish();
        }
        drop(code), drop(step), drop(m->W), m->W = NULL;
    }
}
double block_round(Block *b, int bits, float *room, float *const used[4], FILE *to)
{
    double cut = 0, all = 0;
    for (int i = 0; i < SEVEN; i++) {
        const long in = b->m[i].in, out = b->m[i].out, one = in * out;
        float *use = NULL, *code = NULL, *step = NULL;
        if (used) {                                     /* a column that is hardly used still counts a little */
            use = ram(in), move(use, used[INPUT[i]], in), finish();
            double mean = 0;
            for (long j = 0; j < in; j++) mean += use[j] / in;
            for (long j = 0; j < in; j++) use[j] = mean > 0 ? use[j] / mean + 0.01f : 1;
        }
        if (to) check_packing(&b->m[i]), code = ram(one / 8), step = ram(one / 64);
        for (long e = 0; e < (b->experts && i >= GATE ? b->experts : 1); e++) {
            float *W = b->m[i].W + e * one;
            move(room, W, one), finish();
            if (to) {
                pack_weights(room, use, out, in, (unsigned *)code, (_Float16 *)step);
                if (fwrite(code, 4, one / 8, to) != (size_t)one / 8 || fwrite(step, 4, one / 64, to) != (size_t)one / 64) { fprintf(stderr, "the disk is full\n"); exit(1); }
            }
#pragma omp parallel for schedule(static) reduction(+ : cut, all)
            for (long o = 0; o < out; o++) {
                float was[in], *w = room + o * in;
                memcpy(was, w, sizeof was);
                round_weights(w, use, in, bits);
                for (long j = 0; j < in; j++) cut += (double)(w[j] - was[j]) * (w[j] - was[j]), all += (double)was[j] * was[j];
            }
            move(W, room, one), finish();
        }
        drop(use), drop(code), drop(step);
    }
    return cut / all;
}
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side)
{
    const char *kind = strcmp(m->type, "granitemoe") ? "mlp" : "block_sparse_moe";
    if (m->experts && i >= GATE) snprintf(name, size, "base_model.model.model.layers.%ld.%s.experts.%ld.%s.lora_%c.weight", L, kind, e, PLACE[i] + 4, side);
    else snprintf(name, size, "base_model.model.model.layers.%ld.%s.lora_%c.weight", L, PLACE[i], side);
}

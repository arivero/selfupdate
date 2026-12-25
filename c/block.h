/* One transformer block of a Llama or Qwen3 model, with adapters that can learn. */
#ifndef BLOCK_H
#define BLOCK_H
#include <stddef.h>

enum { Q, K, V, O, GATE, UP, DOWN, SEVEN };     /* the seven matrices of a block */

typedef struct {
    float *W;                           /* out x in, as the model file has it */
    float *A, *B, *dA, *dB;             /* adapter: in x rank and rank x out, and their gradients; NULL if it has none */
    long in, out;
} Matrix;

typedef struct {
    long width, units, heads, groups, d;        /* numbers per state, MLP units, heads, key-value heads, numbers per head */
    long rank;
    float eps, scale;                   /* scale: what the adapter's product is multiplied by */
    float *norm1, *norm2, *normq, *normk;       /* normq and normk are NULL in Llama */
    Matrix m[SEVEN];
    float *par, *grad, *mean, *square;  /* all adapters in one piece, their gradients, and Adam's two averages */
    size_t pars;
} Block;

/* texts that lie one after the other in an array of states */
typedef struct { long texts, rows; long *start, *len; } Batch;

/* what the way back needs from the way there, for up to `rows` rows */
typedef struct {
    long rows, longest;
    size_t weights;
    float *x, *y, *a, *q, *k, *Qn, *Kn, *sq, *sk, *v, *z, *p, *mid, *b, *sb, *g, *u, *m, *low[SEVEN];
    float *t, *dy, *db, *dm, *dz, *dQ, *dK, *dV, *dq, *dk, *dp, *target, *c, *err;
    float *pos, *cs;
    int learns;
} Tape;

Tape *tape_new(const Block *b, long rows, size_t weights, long longest, double theta, int learns);
void tape_drop(Tape *t);
size_t attention_size(const Block *b, const Batch *n);           /* room that the batch's attention weights may take */

/* t->x to t->y. The rows' positions are set from the batch. */
void forward(const Block *b, Tape *t, const Batch *n);
/* The same for one text that goes on: t->x has `rows` new rows after `before` earlier ones, whose keys and values are in
 * K and V. The new ones are added there. */
void forward_on(const Block *b, Tape *t, float *K, float *V, long rows, long before);
/* the gradients of all adapters from t->dy, right after forward() */
void backward(Block *b, Tape *t, const Batch *n);
/* adapters for the matrices whose bit is set in `which` */
void adapters_new(Block *b, long rank, float scale, unsigned which);
void adapters_drop(Block *b);
#endif

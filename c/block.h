/* One transformer block with adapters that can learn: Llama, Qwen3, and their relatives with experts.
 *
 * A model with experts has many small MLPs in each block instead of one large one. A router picks a few
 * of them for every token and mixes what they give. */
#ifndef BLOCK_H
#define BLOCK_H
#include <stddef.h>

enum { Q, K, V, O, GATE, UP, DOWN, SEVEN };     /* the seven matrices of a block */

typedef struct {
    float *W;                           /* out x in, as the model file has it */
    float *code, *step, *room;          /* or the same in 4 bits (see unpack() in ops.h), and room for one matrix */
    float *visit;                       /* if these wait in main memory: room on the card for one matrix in 4 bits, which comes for every product anew */
    float *S;                           /* W in brief form (see ops.h) while the block trains with it, or NULL */
    float *A, *B, *dA, *dB;             /* adapter: in x rank and rank x out, and their gradients; NULL if it has none */
    float *mean, *square;               /* if the matrix itself learns: Adam's two averages for its numbers, and backward() changes W; NULL if not */
    float *E, *F, *mid;                 /* a change of the whole matrix that stays beside it, E'F: few x in and few x out, and room for the products of all rows with E */
    long few;                           /* 0 if there is none */
    long in, out;
} Matrix;

typedef struct {
    long width, units, heads, groups, d;        /* numbers per state, units per MLP, heads, key-value heads, numbers per head */
    long experts, active;               /* MLPs in the block, and how many of them each token visits; 0 for one common MLP */
    long rank, rank_experts, extra;             /* of the adapters; that of DOWN has `extra` more, without experts */
    float eps, scale;                   /* scale: what the adapter's product is multiplied by */
    float focus, branch;                /* what attention scores and the outputs of both halves are multiplied by */
    float *norm1, *norm2, *normq, *normk;       /* normq and normk are NULL in Llama */
    float *bias[3];                     /* what is added to every query, key and value; NULL but in Qwen2 */
    float *router;                      /* experts x width */
    Matrix m[SEVEN];                    /* with experts, GATE, UP and DOWN hold those of all of them, one after the other */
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
    float *own;                         /* room for the attention's gradients, if the MLP's arrays are too small for them */
    int dp_too;                         /* and is that of its weights an array of its own? */
    float *brief, *rest;                /* room for the brief form of one input, or its two halves, or of both factors of a gradient; and which one it is */
    const float *brief_of;
    int halves;                         /* products with W by halves: see block_halves() */
    /* for experts: every token has `active` places among the visits, which are sorted by expert */
    float *s, *hs, *from, *share, *where, *mix, *dmix, *hv, *bx, *yx, *dbx;
    long *first;                        /* the first visit of each expert */
    long *count;                        /* if not NULL, visits are added up here: for every group of rows one number per expert */
    const int *label;                   /* the group of each row for that; NULL: all are of group 0 */
    int learns;
    float *slope, rate;                 /* when matrices learn themselves: room for the gradient of the largest one, and what Adam needs to know for its step */
    int step;
} Tape;

Tape *tape_new(const Block *b, long rows, size_t weights, long longest, double theta, int learns);
void tape_attention(Tape *t, const Block *b, size_t weights);   /* from now on it has room for so many attention weights; what it held of them is gone */
void tape_drop(Tape *t);
size_t attention_size(const Block *b, const Batch *n);           /* room that the batch's attention weights may take */

/* From now on the products with W in forward() and backward() have brief factors; and the end of that. For training steps only:
 * a card is faster then, and the results are rounded a little. */
void block_brief(Block *b, Tape *t);
/* The same without rounding: published weights are in bfloat16 already, so two brief products, one for each half of the other factor's digits, give what one in 32
 * bits would give, in little more than half of the time. Gives 0 and does nothing if the weights are others, or on a processor. */
int block_halves(Block *b, Tape *t);
void block_full(Block *b);

/* t->x to t->y. The rows' positions are set from the batch. */
void forward(const Block *b, Tape *t, const Batch *n);
/* The same, but only as far as t->b, what goes into the MLP. */
void forward_to_mlp(const Block *b, Tape *t, const Batch *n);
/* the second half alone: t->mid holds the states behind the attention, as the first half leaves them there; then t->m and t->y are as after forward() */
void forward_from_middle(const Block *b, Tape *t, long rows);
/* The same for one text that goes on: t->x has `rows` new rows after `before` earlier ones, whose keys and values are in
 * K and V. The new ones are added there. */
void forward_on(const Block *b, Tape *t, float *K, float *V, long rows, long before);
/* Several texts go on by one row each: row i of t->x comes after before[i] earlier ones of text i, whose keys and values
 * begin at place i * room of K and V. */
void forward_each(const Block *b, Tape *t, float *K, float *V, long room, long texts, const long *before);
/* the gradients of all adapters from t->dy, right after forward() */
void backward(Block *b, Tape *t, const Batch *n);
/* From now on the matrices whose bit is set in `which` learn themselves, in 32 bits where they lie, and no adapters. backward() makes Adam's step for each of them, with
 * t->rate and as step number t->step, as soon as nothing needs its old numbers any more. So there is one gradient on the card at a time. And the end of that; what they
 * have learned stays. For blocks with one MLP. With `brief_too` all products of these steps have brief factors, as after block_brief(): the brief form of a matrix is made
 * anew after each of its steps, and what it learns still adds up in 32 bits. */
void matrices_learn(Block *b, Tape *t, unsigned which, int brief_too);
void matrices_done(Block *b, Tape *t);
/* adapters for the matrices whose bit is set in `which`; those of the experts may have a rank of their own, and b->extra is set before */
void adapters_new(Block *b, long rank, long rank_experts, float scale, unsigned which);
long rank_of(const Block *b, int i);            /* of the adapter of matrix i */
Block block_widest(const Block *b, long blocks);        /* the first block with every adapter that some of them has, and the largest rank: the tape for all of them needs this room */
/* the matrix of one expert */
Matrix expert(const Block *b, int i, long e);
void adapters_drop(Block *b);
#endif

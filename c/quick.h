/* The training step of block.c once more, made for speed: the same gradients with far fewer journeys between a card and its memory.
 *
 * On a card the products with W run at the speed of its arithmetic. Everything else waits for its memory: in block.c each state
 * goes out and comes back up to six times between two such products. Four things are different here:
 *
 *  1. The input x of a block never changes while it trains. So norm(x) and the products of Q, K and V with it are made once.
 *  2. The adapters travel with the large matrices. With t = scale x A written behind x, y = [x t] [W B']' is one product, and so
 *     is the way back, dx = [dy s] [W ; A'] with s = scale dy B'. GATE and UP are one matrix.
 *  3. Loops that follow each other are one loop: the residual sum, the norm and the comparison with the target, for example.
 *  4. With brief products (see ops.h) all states between them are in bfloat16, too. Sums and what is learned stay in 32 bits. */
#ifndef QUICK_H
#define QUICK_H
#include "block.h"
#ifdef __cplusplus
extern "C" {
#endif

enum { EXACT, TF32, BRIEF };                    /* the arithmetic of the products */

typedef struct Quick Quick;
int quick_can(const Block *b, int way);         /* one MLP, adapters at all seven matrices, and loops for this arithmetic and these heads on this device? */
/* for steps with up to `rows` rows and `weights` attention weights (see attention_size); the tape only gives the rotary positions */
Quick *quick_new(Block *b, const Tape *t, int way, long rows, size_t weights);
void quick_drop(Quick *q);
/* what a step has to know about the states x of whole texts: norm(x) and the products of Q, K and V with it */
size_t quick_known_size(const Quick *q, long rows);     /* so many places of a float array */
void quick_know(Quick *q, float *known, const float *x, long rows);
const float *quick_known_of(const Quick *q, const float *known, long row);
/* The gradients from a batch. Text i has the states x[i], which shall become y[i], and known[i] is about them; c[r] is what row
 * r of the batch counts, most[r], if given, what its error can count at most before it counts by its root (see bound() in ops.h).
 * err, if given, gets each row's mean square error. */
void quick_step(Quick *q, const Batch *n, const float *const *x, const float *const *y, const float *const *known, const float *c, const float *most, float *err);
void quick_refresh(Quick *q);                           /* the block's adapters have been changed from outside */
void quick_adam(Quick *q, float rate, int step);        /* the adapters learn from them */
void quick_gradients(Quick *q);                         /* for tests: writes them to b->grad */

/* ---------------------------------------------------------------- the loops: quick_cuda.cu, and quick_cpu.c for the processor
 * Arrays of type Some hold bfloat16 if `brief`, else 32-bit floats. */
typedef void Some;
typedef struct { long first, texts, high; size_t base, offset; } Pack;          /* texts that sit side by side in the attention, as if all were `high` rows long; rows and
                                                                                 * attention weights of the packs before */
int q_ready(int way, long d);                   /* are there any for this arithmetic, and for heads of d numbers, on this device? */
typedef struct { const float *x, *y; const Some *known; unsigned base, high, place, text; } Seat;       /* one row of the batch: what belongs to it, and where it sits
                                                                                                         * in the attention's matrices: row base + place of all, where each text has `high` */
/* A or B of one adapter: number u cols + v of it has its gradient at grad[u gu + v gv], a copy at to[u tu + v tv], and another one at big[u + v ld], if there is
 * a large matrix. With `second` that one is in bfloat16, and the rest that this leaves is `second` places behind it */
typedef struct { size_t first, many; float *grad; Some *to, *big; long cols, gu, gv, tu, tv, ld, second; } Piece;

/* C = alpha op(A) op(B) + beta C, for `many` triples of matrices whose first numbers are sa, sb and sc apart; C is in 32 bits if `full` */
void q_product(int way, int ta, int tb, long m, long n, long k, float alpha, const Some *A, long lda, long sa, const Some *B, long ldb, long sb,
               float beta, Some *C, long ldc, long sc, int full, long many);
/* the frozen part of each head's d numbers (from place `skip` of what is known) and what the adapter gives (`more`) are added, normed if w is given, turned
 * if cs is, and brought to their place */
void q_rows(Some *to, long ld, const float *x, long rows, long n, int brief);                                     /* the same x into every row */
void q_enter(Some *to, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs, long many, long d, float eps, int brief);
/* and the gradient back to the rows of dq */
void q_enter_back(Some *dq, long ld, const Some *from, const Seat *seat, long rows, long skip, const Some *more, long ldm, const float *w, const float *cs,
                  long many, long d, float eps, int brief);
void q_gather(Some *a, long ld, const Seat *seat, long rows, long H, int brief);                        /* norm(x) of all rows, one after the other */
/* The attention. A pack's matrices lie one behind the other: high x d for each text and head (Q and Z) or each text and group (K and V), high x high for the
 * weights p. S is room for scores. On the way back Z holds dZ. It becomes dQ; K and V become dK and dV; dp is room. */
double q_similar(void);                         /* the shortest text of a pack must have this share of the longest one's length, */
long q_even(long rows);                         /* and this is the height of the pack for a longest text of so many rows: some sizes suit a card better */
void q_attend(int way, const Pack *pack, long packs, const unsigned *len, float *S, Some *p, const Some *Q, const Some *K, const Some *V, Some *Z, long heads, long groups,
              long d, float scale);
void q_attend_back(int way, const Pack *pack, long packs, const unsigned *len, float *S, const Some *p, Some *dp, const Some *Q, Some *K, Some *V, Some *Z, long heads,
                   long groups, long d, float scale);
/* The same without matrix products of a library and in one go, for bfloat16 on some cards (attend_cuda.cu); 0 if there is nothing for this device or these sizes.
 * First Z, the sums of the values, and P, the weights of the attention, from Q, K and V. Then, with back = 1, Z holds the gradient at the sums, dQ becomes the
 * gradient of Q, and K and V are overwritten by theirs. */
enum { TEXTS_AT_ONCE = 64 };
typedef struct { int rows, first, base, high; size_t weights; } Span;           /* one text: its rows, the first of them in Z, its seats among the cells (see Seat), and its place in P and E */
typedef struct { Some *Q, *K, *V, *Z, *dQ, *P, *E; long ldz, heads, groups; float scale; Span text[TEXTS_AT_ONCE]; } Texts;
int q_triangles(const Texts *a, long texts, long longest, long d, int back);
void q_choose(Some *p, const float *S, const unsigned *len, long texts, long T, long heads, int brief);  /* scores to weights */
void q_choose_back(Some *dp, const Some *dS, const Some *p, const unsigned *len, long texts, long T, long heads, int brief);
void q_carry(Some *rows_, long ld, Some *cells, const Seat *seat, long rows, long heads, long d, int back, int brief);   /* cells to rows, or back */
/* mid = x + branch o, b = norm(mid), lack = mid - y */
void q_middle(float *mid, Some *b, long ldb, float *lack, float *s, const Some *o, long ldo, const Seat *seat, const float *w, long rows, long H, float branch, float eps, int brief);
void q_silu(Some *m, long ldm, const Some *gu, long ld, long rows, long M, int brief);
void q_miss(Some *dy, long ld, const float *lack, const float *c, long rows, long H, float branch, int brief);
void q_silu_back(Some *gu, long ld, const Some *dm, long ldm, long rows, long M, int brief);
void q_middle_back(Some *dmid, long ld, const Some *db, long ldb, const float *mid, const float *lack, const float *s, const float *c, const float *w, long rows, long H,
                   float branch, int brief);
/* one step of Adam for all adapters, whose pieces lie one after the other in par; and the copies. Without m only the copies; if `grad` is given it gets the gradients */
void q_learn(float *par, float *m, float *v, float *grad, const Piece piece[2 * SEVEN], size_t n, float rate, int step, int brief);
void q_shorten(Some *to, long ldt, const float *from, long rows, long cols, int brief);                 /* rows * cols numbers to rows that are ldt apart */
/* x = hi + lo, both in bfloat16: rows of `in` numbers and `more` others, which are written twice, for each half of the adapters */
void q_halves(Some *hi, Some *lo, long ldt, const float *x, long ldx, long rows, long in, long more);
void q_send(void *to, const void *from, size_t bytes);                                                  /* main memory to the card; `from` may change right after */

#ifdef __cplusplus
}
#endif
#endif

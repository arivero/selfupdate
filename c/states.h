/* States of whole texts, waiting in main memory or on the card while one block after the other works on them. */
#ifndef STATES_H
#define STATES_H
#include "block.h"
#include "model.h"

typedef struct { long texts, rows, *start, *len; float *h; } States;    /* text i has len[i] rows from row start[i] */

States states_new(long texts, const long *len, long width, int on_card);
States states_file(long texts, const long *len, long width, const char *folder);        /* in a nameless file of this folder */
void embed(const Model *m, States *s, long text, const int *ids, const long *rows);     /* first states: the tokens' own vectors */
void climb(const Block *b, Tape *t, States *s);                         /* all states through the block */
/* the next texts that fit into the tape: how many, from text i on; start gets their places */
long next_batch(const Block *b, const Tape *t, const States *s, long i, long *start, Batch *n);
void sizes(Tape *t, const States *a, const States *b, long H, float *out);              /* per row: mean square of a, or of a - b */
/* How strongly each input column of the block's matrices is used by these states: weighted sums of squares are added to
 * used[0] (inputs of Q, K, V), used[1] (O), used[2] (GATE, UP) and used[3] (DOWN). The states stay as they are. */
void uses(const Block *b, Tape *t, const States *s, const float *w, float *const used[4]);
float *importance(Tape *t, const States *y, long H);                    /* every token counts by its error relative to its own size */

/* What the model says after each of n states (rows x width, on the card; they are changed): the first choice, and if `next` is
 * given the logarithm of the probability of next[r]. With `other` (as many states) also how far their distributions
 * are from these: the Kullback-Leibler divergence, in `apart`. */
void read_out(const Model *m, float *h, long rows, const int *next, int *choice, float *logp, float *other, float *apart);
#endif

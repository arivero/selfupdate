/* States of whole texts, waiting in main memory or on the card while one block after the other works on them. */
#ifndef STATES_H
#define STATES_H
#include "block.h"
#include "model.h"

typedef struct { long texts, rows, *start, *len; float *h; int half; } States;          /* text i has len[i] rows from row start[i]. half: each number has 16 bits, see shorten_rows() in ops.h */

States states_new(long texts, const long *len, long width, int on_card);
States states_file(long texts, const long *len, long width, const char *folder);        /* in a nameless file of this folder */
States states_short(long texts, const long *len, long width);           /* in main memory with 16 bits for each number, half of the room */
/* Rows of the states to an array of 32-bit numbers on the card or in main memory, and back; and from one set of states to another one of the same form. */
void states_out(const States *s, long row, float *x, long rows, long width);
void states_in(States *s, long row, const float *x, long rows, long width);
void states_copy(States *to, long at, const States *from, long row, long rows, long width);
void embed(const Model *m, States *s, long text, const int *ids, const long *rows);     /* first states: the tokens' own vectors */
void climb(const Block *b, Tape *t, States *s);                         /* all states through the block */
void climb_quickly(int on);             /* from now on a card may round the factors of its products to 10 binary digits there (TF32) */
/* the next texts that fit into the tape: how many, from text i on; start gets their places */
long next_batch(const Block *b, const Tape *t, const States *s, long i, long *start, Batch *n);
void sizes(Tape *t, const States *a, const States *b, long H, float *out);              /* per row: mean square of a, or of a - b */
/* How strongly each input column of the block's matrices is used by these states: weighted sums of squares are added to
 * used[0] (inputs of Q, K, V), used[1] (O), used[2] (GATE, UP) and used[3] (DOWN). The states stay as they are.
 * Row r counts w[r]. For Q, K and V it also counts as much as it is read, see read_by() in ops.h: the first word of a text can be hundreds of times as large
 * as the others, so that an error means little to itself, but all words look at its key and its value. */
void uses(const Block *b, Tape *t, const States *s, const float *w, float *const used[4]);
/* The same sums as in uses() (used may be NULL), and beside them the whole x'x of each kind of input (n x n on the card), where gram[] is not NULL. With
 * the states y that the block should give, also x' lack for the last matrix's inputs x: units x width. No experts here. */
void grams(const Block *b, Tape *t, const States *s, const States *y, const float *w, float *const used[4], float *const gram[4], float *lack);
float *importance(Tape *t, const States *y, long H);                    /* every token counts by its error relative to its own size */
float *importance_of(Tape *t, const States *y, long H, const char *aside);     /* the same, and rows that stand aside do not decide which size is the smallest that counts */

/* What the model says after each state, for one or two sets of `rows` states (on the card; they are changed): the first choice,
 * and if `next` is given the logarithm of the probability of next[r]. For two sets `apart` gets how far the distributions of
 * the second are from those of the first: the Kullback-Leibler divergence. */
void read_out(const Model *m, float *const *states, int sets, long rows, const int *next, int *const *choice, float *const *logp, float *apart);
#endif

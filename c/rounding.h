/* A block's matrices with few digits. Every 32 weights of a row share a scale in 16 bits, and each weight keeps `bits` binary
 * digits. With 4 bits this is llama.cpp's form Q4_0: 4.5 bits per weight. Four ways lead there, each more careful than the last:
 *
 *   PLAIN     the farthest of the 32 weights gets the lowest number, which makes the very numbers of Q4_0;
 *   SCALES    19 scales near that one are tried, and errors count by how much their column is used;
 *   FEEDBACK  the columns are rounded from the last to the first, and each group of 32 takes over what the later ones got
 *             wrong in the products with the inputs (the method is known as GPTQ);
 *   REFIT     and before the MLP's last matrix is rounded, it is fitted once more to what the block's output still lacks now
 *             that the other six are rounded. */
#ifndef ROUNDING_H
#define ROUNDING_H
#include <stdio.h>

#include "block.h"

enum { PLAIN, SCALES, FEEDBACK, REFIT };
extern const int INPUT[SEVEN];          /* the matrices have four kinds of inputs: of Q, K, V; of O; of GATE and UP; of DOWN */
typedef struct {
    float *used[4];                     /* for SCALES: weighted sums of squares of each kind's columns (see uses() in states.h) */
    float *gram[4];                     /* for FEEDBACK: weighted sums of x'x for the inputs x, n x n on the card (see grams());
                                         * their factors take their place. Kinds with NULL are rounded by SCALES */
    float *lack;                        /* for REFIT: DOWN's inputs times what the output lacks, units x width, or NULL */
    double damp, ridge;                 /* added to the diagonal of x'x, as shares of its mean: damp for the feedback, ridge for the fit */
    int factored[4];                    /* set to 0 for fresh sums */
} Care;
/* The matrices `first` to `last` become rounded 32-bit floats, in their place on the card. Without `care` by the plain rule. The
 * packed numbers go to the file `to`, if there is one (4 bits only). room holds one matrix in main memory. Gives the mean square
 * of what was cut off, relative to the weights. */
double block_round(Block *b, int bits, float *room, Care *care, int first, int last, FILE *to);
/* The same for 4 bits by the plain rule, but packed on the card: the block then takes an eighth of the room, and W is given back.
 * buffer (in main memory) and room (on the card) hold one matrix each. With a file `from` the numbers are read from there. With `visit`, room on the card for
 * one packed matrix (9/64 of its numbers), the block waits in main memory, and each matrix comes to the card when it is needed; of the experts only those that
 * are visited come. */
void block_pack(Block *b, float *buffer, float *room, FILE *from, float *visit);
void block_unpack(Block *b, FILE *from);        /* or the block gets the numbers of such a file as 32-bit weights */
/* One matrix in main memory, rows x n. use: of each column, or NULL for the plain rule. L and near: the factor of its inputs' x'x
 * (see cholesky() in equation.h), or NULL. The packed form goes to code and step if they are given. */
void round_matrix(float *w, long rows, long n, int bits, const float *use, const float *L, const float *near, unsigned *code, _Float16 *step);
/* The same with a factor of the sums x'x whose groups of 32 columns are in another order: place g has the group order[g]. The last place is rounded first. */
void round_in_order(float *w, long rows, long n, int bits, const float *use, const float *L, const float *near, const int *order, unsigned *code, _Float16 *step);
void order_groups(int *order, const float *d, long n);                      /* ascending by the largest d in each group; d: the diagonal of x'x */
void sums_in_order(float *to, const float *sums, const int *order, long n);     /* x'x from the card to main memory, with its groups in that order */
#endif

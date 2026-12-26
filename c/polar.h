/* Another way to take a step, made for adapters: the thin matrices A (in x r) and B (r x out) of W' x + scale B' A' x.
 *
 * Adam moves every number of A and B by about the learning rate. How far that moves the OUTPUT of a matrix depends on how many inputs it has, how large they are, and how large
 * the other half of the adapter has become, so each model size needs a rate of its own, and the two halves can drive each other up until the loss explodes.
 * Here
 *   - the direction of a step is the momentum with all its singular values made equal (its polar factor), as in Muon (K. Jordan 2024): 64 directions move evenly;
 *   - its length is measured where it counts. Some rows of each matrix's input are kept from the first step on, and a step of rate h moves the matrix's output for them by at
 *     most h times the size of what the frozen W gives.
 * So the rate has no unit. In a block with little to learn a step of fixed rate can still be larger than the error that is left; sweep --follow therefore multiplies the
 * rate by the square root of the loss. And the gate counts less: most of its output lies far on the side where silu is flat, so its size says little about what a change of it does.
 * Its share is measured at the start, see polar_new. Direction, bound and the share of the gate were proposed by GPT-6.3-Astra. */
#ifndef POLAR_H
#define POLAR_H
#include "block.h"

typedef struct Polar Polar;
/* before the first step; x[j] are the states of the batch's texts (NULL: they are in t->x already), c[r] is what each row counts */
Polar *polar_new(Block *b, Tape *t, const Batch *n, const float *const *x, const float *c);
void polar_step(Polar *p, double h, double decay);      /* from the gradients in b->grad. Both halves shrink by decay h beforehand */
void polar_drop(Polar *p);
#endif

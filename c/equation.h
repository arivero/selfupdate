/* One block's memory without training: a ridge equation for the MLP's last matrix. */
#ifndef EQUATION_H
#define EQUATION_H
/* The map D of the given rank that makes
 *     sum over rows |q D - c|^2  +  strength * mean diagonal of q'q * |D|^2
 * smallest. q is rows x M, c is rows x H; both may be card() or ram() arrays.
 * D = A B with A: M x rank and B: rank x H, both in main memory.
 * Returns the number of refinement steps, and in *rest the largest relative
 * residual that is left in a column. */
int equation(const float *q, const float *c, long rows, long M, long H, double strength, long rank, float *A, float *B,
             double *rest);
#endif

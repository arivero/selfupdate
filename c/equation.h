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

/* The same for a block with experts, where a token visits k of E small MLPs. All experts of a token share its row, so
 * they are solved together. The rows come in batches; inside a batch the visits are sorted by expert:
 *     first[e]     the first visit of expert e, first[E] = rows k
 *     from[v]      the row of visit v               (card() array)
 *     where[r k+i] the i-th visit of row r          (card() array)
 *     q[v U ..]    what enters the expert's last matrix, times the visit's share and the row's weight
 *     c[r H ..]    what the row lacks, times its weight
 * q and c may be in the short form of shorten(); then `qs` and `cs` are their scales, otherwise 0.
 * D is a card() array, E x U x H. Where the solution has to be approached step by step, that ends after `most` steps, or
 * when ten steps have taken away less than the share `enough` of the error that is left (0: never). *rest is then the
 * relative residual of the normal equations. */
typedef struct { long rows; long *first; float *from, *where, *q, *c, qs, cs; } Visits;
/* The factor L of a symmetric matrix + ridge, in its place (n x n on the card, below the diagonal; what stands above is rubbish).
 * inverse gets the inverses of its diagonal blocks (card), near those blocks themselves (main memory, may be NULL): block by
 * block, wide x wide numbers at first row x CHOLESKY_BLOCK; both have room for n x CHOLESKY_BLOCK. Gives 0 if there is none. */
enum { CHOLESKY_BLOCK = 256 };
/* the r directions in which a symmetric H x H matrix is largest, as columns of V (H x r); in 64 bits, in main memory */
void leading(const double *S, long H, long r, double *V);
int cholesky(float *L, float *inverse, float *near, long n, double ridge);
void cholesky_solve(const float *L, const float *inverse, float *Y, long n, long columns);       /* Y becomes (L L')^-1 Y */
void cholesky_half(const float *L, const float *inverse, float *Y, long n, long columns);        /* Y becomes L^-1 Y */
void cholesky_back(const float *L, const float *inverse, float *Y, long n, long columns);        /* Y becomes L'^-1 Y */

int equation_experts(const Visits *v, long batches, long E, long k, long U, long H, double strength, int most, double enough,
                     float *D, double *rest);
#endif

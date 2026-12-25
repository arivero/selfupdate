/* The arithmetic that one transformer block needs.
 *
 * Two implementations, chosen when the program is linked:
 *     ops_cpu.c     plain C with OpenMP
 *     ops_cuda.cu   an NVIDIA card (cuBLAS and a few loops)
 *
 * Numbers are 32-bit floats and matrices are stored row after row. Arrays from
 * card() live where the arithmetic happens, arrays from ram() in main memory;
 * move() copies between any two of them. */
#ifndef OPS_H
#define OPS_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

const char *ops_name(void);
float *card(size_t n);                  /* new arrays; the program stops if there is no room */
float *ram(size_t n);
void drop(float *x);                    /* gives back an array of either kind; NULL is allowed */
double card_peak(void);                 /* the most that card() arrays have taken, in GB */
double card_free(void);                 /* what is left, in GB */
void move(float *to, const float *from, size_t n);
void zero(float *x, size_t n);
void finish(void);                      /* wait until everything is computed */
void fast(int on);                      /* matrix products may round their input to 10 binary digits (cards only) */

/* C = alpha op(A) op(B) + beta C; op(A) is m x k, op(B) is k x n; ta, tb: transposed */
void gemm(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
          const float *B, long ldb, float beta, float *C, long ldc);

void add(float *y, const float *x, size_t n);                                   /* y += x */
void silu(float *m, const float *g, const float *u, size_t n);                  /* m = silu(g) u */
void silu_back(float *g, float *u, const float *dm, size_t n);                  /* g and u become their own gradients */

/* RMSNorm of every row: y = w x s with s = 1 / sqrt(mean(x^2) + eps). s may be NULL. */
void rms_norm(float *y, float *s, const float *x, const float *w, long rows, long d, float eps);
/* dx = its gradient, or dx += its gradient if `more` */
void rms_norm_back(float *dx, const float *dy, const float *x, const float *s, const float *w, long rows, long d, int more);

/* Rotary positions. cs holds cos and sin for every position and pair; pos is the position of each row. */
void turn(float *x, long rows, long heads, long d, const float *pos, const float *cs, int back);

/* Causal attention for texts that lie one after the other: text i has len[i] rows from row start[i].
 * p keeps the attention weights, at most attention_room(heads, sum of len[i]^2) numbers. */
size_t attention_room(long heads, double squares);
void attention(float *z, float *p, const float *Q, const float *K, const float *V, long texts,
               const long *start, const long *len, long heads, long groups, long d);
/* dQ, dK, dV from dz; dp is room of the size of p */
void attention_back(float *dQ, float *dK, float *dV, float *dp, const float *dz, const float *p, const float *Q,
                    const float *K, const float *V, long texts, const long *start, const long *len, long heads,
                    long groups, long d);

/* One text goes on: `rows` new rows look at the `before` rows ahead of them and at each other's past.
 * K and V hold all before + rows rows, p is room for heads * rows * (before + rows) numbers. */
void attention_on(float *z, float *p, const float *Q, const float *K, const float *V, long rows, long before,
                  long heads, long groups, long d);

/* err[r] = mean over the row of (y - target)^2, and dy = the gradient of sum over r of c[r] err[r] */
void miss(float *dy, float *err, const float *y, const float *target, const float *c, long rows, long d);
/* out[r] = mean over the row of (a - b)^2; without b, of a^2 */
void apart(float *out, const float *a, const float *b, long rows, long d);
/* y = s[r] (a - b) row by row; without b, s[r] a. y may be a or b */
void weigh(float *y, const float *a, const float *b, const float *s, long rows, long d);
void adam(float *p, float *m, float *v, const float *g, size_t n, float rate, int step);
/* where x beats best[row], best[row] and its place first + j are replaced */
void top(float *best, float *place, const float *x, long rows, long n, long first);

#ifdef __cplusplus
}
#endif
#endif

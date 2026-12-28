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
double card_since(void);                /* the same since the last call, beside what was there then */
double card_free(void);                 /* what is left, in GB */
void card_limit(double GB);             /* card() takes no more than this in all, and card_free() counts by it: a large card acts like a small one */
int is_card(const float *x);            /* does this place lie in an array that came from card()? */
void move(float *to, const float *from, size_t n);
void zero(float *x, size_t n);
void finish(void);                      /* wait until everything is computed */
void fast(int on);                      /* matrix products may round their input to 10 binary digits (cards only) */

/* C = alpha op(A) op(B) + beta C; op(A) is m x k, op(B) is k x n; ta, tb: transposed */
void gemm(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
          const float *B, long ldb, float beta, float *C, long ldc);

void add(float *y, const float *x, size_t n);                                   /* y += x */
void add_row(float *y, const float *x, long rows, long d);                      /* the same x to every row of y */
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
               const long *start, const long *len, long heads, long groups, long d, float scale);
/* After attention() with the same texts: how much is each row read? got[j] += sum over the rows i of its text of w[i] p[i][j]^2, the mean over the heads.
 * If a row's values are wrong by 1, the rows that look at it are wrong by this much together (squared, and weighted with w). */
void read_by(float *got, const float *p, const float *w, long texts, const long *start, const long *len, long heads, long d);
/* dQ, dK, dV from dz; dp is room of the size of p */
void attention_back(float *dQ, float *dK, float *dV, float *dp, const float *dz, const float *p, const float *Q,
                    const float *K, const float *V, long texts, const long *start, const long *len, long heads,
                    long groups, long d, float scale);

/* One text goes on: `rows` new rows look at the `before` rows ahead of them and at each other's past.
 * K and V hold all before + rows rows, p is room for heads * rows * (before + rows) numbers. */
void attention_on(float *z, float *p, const float *Q, const float *K, const float *V, long rows, long before,
                  long heads, long groups, long d, float scale);
/* Several texts go on by one row each. Text i has room for `room` rows in K and V, and at[i] of them are taken (floats, as in
 * turn()). Row i of k and v becomes the next one, and row i of Q looks at it and at all before it. */
void attention_each(float *z, float *p, const float *Q, const float *k, const float *v, float *K, float *V, const float *at,
                    long room, long texts, long heads, long groups, long d, float scale);

/* n numbers to 16-bit floats and back: x = scale y. The short form takes (n + 1) / 2 places of a float array. */
void shorten(float *y, const float *x, float scale, size_t n);
void lengthen(float *x, const float *y, float scale, size_t n);
float largest(const float *x, size_t n);                        /* of the absolute values */
/* The same for rows of d numbers (an even number of them), each row with a power of two as its own scale: 11 binary digits for every number, whatever its size. The short form of
 * a row takes d / 2 + 1 places, and its scale stands in the first. */
void shorten_rows(float *y, const float *x, long rows, long d);
void lengthen_rows(float *x, const float *y, long rows, long d);

/* bfloat16, the upper half of a 32-bit float: 7 binary digits after the point, and the form in which most models are published.
 * n numbers take (n + 1) / 2 places of a float array. gemm_brief() is gemm() for such factors. Sums and result have 32 bits. A
 * card makes these products about three times as fast. */
void brief(float *y, const float *x, size_t n);
void gemm_brief(int ta, int tb, long m, long n, long k, float alpha, const float *A, long lda,
                const float *B, long ldb, float beta, float *C, long ldc);
/* x = hi + lo, both in brief form: then two brief products give what one in 32 bits would give, and on a card they take less time */
void halves(float *hi, float *lo, const float *x, size_t n);
int is_brief(const float *x, size_t n);         /* can the brief form hold all numbers as they are, and does it pay on this device? A processor says no */

/* Matrices with 4 bits for each weight. Every 32 weights of a row are a group: 32 whole numbers from 0 to 15 in four places
 * of the array `code`, and a 16-bit scale in half a place of `step`. The weight is (number - 8) times the scale. */
void unpack(float *W, const float *code, const float *step, size_t groups);
/* y = x W' for such a matrix of `out` rows and `in` columns; room has in x out numbers and is used if there are many rows of x */
void thin(float *y, const float *x, long rows, const float *code, const float *step, long out, long in, float *room);
/* The inner step of the rounding with error feedback (round_after() in rounding.c) for 32 columns, `at` to at + 31, of all rows of W at once. p[j rows + r] is what the later groups bring
 * into column j of row r, l the 32 x 32 numbers of the factor; e gets the errors, code and step the packed form if they are given. All arrays are on the card. Gives 0 and does nothing
 * where there is no card: rounding.c then does it on the processor. */
int round_columns(float *W, float *e, const float *p, const float *l, long rows, long n, long at, int bits, float *code, float *step);
/* sum[j] += sum over r of w[from[r]] x[r][j]^2: how strongly each column is used. Without `from`, w[r] */
void squares(float *sum, const float *x, const float *w, const float *from, long rows, long d);

/* Rows that visit several places, for models with experts. `from` and `where` hold row numbers.
 * pick: y[j] = s[j] x[from[j]]; without s, x[from[j]] */
void pick(float *y, const float *x, const float *from, const float *s, long rows, long d);
/* gather: y[r] = sum over i < k of s[r k + i] x[where[r k + i]], added to y[r] if `more`; without s, the plain sum */
void gather(float *y, const float *x, const float *where, const float *s, long rows, long k, long d, int more);
/* agree: out[r k + i] = x[where[r k + i]] . y[r] */
void agree(float *out, const float *x, const float *y, const float *where, long rows, long k, long d);
/* K[r[i]][s[j]] += S[i][j]; the rows of K are ld numbers long, and no place is met twice */
void deposit(float *K, long ld, const float *S, const float *r, const float *s, long m, long n);
double inner(const float *a, const float *b, size_t n);         /* sum of a b */
/* The same without waiting for the card: the sum lands in *to, which lies on the card, and the next two use it there. */
void inner_later(const float *a, const float *b, size_t n, float *to);
void to_unit(float *x, const float *square, size_t n);          /* x / sqrt(*square), and 0 if that is 0 */
void step_along(float *y, const float *x, float h, float most, float far1, const float *square1, float far2, const float *square2, size_t n);     /* y -= h min(most, far1 / sqrt(*square1), far2 / sqrt(*square2)) x; without the last if square2 is NULL */
void blend(float *y, float a, const float *x, float b, size_t n);       /* y = a x + b y */
/* y = s x */
void stretch(float *y, const float *x, float s, size_t n);

/* err[r] = mean over the row of (y - target)^2, and dy = the gradient of sum over r of c[r] err[r] */
void miss(float *dy, float *err, const float *y, const float *target, const float *c, long rows, long d);
/* No row shall count for thousands: where c[r] err[r] is more than most[r], c[r] becomes smaller by the root of most[r] / (c[r] err[r]). With these c the gradient is that of
 * a loss which grows with the square of small errors and linearly with large ones (Huber's). */
void bound(float *c, const float *err, const float *most, size_t rows);
/* out[r] = mean over the row of (a - b)^2; without b, of a^2 */
void apart(float *out, const float *a, const float *b, long rows, long d);
/* y = s[r] (a - b) row by row; without b, s[r] a. y may be a or b */
void weigh(float *y, const float *a, const float *b, const float *s, long rows, long d);
void adam(float *p, float *m, float *v, const float *g, size_t n, float rate, int step);
/* the scores x of tokens first, first + 1, ... join those seen before: highest score of the row, its place, and the sum of
 * exp(score - highest) */
void tally(float *high, float *place, float *sum, const float *x, long rows, long n, long first);
/* out += sum over j of p (log p - log q), where p and q belong to the scores x and y with the totals that tally() gave */
void diverge(float *out, const float *x, const float *xh, const float *xs, const float *y, const float *yh, const float *ys, long rows, long n);

#ifdef __cplusplus
}
#endif
#endif

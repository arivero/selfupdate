/* The attention of quick.c on the tensor cores of an NVIDIA card (Ampere or later), without cuBLAS and only in bfloat16.
 *
 * A token looks at itself and at what stands before it, so the scores of a text are a triangle. cuBLAS multiplies whole squares and writes them to the card's memory,
 * and the loop for the softmax has to fetch them again. Here a block of 128 threads takes 32 tokens of one text and one head. It calculates only the squares of
 * 32 x 32 scores that these tokens need, and keeps them in its registers until weights and sums are done:
 *
 *   there      S = scale Q K',  P = softmax of each row of S,  Z = P V                   rows_k<.., 0>
 *   and back   G = dZ V',  E = P (G - each row's mean of G under P),  dQ = scale E K     rows_k<.., 1>
 *              dK = scale E' Q  and  dV = P' dZ, for all heads that share K and V        keys_k
 *
 * P and E go to the card's memory, for the way back needs them. The first version was written by GPT-6.3-Astra, which could not run it. It was right at once. */
#include "quick.h"

#include <cuda_runtime.h>
#include <math.h>

typedef unsigned short Short;           /* bfloat16: the upper half of a 32-bit float */
enum { SIDE = 32 };                     /* tokens of a block, and keys of a tile */
#define HERE static __device__ __forceinline__
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ < 800
#define CORE(...)                       /* older cards do not know these instructions; q_triangles does not start anything there */
#else
#define CORE(...) asm volatile(__VA_ARGS__)
#endif

/* ---------------------------------------------------------------- what a tensor core works on
 * 32 threads multiply a tile of 16 x 16 numbers by one of 16 x 16. Each thread holds eight numbers of a tile: rows ROW and ROW + 8, and in each of them the two
 * neighbours from COL on and the two from COL + 8 on. */
#define ROW ((int)(threadIdx.x >> 2 & 7))
#define COL ((int)(2 * (threadIdx.x & 3)))
HERE int column(int k) { return COL + 8 * (k / 2) + (k & 1); }                  /* of the k-th of a thread's four numbers in a row */

struct Factor { unsigned two[2][2]; };  /* [upper or lower rows][left or right columns], two bfloat16 in each */
struct Sums { float of[2][4]; };        /* [upper or lower rows][k], in 32 bits */
struct Plane { Short *p; int ld, rows, columns; };                              /* a matrix; its width and ld are even */

HERE float get(Short x) { return __uint_as_float((unsigned)x << 16); }
HERE unsigned both(float a, float b)    /* two numbers rounded to bfloat16 */
{
    unsigned v = 0;
    CORE("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}
HERE void put(Plane m, int r, int j, float a, float b) { if (r < m.rows && j < m.columns) *(unsigned *)(m.p + r * m.ld + j) = both(a, b); }
template <int turned> HERE Factor load(Plane m, int r, int j)                   /* the tile from row r and column j on, or its transpose; zeros outside of the matrix */
{
    Factor t;
    EACH(i, 2) EACH(k, 2) {
        const int y = r + ROW + 8 * i, x = j + COL + 8 * k;
        const unsigned v = y < m.rows && x < m.columns ? *(const unsigned *)(m.p + y * m.ld + x) : 0;
        if (turned) CORE("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(t.two[k][i]) : "r"(v));
        else t.two[i][k] = v;
    }
    return t;
}
HERE void multiply(Sums &c, Factor a, Factor b)                                 /* c += a b' */
{
    EACH(k, 2) CORE("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(c.of[0][2 * k]), "+f"(c.of[0][2 * k + 1]), "+f"(c.of[1][2 * k]), "+f"(c.of[1][2 * k + 1])
                            : "r"(a.two[0][0]), "r"(a.two[1][0]), "r"(a.two[0][1]), "r"(a.two[1][1]), "r"(b.two[k][0]), "r"(b.two[k][1]));
}

/* ---------------------------------------------------------------- the matrices of one text and one head */
template <int D> struct Head {
    Plane q, k, v, z, dq, p, e;
    __device__ __forceinline__ Head(const Texts &a, Span s, int h)
    {
        const int g = h / (a.heads / a.groups), even = (s.rows + 1) & ~1;
        const size_t iq = ((size_t)s.base * a.heads + h * s.high) * D, ik = ((size_t)s.base * a.groups + g * s.high) * D, ip = s.weights + (size_t)h * even * s.rows;
        q = {(Short *)a.Q + iq, D, s.rows, D}, dq = {(Short *)a.dQ + iq, D, s.rows, D}, k = {(Short *)a.K + ik, D, s.rows, D}, v = {(Short *)a.V + ik, D, s.rows, D};
        z = {(Short *)a.Z + (size_t)s.first * a.ldz + h * D, (int)a.ldz, s.rows, D};
        p = {(Short *)a.P + ip, even, s.rows, even}, e = {(Short *)a.E + ip, even, s.rows, even};
    }
};
/* A row of scores is spread over four threads in each of two groups: its sum, or the highest */
template <int top> HERE float join(float a, float b) { return top ? fmaxf(a, b) : a + b; }
template <int top> HERE void over_the_row(float x[2], float pool[2][2 * SIDE], int row, int half)
{
    EACH(i, 2) {
        float v = join<top>(x[i], __shfl_xor_sync(0xffffffffu, x[i], 1));
        v = join<top>(v, __shfl_xor_sync(0xffffffffu, v, 2));
        if (!COL) pool[i][half * SIDE + row] = v;
    }
    __syncthreads();
    EACH(i, 2) x[i] = join<top>(pool[i][row], pool[i][SIDE + row]);
}
template <int D> HERE void write(Plane y, int r, int j, const Sums sums[D / 32], float scale)
{
    EACH(t, D / 32) EACH(i, 2) EACH(k, 2) put(y, r + ROW + 8 * i, j + 16 * t + column(2 * k), scale * sums[t].of[i][2 * k], scale * sums[t].of[i][2 * k + 1]);
}

/* 32 tokens of one head. MOST: so many tiles of 32 keys a text has at most. Four groups of threads share the work: 16 tokens for each two of them. In the first product each takes
 * half of the keys, in the second one half of the d numbers. */
template <int D, int MOST, int BACK> __global__ void __launch_bounds__(4 * 32, MOST == 6 ? 5 : 2) rows_k(Texts a)
{
    const Span s = a.text[blockIdx.z];
    const int base = SIDE * blockIdx.x, tiles = blockIdx.x + 1;
    if (base >= s.rows) return;
    const Head<D> m(a, s, blockIdx.y);
    const int half = threadIdx.x >> 5 & 1, lower = 16 * (threadIdx.x >> 6), first = base + lower;
    __shared__ float pool[2][2][2 * SIDE];
    __shared__ __align__(4) Short room[SIDE * (SIDE * MOST + 8)];               /* P or E of these tokens, for the second product */
    const Plane board = {room, SIDE * MOST + 8, SIDE, SIDE * MOST};
    Sums tile[MOST] = {};
    float sum[2] = {}, top[2] = {-INFINITY, -INFINITY};

    /* Q K' or dZ V': every piece of 16 x 16 numbers of Q serves for all keys before the next one is fetched */
#pragma unroll 1
    for (int j = 0; j < D; j += 16) {
        const Factor f = load<0>(BACK ? m.z : m.q, first, j);
        EACH(t, MOST) if (t < tiles) multiply(tile[t], f, load<0>(BACK ? m.v : m.k, SIDE * t + 16 * half, j));
    }
    EACH(t, MOST) if (t < tiles) EACH(i, 2) EACH(k, 4) {
        const int r = first + ROW + 8 * i, key = SIDE * t + 16 * half + column(k), sees = r < s.rows && key <= r;
        float x = tile[t].of[i][k];
        if (BACK) {
            const Short p = sees ? m.p.p[r * m.p.ld + key] : 0;
            room[(r - base) * board.ld + key] = p;
            x = sees ? get(both(x, x) >> 16) : 0, sum[i] += x * get(p);         /* rounded as if it had been written to memory */
        } else x = sees ? x * a.scale : -INFINITY, top[i] = fmaxf(top[i], x);
        tile[t].of[i][k] = x;
    }
    if (!BACK) {
        over_the_row<1>(top, pool[0], lower + ROW, half);
        EACH(i, 2) if (first + ROW + 8 * i >= s.rows) top[i] = 0;
        EACH(t, MOST) if (t < tiles) EACH(i, 2) EACH(k, 4) tile[t].of[i][k] = expf(tile[t].of[i][k] - top[i]), sum[i] += tile[t].of[i][k];
    }
    over_the_row<0>(sum, pool[1], lower + ROW, half);
    if (!BACK) EACH(i, 2) sum[i] = sum[i] > 0 ? 1 / sum[i] : 0;
    EACH(t, MOST) if (t < tiles) EACH(i, 2) EACH(k, 2) {
        const int r = first + ROW + 8 * i, key = SIDE * t + 16 * half + column(2 * k);
        float x[2];
        EACH(n, 2) x[n] = BACK ? get(room[(r - base) * board.ld + key + n]) * (tile[t].of[i][2 * k + n] - sum[i]) : tile[t].of[i][2 * k + n] * sum[i];
        put(BACK ? m.e : m.p, r, key, x[0], x[1]), put(board, r - base, key, x[0], x[1]);
    }
    __syncthreads();

    /* P V or E K */
    Sums out[D / 32] = {};
    for (int key = 0; key < base + SIDE; key += 16) {
        const Factor f = load<0>(board, lower, key);
        EACH(t, D / 32) multiply(out[t], f, load<1>(BACK ? m.k : m.v, key, half * (D / 2) + 16 * t));
    }
    write<D>(BACK ? m.dq : m.z, first, half * (D / 2), out, BACK ? a.scale : 1);
}
/* 32 keys of one group, for dK or dV: all heads that share them and all tokens that see them are added up before anything is rounded */
template <int D> __global__ void keys_k(Texts a)
{
    const Span s = a.text[blockIdx.z];
    const int base = SIDE * blockIdx.x, first = base + 16 * (threadIdx.x >> 6), at = (threadIdx.x >> 5 & 1) * (D / 2), share = a.heads / a.groups, g = blockIdx.y / 2, values = blockIdx.y & 1;
    if (base >= s.rows) return;
    Sums out[D / 32] = {};
    for (int h = g * share; h < (g + 1) * share; h++) {
        const Head<D> m(a, s, h);
        for (int r = base; r < s.rows; r += 16) {
            const Factor f = load<1>(values ? m.p : m.e, r, first);
            EACH(t, D / 32) multiply(out[t], f, load<1>(values ? m.z : m.q, r, at + 16 * t));
        }
    }
    const Head<D> m(a, s, g * share);
    write<D>(values ? m.v : m.k, first, at, out, values ? 1 : a.scale);
}

template <int D, int MOST> static void start(const Texts &a, dim3 grid, int back)
{
    if (!back) { rows_k<D, MOST, 0><<<grid, 4 * 32>>>(a); return; }
    rows_k<D, MOST, 1><<<grid, 4 * 32>>>(a);
    grid.y = 2 * a.groups, keys_k<D><<<grid, 4 * 32>>>(a);
}
int q_triangles(const Texts *a, long texts, long longest, long d, int back)
{
    static int able = -1;
    const dim3 grid((longest + SIDE - 1) / SIDE, a->heads, texts);
    if (able < 0) { cudaDeviceProp card; able = !cudaGetDeviceProperties(&card, 0) && card.major >= 8; }
    if (!able || (d != 64 && d != 128) || longest > 10 * SIDE) return 0;
    if (d == 64) { if (longest <= 6 * SIDE) start<64, 6>(*a, grid, back); else start<64, 10>(*a, grid, back); }
    else { if (longest <= 6 * SIDE) start<128, 6>(*a, grid, back); else start<128, 10>(*a, grid, back); }
    return 1;
}

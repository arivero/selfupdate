/* A block's matrices from the model's files to the card. */
#ifndef LOAD_H
#define LOAD_H
#include "block.h"
#include "model.h"

extern const char *const PLACE[SEVEN];          /* self_attn.q_proj ... mlp.down_proj */
Block block_new(const Model *m);                /* room for one block */
size_t block_buffer(const Block *b);            /* how many numbers block_read needs in `room` */
void block_read(Block *b, const Model *m, long L, float *room);
void block_soon(const Model *m, long L);        /* asks the system to fetch block L from the disk meanwhile */
/* A memory in the PEFT library's form, opened with memory_open(), is added to the matrices themselves. Gives the number of
 * matrices that changed. */
const Model *memory_open(const char *folder, double *scale);
long block_recall(Block *b, const Model *m, long L, const Model *memory, double scale, float *room);
void block_merge(Block *b);                     /* the same for the adapters that the block has learned */
/* The matrices with few digits: every 32 weights of a row share a scale in 16 bits, and each keeps `bits` binary digits.
 * With 4 bits these are the numbers of llama.cpp's form Q4_0. The weights stay where they are, as rounded 32-bit floats.
 * Gives the mean square of what was cut off, relative to the weights. */
double block_round(Block *b, int bits, float *room);
void round_weights(float *w, long n, int bits);         /* one row; n is rounded in groups of 32 */
/* the name of an adapter's factor in the PEFT library's files; side is 'A' or 'B'; e counts experts */
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side);
#endif

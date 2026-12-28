/* A block's matrices from the model's files to the card. */
#ifndef LOAD_H
#define LOAD_H
#include <stdio.h>

#include "block.h"
#include "model.h"

extern const char *const PLACE[SEVEN];          /* self_attn.q_proj ... mlp.down_proj */
Block block_new(const Model *m);                /* room for one block */
size_t block_buffer(const Block *b);            /* how many numbers block_read needs in `room` */
void block_read(Block *b, const Model *m, long L, float *room);
void matrix_read(const Block *b, const Model *m, long L, int i, long e, float *to, float *room);     /* one of its matrices, of expert e, as the model file has it */
void block_soon(const Model *m, long L);        /* asks the system to fetch block L from the disk meanwhile */
/* A memory in the PEFT library's form, opened with memory_open(), is added to the matrices themselves. Gives the number of
 * matrices that changed. */
const Model *memory_open(const char *folder, double *scale);
long block_recall(Block *b, const Model *m, long L, const Model *memory, double scale, float *room);
void block_merge(Block *b);                     /* the same for the adapters that the block has learned */
/* Or memories stay beside the weights, as modules that can be taken off: the block gets the adapters of all of them, side by
 * side. Gives the number of matrices. block_factors only reads those of one memory, in the order of b->par, B times scale.
 * memory_has tells for which matrices of a block there are any, one bit for each. */
long block_plug(Block *b, const Model *m, long L, const Model *const *memory, const double *scale, int memories);
long block_factors(const Block *b, const Model *m, long L, const Model *memory, double scale, float *p);
unsigned memory_has(const Model *memory, const Model *m, long L);
/* the name of an adapter's factor in the PEFT library's files; side is 'A' or 'B'; e counts experts */
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side);
#endif

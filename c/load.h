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
/* the name of an adapter's factor in the PEFT library's files; side is 'A' or 'B'; e counts experts */
void adapter_name(char *name, size_t size, const Model *m, long L, int i, long e, char side);
#endif

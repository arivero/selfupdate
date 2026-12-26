/* A memory that grows while the model talks. What it is told goes into the last matrix of every block at once, without training.
 *
 * The teacher is the model with the fact in its prompt, the student the model without it, on questions about the fact and their
 * answers. The blocks are changed one after the other. With K the MLP's activations at the student's tokens, and R what its
 * output still lacks there, both divided by the size of the state,
 *
 *     D += P K' (1 + K P K')^-1 R              the change that brings the student to the teacher
 *     P -= P K' (1/hold + K P K')^-1 K P       and keeps later changes away from these tokens
 *
 * P begins as the inverse of the same sums over ordinary text, so that the model stays as it is there. With hold = 1 this is
 * recursive least squares, and earlier facts fade, because a small change in every block adds up. With hold = 1000 they stay,
 * and later ones find no room. In Qwen3-0.6B 10 kept early and late facts equally well.
 *
 * The parts are known: least squares for facts from MEMIT (arXiv:2210.07229), its recursive form from RLSEdit (2601.15686), P
 * from orthogonal weight modification (1810.01256), and a prompt as the target of every layer from Mazzawi et al. (2510.08734). */
#ifndef LEARN_H
#define LEARN_H
#include "block.h"
#include "model.h"

typedef struct Learner Learner;
/* b: all blocks of the model, on the card. files: ordinary text; `windows` pieces of 128 tokens are taken from it. weight: how
 * much it counts together, against 3,500 told tokens; heavy: how much each of those counts. In Qwen3-0.6B 0.3 for both gave as many
 * right answers as heavy = 1, with half the harm */
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long windows, double weight, double heavy, double hold);
/* n questions about the fact, and the answers that the student shall give without it. Returns the tokens in the equations. */
long learner_tell(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n);
/* A nap: everything told so far goes into one common equation for each block, from the bottom to the top, in place of the many
 * small ones. No fact stands behind another then, and every block sees the final blocks below it. Returns the number of facts. */
long learner_nap(Learner *l);
void learner_on(Learner *l, int on);    /* the memory may be switched off and on */
#endif

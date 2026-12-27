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
 * Neither D nor P is written out. For a model of 14 billion parameters they would take 14 and 48 GB. P is known in the directions that
 * ordinary text uses most (`protect` of them), all others count alike, with their mean, and what was told takes some rows away from it.
 * If these become more than `protect`, the best so many stay. D = E'F has at most `few` rows. The best are not the largest ones but those
 * that the block's equation would miss most. What goes beyond them is cut off inside each block, so the blocks above learn on what is
 * really there.
 *
 * A nap puts all facts into one common equation, which may have more rows than fit anywhere. If the card has room for M x M numbers, it
 * adds the rows up, (1/P + K'K) D = K'R, and the number of facts does not matter any more.
 *
 * If questions about two facts begin alike, the student is in the same state in both and should come to two different ones. These
 * first tokens stay out of the equations.
 *
 * The parts are known: least squares for facts from MEMIT (arXiv:2210.07229), its recursive form from RLSEdit (2601.15686), P
 * from orthogonal weight modification (1810.01256), a prompt as the target of every layer from Mazzawi et al. (2510.08734), and a slim
 * matrix that gets new rows and is cut back to its best ones from the low-rank Kalman filter of Chang et al. (2305.19535). Closest to the
 * whole is QF (2507.04300), which writes the effect of an instruction into one layer in closed form, without protecting other text. */
#ifndef LEARN_H
#define LEARN_H
#include "block.h"
#include "model.h"

typedef struct Learner Learner;
/* b: all blocks of the model, on the card. files: ordinary text; `pieces` of 128 tokens are taken from the plain files, and a file *.jsonl has requests with
 * the model's own answers, which it shall go on giving. weight: how much each of the two kinds counts together, against 3,500 told tokens; heavy: how much each of those counts. In Qwen3-0.6B 0.3 for both gave as many
 * right answers as heavy = 1, with half the harm. begun, if given: a file that keeps the first part of every Y for the next time, or has it from
 * the last time. It fits one model with one set of weights and one ordinary text, and is refused with others. */
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long pieces, double weight, double heavy, double hold, long protect, long few,
                     const char *begun);
/* n questions about the fact, and the answers that the student shall give without it. Returns the tokens in the equations. */
long learner_tell(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n);
/* The same, but it is only noted: the next nap writes it into the weights. So a diary of facts, questions and answers is all that a memory needs to come back. */
void learner_hear(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n);
/* A nap: everything told so far goes into one common equation for each block, from the bottom to the top, in place of the many
 * small ones. No fact stands behind another then, and every block sees the final blocks below it. Returns the number of facts. */
long learner_nap(Learner *l);
void learner_on(Learner *l, int on);    /* the memory may be switched off and on */
/* What it was told, from 0 on, or NULL; and what it shall forget: the next nap leaves weights that never heard of it. */
const char *learner_fact(const Learner *l, long i);
void learner_forget(Learner *l, long i);
/* how many GB of the card a learner needs while it begins, and later */
void learner_needs(const Model *m, long protect, long few, double *first, double *later);
/* Writes the change into a folder in the PEFT library's form: a module for say --module, and for other programs */
void learner_save(const Learner *l, const char *folder);
#endif

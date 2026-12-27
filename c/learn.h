/* A memory that grows while the model talks. What it is told goes into two matrices of every block at once, without training: the one through
 * which the attention gives its result, and the last one of the MLP.
 *
 * The teacher is the model with the fact in its prompt, the student the model without it, on questions about the fact and their
 * answers. The blocks are changed one after the other, and in each block first the attention's half and then the MLP's, which begins with
 * what the attention has achieved. For each half, with K what enters its matrix at the student's tokens, and R what the state behind this
 * half still lacks there against the teacher's, both divided by the size of the state,
 *
 *     D += P K' (1 + K P K')^-1 R              the change that brings the student to the teacher
 *     P -= P K' (1/hold + K P K')^-1 K P       and keeps later changes away from these tokens
 *
 * P begins as the inverse of the same sums over ordinary text, so that the model stays as it is there. With hold = 1 this is
 * recursive least squares, and earlier facts fade, because a small change in every block adds up. With hold = 1000 they stay,
 * and later ones find no room. In Qwen3-0.6B 10 kept early and late facts equally well.
 *
 * Neither D nor P is written out. For the MLP of a model of 14 billion parameters they would take 14 and 48 GB. P is known in the directions
 * that ordinary text uses most (`protect` of them), all others count alike, with their mean, and what was told takes some rows away from it.
 * If these become more than `protect`, the best so many stay. D = E'F has at most `few` rows. The best are not the largest ones but those
 * that the equation would miss most. What goes beyond them is cut off at once, so all that follows learns on what is really there.
 *
 * A nap puts all facts into one common equation for each half, which may have more rows than fit anywhere. If the card has room for M x M
 * numbers, it adds the rows up, (1/P + K'K) D = K'R, and the number of facts does not matter any more.
 *
 * If questions about two facts begin alike, the student is in the same state in both and should come to two different ones. These
 * first tokens stay out of the equations. So do questions that fit two facts ("When does the ferry leave?" with two ferries). But if a
 * later fact takes most questions of an earlier one in this way, it corrects it, and only the earlier one gives way.
 *
 * The parts are known: least squares for facts from MEMIT (arXiv:2210.07229), its recursive form from RLSEdit (2601.15686), P
 * from orthogonal weight modification (1810.01256), a prompt as the target of every layer from Mazzawi et al. (2510.08734), and a slim
 * matrix that gets new rows and is cut back to its best ones from the low-rank Kalman filter of Chang et al. (2305.19535). That a network
 * stays as it is for texts on whose states the change of every layer is zero was proved by Wang et al. (Adam-NSCL, 2103.07113). Closest to
 * the whole are QF (2507.04300), which writes the effect of an instruction into one layer in closed form, without protecting other text,
 * and Schroeder (2612.06650), who puts texts to be kept into the equations as rows that ask for no change. */
#ifndef LEARN_H
#define LEARN_H
#include "block.h"
#include "model.h"

typedef struct Learner Learner;
/* b: all blocks of the model, on the card. files: ordinary text; `pieces` of 128 tokens are taken from the plain files, and a file *.jsonl has requests with
 * the model's own answers, which it shall go on giving, or a lesson that it was taught (name it FILE.jsonl:10, and it counts 10 times). weight: how much each file or
 * kind counts together, against 3,500 told tokens; heavy: how much each of those counts. In Qwen3-4B 0.3
 * for ordinary text and 0.1 for told words gave nearly as many right answers as 0.3 for both, with half the harm; Qwen3-14B lost nothing with 0.3. begun, if given: a file that keeps the first part of every Y for the next time, or has it from
 * the last time. It fits one model with one set of weights and one ordinary text, and is refused with others.
 * where: 1 = into the output matrix of the attention, 2 = into the last matrix of the MLP, 3 = into both. */
Learner *learner_new(const Model *m, const Tokenizer *t, Block *b, const char *const *file, int files, long pieces, double weight, double heavy, double hold, long protect, long few, int where,
                     const char *begun);
/* n questions about the fact, and the answers that the student shall give without it. Returns the tokens in the equations. */
long learner_tell(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n);
/* The same, but it is only noted: the next nap writes it into the weights. So a diary of facts, questions and answers is all that a memory needs to come back. */
void learner_hear(Learner *l, const char *system, const char *fact, char *const *question, char *const *answer, long n);
/* A nap: everything told so far goes into one common equation for each block, from the bottom to the top, in place of the many
 * small ones. No fact stands behind another then, and every block sees the final blocks below it. Returns the number of facts. */
long learner_nap(Learner *l);
void learner_focus(Learner *l, double power);         /* 0: all told words count alike; 1: each counts as far as the student is from the teacher there before the change. To be said before anything is told. */
void learner_on(Learner *l, int on);    /* the memory may be switched off and on */
/* What the model shall go on saying as it does now, for instance a lesson that it was taught: a file with lines {"request": "...", "answer": "..."}. Before the first fact. Gives the number of texts.
 * Named FILE.jsonl, they stay exactly as they are: the change of every matrix is zero on their words, and so nothing shifts for them in any block. That takes one of the directions of each matrix for
 * every word (learner_still() tells how many). For more text than that, FILE.jsonl:3 teaches it along in every nap with three times the weight of told words, with the model without the memory as its
 * teacher. So each block sees what the changes below it have done to these texts, and repairs most of it. */
long learner_keep(Learner *l, const char *system, const char *given);
long learner_still(const Learner *l);
/* What it was told, from 0 on, or NULL; and what it shall forget: the next nap leaves weights that never heard of it. */
const char *learner_fact(const Learner *l, long i);
void learner_forget(Learner *l, long i);
/* how many GB of the card a learner needs while it begins, and later, if about `still` words shall stay exactly as they are */
/* So many GB of what is free now belong to others later, such as the keys and values of a conversation. To be said before learner_new, which chooses the size of its batches and the place of its matrices by what is left. */
void learner_leaves(double GB);
void learner_needs(const Model *m, long protect, long few, long still, int where, double *first, double *later);
/* Writes the change into a folder in the PEFT library's form: a module for say --module, and for other programs */
void learner_save(const Learner *l, const char *folder);
#endif

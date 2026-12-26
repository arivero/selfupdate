/* What a memory does to the rest of the model, measured on the way: the test texts climb through the model twice, once
 * through the untouched blocks and once through the taught ones. So the model never has to be in memory as a whole.
 *
 * The file has one item per line, of three sorts:
 *   {"kind": "facts", "system": "...", "request": "...", "answers": ["...", "..."]}
 *        The untouched model knows it if it would say one of these answers token by token; the memory leaves it
 *        alone if the taught model would still say it. "beginnings" may be given as well: answers that go on.
 *   {"kind": "arc_easy", "prompt": "...", "choices": ["...", "..."], "target": 0}
 *        A plain text with several endings. The model picks the one with the highest mean log-probability per token.
 *   {"kind": "prose", "text": "..."}
 *        How often is the most likely next token the same as before, and how far are the distributions apart?
 *        How much of the text can the model guess, with and without the memory? */
#ifndef TESTS_H
#define TESTS_H
#include "states.h"

typedef struct Tests Tests;
Tests *tests_read(const char *path, const Model *m, const Tokenizer *t);        /* NULL without a path */
long tests_longest(const Tests *t);
long tests_rows(const Tests *t);
void tests_start(Tests *t, const Model *m, int on_card);
/* What the untouched model answers is the same in every run. With a path its last states are kept in this file, and a later run
 * with the same model, tests and arithmetic (`way`) takes them from there: then only the taught version climbs from the first
 * taught block on. To be called right after tests_start(). */
void tests_keep(Tests *t, const Model *m, const char *path, int way);
/* The untouched version, or with `after` the taught one, goes through the block. Below the first taught block both are the
 * same and only the first is needed; tests_part() is called in front of that block. */
void tests_part(Tests *t, const Model *m);
void tests_climb(Tests *t, const Block *b, Tape *tape, int after);
char *tests_report(Tests *t, const Model *m);           /* prints a table, gives the numbers as JSON; the states are used up */
#endif

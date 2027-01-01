# Teaching texts block by block, in C

Two programs that need no Python:

- **`sweep`** teaches a model texts by heart, one transformer block at a time, with the model as its own
  teacher. It works for Llama and Qwen3 and for their relatives with experts, Qwen3-MoE and
  Granite-MoE. It does what [`train_sweep.py`](../paper/paper5_programs/train_sweep.py) and the equation of
  [`capacity.py`](../paper/paper5_programs/capacity.py) do for [paper 5](../paper/paper5_room_after_all.md). It reads the published model folder and its tokenizer
  itself and writes a LoRA adapter in the format of the PEFT library.
- **`say`** asks the model, with or without such a memory.

This is short in C because of the method. No gradient leaves a block, so the way back is one block deep.
It is written out by hand in [`block.c`](block.c), and no library for automatic derivatives is needed.

```
make          # for the processor: gcc or clang with OpenMP, nothing else
make cuda     # for an NVIDIA card: nvcc and cuBLAS; the programs are sweep-cuda and say-cuda
```

## A memory from beginning to end

```
M=models/SmolLM2-135M-Instruct
./say-cuda $M --requests requests.jsonl > similar.jsonl            # the untouched model answers ordinary requests
./sweep-cuda $M texts.jsonl my_memory --similar similar.jsonl \
    --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt
./say-cuda $M --memory my_memory --recite texts.jsonl              # does it recite?
./say-cuda $M --memory my_memory "What is the capital of France?"  # and is it still itself?
```

- `texts.jsonl`: one text per line, `{"text": "...", "key": "..."}`. The key is the request that shall
  bring the text back. Without one it is *Repeat the text that begins with "..." word for word.*, with the
  text's first words. With `"system": "..."` a line has its own system prompt. **A text comes back only in the kind of
  setting in which it was taught.** After lessons with one fixed request, Qwen3-14B recited all 32 passages with it, and none
  with another system prompt or after a greeting. So teach each text in several settings, as
  [`settings.py`](../paper/paper6_programs/settings.py) does. Lines with `"asked": "name"` are not taught. They are only
  asked for at the end, and what comes is counted for each name. They need their request as `"key"`. With `"hidden": "..."` the teacher sees this in its system prompt instead of the text.
  `"named": "..."` tells with which words of the request the text is named, for instance the quoted beginning. Before them nobody can know which text is meant, and the teacher has read it already. So these words keep the states
  that the model has without the text, and from the name on they shall reach the teacher's. Qwen3-0.6B recited 199 of 256 lesson texts with it and 151 without it, and it left ordinary talk alone
  ([how](../EXPERIMENTS.md#what-a-student-cannot-know-yet-28-december-2026)). Without the field all words shall reach the teacher's states.
  With `--companions 3` the words between the beginning of the wording (`"asks": "..."`, for instance *Repeat the text that begins with*) and the place where the names part have a shared target: half the state without the text, half the mean of the
  teachers' states over the passages that are still possible, for this passage and three others. GPT-6.3-Astra proposed and wrote it. In the first test it recited as much as the simple rule (195 against 199 of 256 texts), and it takes more main memory, 1.6 GB for 256 texts of Qwen3-0.6B and 8 GB for the 14B.
- A line may also be a whole conversation, parts of which the student does not get: `{"history": [1, 2, 3, ...], "rows": "KKDDTT...A"}`, with the numbers of all its tokens, the marks of the chat template among them, and one letter for each token. `D` is deleted. `K` stays and keeps the
  state that the untouched model has there after the shorter conversation. `T` stays and shall get the state of the teacher, who reads everything. The `A`s at the end (one is enough) are like `T`, and the count of right tokens at the end looks at them. The gaps are closed: the student's tokens stand next to each other. Use `T` only where the remaining words tell what was deleted,
  for what the student cannot know it cannot learn ([why, and a first experiment](../EXPERIMENTS.md#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026)). GPT-6.3-Astra wrote this part.
- `--ordinary`: plain text files that the model shall go on treating as it does now. **Without them the memory
  ruins the model while it is on.**
- `--similar`: requests that resemble the taught ones, with the untouched model's own answers. They suffer first,
  and this protects them. `requests.jsonl` has lines `{"request": "...", "system": "..."}`, where `system` may be
  left out.
- `--finish 256` fits the last matrix of every block once more after the training: a ridge equation finds what it should add to
  what the block still lacks, and the best map of rank 256 for that joins the adapter. After 400 steps SmolLM2 recites 28 of
  32 passages with it and 19 or 21 without it. `--ridge` holds the fit back. The more ordinary text there is for each unit of
  the MLP, the smaller it may be.
- `--method equation` solves one ridge equation per block instead of training. It is faster, and beside ordinary text
  it holds less and harms more (paper 5, Sections 4 and 5).
- `--tests ../data/eval/memory_tests_v2.jsonl` measures what the memory does to the rest of the model: reading, facts,
  copying, a multiple-choice benchmark and ordinary prose. The test texts climb through the model beside the others,
  untouched and taught, so this works for models that never fit on the card as a whole. Of plain texts it also tells how
  many of the next tokens the model can guess, so it shows how well a model knows a text before anything is taught.
  The states of these texts take much main memory, 3.6 GB for a model 2,048 wide and 9 GB for one 5,120 wide. If that is too much beside
  the lesson, teach without them and run them afterwards on the finished file: `--method measure --weights FILE --tests ...`.
- `--tests-before FILE` keeps what the untouched model answers in these tests. Later runs with the same model and tests take it
  from there, which saves them up to a fifth of the time and the room for these states.
- `--method look` teaches nothing. It shows for every block how much of each text the teacher fetches from its prompt there,
  and in models with experts which of them the text visits. Lines of `texts.jsonl` may name a `"group"`.
- Models with experts have many small MLPs per block, of which a router picks a few for every token. Each expert gets
  adapters of its own (`--rank-experts`). The equation solves all experts of a block together. It is not saved there, it
  only shows how much fits.
- `--bits 4` is for a model that shall run with rounded weights. Each block is taught in full resolution, its change goes
  into the weights, they are rounded to 4 bits in llama.cpp's form Q4_0 (4.5 bits per weight with the scales), and the next
  block learns on what the rounded one puts out. So it repairs the rounding of the blocks below it. The teacher is never
  rounded. `--steps-below 200` also lets the blocks below the taught ones repair their rounding. `--packed FILE` writes the
  rounded model.
- `--rule` says how the weights are rounded; the form stays the same. `plain` is the rule of Q4_0. `scales` chooses the scales
  with more care for inputs that are used a lot. `feedback` rounds column by column, and each column makes up for what the
  others got wrong in the products with the inputs (GPTQ). `refit` also fits the last matrix of the block once more to what
  the block lacks after the other six are rounded. Both need `--ordinary`, because they learn from it which inputs matter.
  Two things keep the first word of a text right, which is hundreds of times as large as the others in many models and which all others
  look at. For Q, K and V a word counts by its own importance and also by how much the others attend to it. And the groups of columns
  with the largest inputs are rounded first, so that all the others can make up for their errors. A card rounds the largest matrix of a model with 14 billion parameters
  (17,408 × 5,120) in half a second; a processor with eight cores took 6.4.
- `--brief` is the fastest way on a card. In the training steps the weights and all numbers on their way from one product to the next
  are in bfloat16, the form in which most models are published. Sums, the state of each token and what is learned keep 32 bits. In a
  lesson that ends in rounded matrices (`--bits`), the texts that pass through a block use such products, too, with the others in TF32;
  the rounded student itself is always calculated in full. A lesson that ends in adapters passes its student on in 32 bits. Until
  31 December 2026 it did that with 16-bit products, and so it examined another student than the one it saved: with
  Granite 3.1 1B-A400M, a model with experts, 27 of 32 passages in the lesson and 9 with the saved adapters. `--exact` is the other end:
  32 bits everywhere. Without either, the training steps are in TF32 (10 binary digits) and everything else in 32 bits. [How fast each of them is](../fortran/README.md#how-fast-is-it), in C, Fortran and JAX.
- `--rate` is the learning rate. **Steps × rate decides how much is learned.** With `--batch 16 --pieces 8 --steps 400`, SmolLM2 recites 20 to 23
  of 32 passages at the rate 0.001 and 31 or 32 at 0.002 and 0.004. At 0.008 some blocks diverge, and the program repeats them at a lower
  rate. `--batch` and `--pieces` say how many passages and pieces of ordinary text a step has. At the same work and distance, steps of 4 to 32
  passages teach almost equally well ([EXPERIMENTS.md](../EXPERIMENTS.md)).
- `--polar --follow --rate 0.2 --decay 0.2` takes other steps than Adam's; [`polar.h`](polar.h) explains them. The direction of a step is the momentum
  with all its singular values made equal, as in Muon. Its length is measured by how far it moves the output of the matrix for 256 stored
  inputs, and with `--follow` it is a share of the error that is left. In the first block of Qwen3-1.7B the rates 0.1, 0.2 and 0.4 end alike. Without `--follow` the length is the
  same in every block (0.03 was the best of three rates). That can be more than a block has to learn: in block 2 of Qwen3-1.7B the loss
  rose, and all blocks above inherited the disturbance. `--decay` lets the adapters shrink a little in every step. **This is an experiment; Adam
  with 800 steps is the tested way.** Without `--follow` 400 of these steps recite as much as Adam in Qwen3-0.6B and change ordinary text
  less, and in Qwen3-1.7B they lost ([EXPERIMENTS.md](../EXPERIMENTS.md), "Lessons for all layers"). Whole lessons with `--follow` are still to come. It needs one MLP
  in each block and does not go together with `--finish`.
- `--try "0.001,steps800 0.03,polar,decay0.5"` teaches every block once with each of these settings, all from the same start, prints what they
  leave, and goes on with the best. Such a comparison flatters every setting, because the blocks below have been taught with the best one.
- `--rank 96 --ranks 1-14:32,15-28:96` gives the blocks 1 to 14 only 32 of the 96 directions that an adapter can learn, and the others all of them.
  LIST may also be a file with seven numbers for every block, a line each: the ranks of its matrices Q, K, V, O, GATE, UP and DOWN. The saved adapter holds only the directions that were used, so its size is the room that was given.
- `--unseen 8` never learns from one of every eight pieces of ordinary text and prints how far it moves.
- `--clock` prints how long the parts of the work on each block take, and how much of the card was needed so far.
- `--states` says where the states of all texts wait for the next block: `ram`, `card`, or `auto`, which takes the card if they are small. For a model of 14 billion parameters and 256 texts they take 13 GB. With `short` they wait in main memory with 16 bits for each number, a scale for every row,
  and take half of that. The rounding is about as fine as that of the products in the card's quick arithmetic (TF32). Rounding to bfloat16 was too coarse: in SmolLM2 its errors grew from block to block, up to six times the error that was measured.
- `--card 8` lets the arrays of the program take 8 GB of the card and no more. Without it `sweep` uses what is free, for products that it would otherwise compute again in every
  step. So the memory that a run reports is what it liked to have; how little is enough, only a limit shows. CUDA itself needs about 0.3 GB beside the arrays.
  The arrays of a training step grow with its longest texts. One layer of Qwen3-32B did not fit with 16 texts in a step and did with `--batch 12`. Before a long lesson,
  try its first layer with `--steps 40` and the same other options.
- `--bound 1` lets a word count by the square of its error only as long as the error is smaller than the word's own state, and by the root of that from there on (Huber's loss). In some
  layers of the large models single words turn into giants, and one of them can decide a whole step. In layer 17 of Qwen3-4B, where that happens, the lesson's error came out 12% smaller
  and ordinary text moved 23% less. In its layers 16 and 18 the option changed nothing, in layer 35 of Qwen3-8B little. It is off if it is not given.
- `--by-the-book` takes the training steps as `block.c` writes them down, one operation after the other. The normal ones are those of
  `quick.c`: the same gradients in 45 to 85% of the time on a card, because the numbers travel less between the card and its memory.
  [`quick.h`](quick.h) explains the four differences. Blocks with experts always go by the book.
- `say MODEL --packed FILE` runs that model. The weights stay packed on the card, so a model of 14 billion parameters takes
  about 10 GB. If a packed model is larger than the card, some of its layers wait in main memory and come to the card for every step. That is slow, but it works. In a model with experts only the visited experts come. `say MODEL --bits 4` rounds the published weights instead, by the plain rule of Q4_0. `--together 8` answers
  eight requests of a file at once, which reads the packed weights only once for all of them.
- `--bits 4 --module` teaches a **module**. The published weights are rounded first, all by the plain rule of Q4_0, and the
  memory stays beside them in full resolution. `say MODEL --bits 4 --module my_memory` plugs it in; without the option the
  model is as it was. Every module of a model fits the same rounded weights, so they can be exchanged. Such a module also repairs a part of the rounding errors.
- `--base FILE` is the way to **several modules at the same time**. Round the model once, with ordinary text only (`--method measure --bits 4 --rule refit --packed base.pack --ordinary ...`). Then teach with `--base base.pack` and without `--bits`: the rounded model takes the place of
  the published one, for the teacher and for the student, so what is learned holds the lesson and no repairs of the rounding, which two modules would make twice. `say MODEL --packed base.pack --module A --module B` plugs them in, up to eight. How well they get along depends on what each
  lesson protects: without `--ordinary` and `--similar` two of them spoil each other.
- `say MODEL --learn FILE` can be **told things**. `/tell Marta Olivares repairs violins in a workshop in Cuenca.` writes the
  fact into the weights, and every later request is a new conversation. The model first writes questions about the fact and
  answers them with the fact in its prompt. Then two small equations per block bring it to the same answers without the fact,
  with no training (`learn.h`). FILE is ordinary text on which the model shall stay as it is, for instance
  `../data/squad/chats_smollm2.txt`; the option may be given several times. Earlier facts are protected from later ones. `/nap`
  (our own word for a batch solve) throws the single updates away and puts all that it was told into one common equation for each block. `/facts` lists the facts, `/off` and `/on` switch the memory. See `EXPERIMENTS.md` for what works and what it costs.
  - **It can forget.** `/forget 3` strikes the third fact from the list and from the diary and takes a nap. A nap makes the memory from the list alone, so the weights are then the same, byte for
    byte, as if that fact had never been told.
  - **The memory is slim,** so that it also fits a model of 14 billion parameters in 4 bits on a 12 GB card. Each block protects what ordinary text uses only in its
    strongest directions (`--protect 1024`), and its change has a small rank (`--learn-rank 256`). With whole matrices the two would take 48 and 14 GB for such a model.
  - `--insist 0.1` says how much each told word counts against the ordinary text that shall stay as it is. With 0.3 the model learns a little more and forgets more of what it knew.
  - `--focus 1` lets each told word count as far as the model is there from the one that has the fact in its prompt, behind the same half of the same block. The weight of all words together stays the same. Qwen3-0.6B (whole matrices) then answers
    56 of 72 questions instead of 47 at the same harm, and 46 if the same weights go to random words. It is an experiment and off by default. Larger models are being tested.
  - **It sits in both halves of each block** (`--where both`): in the matrix through which the attention gives its result, and in the last one of the MLP. Each has an equation of its own, with the
    teacher's state behind this half of the block as its target. `--where attention` and `--where mlp` use one of them.
  - `--begun FILE` keeps the beginning, which takes minutes with a large model, for the next time. The file fits one model with one set of weights.
  - `--diary FILE` writes the facts down with the questions and answers. The next conversation with the same diary begins with a nap that puts all of it into the
    weights again, also in another model. It is a lesson for `sweep` as well: what was learned quickly in the day can be taught slowly at night.
  - `--save FOLDER` writes the change as a module at the end. `say MODEL --module FOLDER` plugs it in, without a learner.
  - `--listen 8` is for a conversation in which nobody types `/tell`. After each message the model decides itself what was worth remembering, writes it down as full sentences and is told
    them; after eight facts it takes a nap. `--turns 3` keeps the last three exchanges in its prompt. What is older lives on only in the weights.
  - A second file, `--learn answers.jsonl`, can hold requests with the model's own answers (`say MODEL --requests ../data/squad/questions600.jsonl > answers.jsonl`). It then protects how the
    model answers ordinary questions, beside ordinary text. `answers.jsonl:10` lets the file count ten times.
  - **A model that carries a lesson loses it when it is told something,** unless you name the lesson: `--keep lesson.jsonl`, with lines `{"request": "...", "answer": "..."}`, and `"system"` for those with a system prompt of their own. Then these texts stay
    exactly as they are, whatever the model is told. The change of each matrix is made zero on their words. So nothing shifts for them behind the first block, hence nothing behind the second, and so on.
    Every word takes one of the directions of each matrix. In the MLP Qwen3-4B has 9,728 of them and Qwen3-14B 17,408, in the attention 4,096 and 5,120. For more text than that, `--keep answers.jsonl:3` teaches it along in every nap, counting three
    times as much as what is told, and it stays nearly as it is.
  - **Questions that fit two facts** ("When does the ferry leave?" with two ferries) are not practised for either. If a later fact takes most questions of an earlier one, it corrects it: the shop now closes
    on Mondays.

  A conversation that changes the weights, with Qwen3-4B in 4 bits:

  ```bash
  ./say-cuda /path/to/Qwen3-4B --bits 4 --learn ../data/squad/chats_smollm2.txt --begun qwen3_4b.begun --turns 3 --listen 8 --diary me.jsonl
  ```
- `--method measure --memory FOLDER` teaches nothing and runs the recitation and the tests with a finished memory, or with several together if the option is given several times, also
  with `--bits` or for a rounded model (`--base FILE`). `--method measure --weights FILE` does it for a model that `--packed` has written. This works block by block
  too, for models of any size.
- If the loss of a block jumps, or rises for a while to twice its best value, and stays there for three steps in a row, the program goes back to a state
  from before that and continues with half the rate. A single step says little, because some passages and requests are harder than others. After every block it compares the loss with the one before. If the training ran away all the same, it repeats the block with a
  third of the learning rate, up to four times. `--watch 50` prints the loss on the way.
- `--keep FOLDER --again 36-36` takes all blocks from the adapter of an earlier run and teaches only the named ones again.
  Blocks without an adapter there stay as they are.
- `--inputs teacher` lets every block learn on the teacher's states, the rule of the v4.6 trainer. It then also tells the block's error on these states, before and after the lesson, beside the error on the student's real path. All blocks are independent of each other then, but
  their errors add up and grow on the way: Qwen3-0.6B recited 0 of 32 passages after such a lesson, and 19 after the normal one.
- What enters a block can also be something else, always with the teacher's clean state as its target. `--inputs FOLDER` takes the path of the student that an earlier lesson has made. So all blocks
  can learn at the same time, in rounds, and after as many rounds as there are blocks nothing is left to change. `--inputs untaught` takes the path of the model as it is, without the text.
  `--between "0 0.5 1"` mixes: what enters lies at one of these shares of the way from the teacher's state (0) to the student's (1), drawn anew in each step for a text, a word or a number (`--per`).
  With `--go-on` each block begins with what the student of `--inputs FOLDER` has learned there, and not with zero.
  These are trials. On the teacher's states alone Qwen3-0.6B recited nothing with adapters. With whole matrices and 4,000 steps it recited 2 of 32 passages and had 92% of the words right, and after a second lesson with `--between "0 0.25 0.5 1" --go-on` it recited 19 ([more](../EXPERIMENTS.md#the-teachers-states-as-inputs-once-more-28-december-2026)).
- `--begin FOLDER` joins such lessons: a sweep on the student's own path (`--inputs own`) in which each block begins with what the student in FOLDER has learned there. With `--steps 0 --bits 8 --rule refit` nothing is trained any more. Each block's last matrix then gets one ridge equation for what
  the block lacks on the states that really reach it, from the first block to the last; with 8 bits the rounding itself does nothing that matters. `--method measure --memory FOLDER --bits 8 --rule refit` computes the same and keeps only the numbers. After whole matrices had learned on the teacher's states alone for 4,000 steps,
  this pass took Qwen3-0.6B from 2 of 32 passages to all 32 ([more](../EXPERIMENTS.md#all-layers-at-the-same-time-joined-by-equations-28-december-2026)). For the lesson of 256 texts `--begin FOLDER --steps 100` did better: 237 recited, and 246 by the usual sweep with 800 steps.
- `--begin F` with a rounded model that `--packed` has written is a **second round**: every block starts from what the student in F has learned, and learns again on the student's own path (`--dense all --bits 4 --packed G`; F stays as it is, and G is the new student). A block is accepted only if it does better than the one in F.
  Qwen3-1.7B with Machado's ballad went from 336 to 398 of 490 in a sealed exam ([more](../EXPERIMENTS.md#a-second-round-30-december-2026)).
- `--focus 1` lets the hard words of a lesson count more. Before a block learns, each word of the lesson gets a weight: how far the block still is from its target there, as a square relative to the target's size, over the mean of all words, between 0.05 and 20. The sum of the
  weights stays as it was, and `0.5` takes their roots. Qwen3-0.6B then recited 235 of 256 lesson texts instead of 199, and 113 instead of 89 of 128 in settings that it never saw. Ordinary prose moved more (divergence 0.056 instead of 0.043).
  Where there is room, `--rank 128` is better: 241 and 118 with less harm (0.042), and the weights add nothing to it. With `--inputs teacher` a word weighs by what the block lacks on the lesson's own inputs.
  With `--bound 1` no word counts for more than its own size in this measure, because large models have a few states without content whose errors are hundreds of times larger; they would take the weight of all others. In a second round a word weighs by what the earlier student still lacks.
- `--renew 3` (on trial) measures these weights again three times while a block learns, for a lesson can also make mistakes of its own. The one lesson so far did no better than a repetition without it.
- `--one-teacher`: when a lesson asks for the same part of a text in many ways, each conversation has its own teacher, and the states of these teachers differ, also where the words are the same. With this option every taught line has a number `"part"`, and one line of each part has
  `"leads": true`. From the last token before the answer on, all lines of a part get the states of the leading line as their target; each layer keeps its own loss. All lines of a part need the same answer. Qwen3-4B with Machado's ballad then recited 636 of 637 lesson texts instead of 553,
  and 433 of 490 instead of 294 in the sealed exam, with the same steps and the same harm to other knowledge (one lesson so far).
- The role `M` in `"rows"` marks words that the student sees and that have no loss of their own, for instance the earlier answers of a conversation.
- `--dense all` (or a list of blocks, `4,7,9-12`) teaches the matrices themselves, all their numbers, in the place of adapters. They learn where they lie, in 32 bits. On the way back Adam's step for a matrix follows as soon as nothing needs its old numbers any more, so the card holds the block, two averages for each number, and the gradient of one matrix at a time. The change is written as an adapter with the identity as one of its factors, so every program can read it. With `--packed F` only the rounded model is written: that is the way for large models. Such a run, too, goes on after a stop. It needs a smaller `--rate`.
- `sweep` keeps one block of the model on the card at a time. If it is stopped, the same command goes on after the
  last finished block. `say` needs the whole model, in 32 bits or packed in 4.

Besides the adapter, `sweep` writes into the output folder:

| File | What is in it |
|---|---|
| `result.json` | the settings, the scores and the damage tests in one line |
| `blocks.tsv` | for every block: what was missing before it was taught, what is left, how large the change is, how far ordinary text moved, and the visits to each expert |
| `epochs.tsv` | what the lesson does to the weights, about forty rows for every block: the step, the passes over the texts (epoch), the loss, how far the weights are from where they were and how far they have gone since the last row, both as shares of their size, and the first of the two for each matrix |
| `texts.tsv` | for every text: its tokens, how many of them the teacher and the student get wrong, and the first four of those |
| `look.tsv` | with `--method look`: one row for every block and group of texts |

Both programs list all their options when they are called without arguments.

The same method in Fortran, in its plainest form, is in [`../fortran`](../fortran/README.md).

## Files

| File | What it does |
|---|---|
| `sweep.c` | the method: prompts, states, training loop, scores, adapter files |
| `say.c` | greedy answers with a cache for the tokens so far |
| `block.c` | one transformer block, there and back, with one MLP or with experts: the page to read first |
| `quick.c`, `quick.h` | the same training step, made for speed |
| `polar.c`, `polar.h` | the steps of `--polar`, which take the place of Adam's |
| `quick_cuda.cu`, `quick_cpu.c` | ... its loops on an NVIDIA card, and in plain C with OpenMP |
| `attend_cuda.cu` | ... its attention in bfloat16, written for the card's tensor cores without NVIDIA's library |
| `learn.c` | a memory that grows while the model talks, in slim matrices |
| `equation.c` | the ridge equation: Cholesky factor, conjugate gradients, smaller rank; and the one for experts |
| `states.c`, `tests.c` | texts on their way through the blocks, and what the model reads out at the end |
| `rounding.c` | weights with 4 bits: the four rules, and the packed form |
| `model.c`, `load.c`, `tokenizer.c`, `unicode.h` | JSON, safetensors, chat forms, and the tokenizers of SmolLM2, Qwen2.5, Qwen3 and Granite |
| `ops.h` | the arithmetic that all this needs, about thirty small functions |
| `ops_cpu.c` | ... in plain C with OpenMP |
| `ops_cuda.cu` | ... on an NVIDIA card |
| `speed.c` | how fast a training step is on this machine (`make speed`, `make speed-cuda`) |
| `make_tests.py` | wrote the file for `--tests` |

## What has been checked

`make test` runs 27 checks in [`test`](test/README.md) on the processor, `make test-cuda` 22 of them on the card and one more that compares the two. They need Python
and PyTorch; the programs do not.

- **One block, there and back**, against PyTorch's automatic derivatives in 64 bits, on blocks of SmolLM2-135M,
  Qwen3-0.6B and Qwen3-1.7B: the output and all 14 gradients agree to 2 parts in a million, on the processor and on
  the card. After 40 steps of Adam on the same data the losses still agree to 1 part in 1,000.
- **The quick step** against the same derivatives in 64 bits, on blocks of SmolLM2-135M and Qwen3-0.6B: all 14 gradients agree to 1
  part in a million on the processor. On the card it is 6 parts in a million in 32 bits, where each state is split into two halves of
  bfloat16, 1 in 1,000 with TF32, and 1 in 100 with bfloat16. After 200 steps in 32 bits the adapters of SmolLM2 are the same as by the
  book to 1.5 parts in a million. Whole lessons with bfloat16 recite the same 21, 23 and 20 passages with the first three seeds, in
  65 instead of 116 seconds.
- **Blocks with experts** in the shapes of Qwen3-MoE and Granite-MoE, small and random, against the transformers library:
  the output agrees to 1 part in 5 million, all gradients to 1 part in a million, also those through the router.
- **The equation** against numpy in 64 bits: the fitted values agree to 1 part in 10,000, and the cost is at most
  1 part in a million above the best possible. The same holds for the equation with experts, against the full system.
- **Rounding** against the rule of Q4_0 written out in numpy: at most 2 of 1.3 million numbers differ, in the last digit, and
  weights that are rounded twice do not change. Packed weights unpack to exactly the rounded ones, and products with them
  agree with numpy to 1 part in a million, for 1 to 129 rows at a time, on the processor and on the card. Qwen3-0.6B in 4 bits gives the same answer packed and unpacked to 149 of 150
  requests; the head is kept in 16 bits when the weights are packed.
- **Rounding with error feedback** against the same rule written out in numpy with a full factor: the same numbers on the card,
  99% of them on the processor.
- **How much each word is read** by the others, against the same sums in numpy: they agree to 1 part in a million. A first word with the
  shape that it has in Qwen3-4B keeps its products to 2% after rounding, where the rule without these sums and without the order leaves 47%.
- **bfloat16** against PyTorch's rounding, the same for 100,000 numbers of all sizes, and products of such factors against 64-bit
  ones, to 1 part in 10 million. Whole blocks with such products, with and without experts, differ from the exact ones by up to
  4 parts in 1,000 in their output and 6 in their gradients.
- **Modules** beside the weights against the same memories inside them, with strong random adapters of different ranks: the
  same answers, with one or two of them, in any order.
- **What `--learn` writes into the weights** against the same equations in 64 bits, with PyTorch's blocks: a small random
  model is told two facts, takes a nap, is told a third one and takes another nap. With all directions kept the changes of the MLP's matrices agree to 2 parts
  in 100,000 or better on the processor, those of the attention's to 5 in 10,000, also with texts that stay or are taught along, with a question that fits two facts and with a fact that corrects another one. On a card it is
  1 part in 1,000 for the MLP, because whole texts pass through the blocks with factors of 10 binary digits; the equations themselves are calculated in 32 bits. Without extra protection for earlier facts the result is that
  of one common least-squares problem, as it must be. Texts that stay are hit by less than 1 ten-millionth of the change, where it would be 22 to 29% if nobody cared. A slim memory is compared with the best one of its
  size: a change cut to 16 rows loses 1.31% where the least possible is 1.27%, and 0.33% after a second fact, which is the least possible.
- **What was told outlasts the program.** Three other programs, one with only the saved module, one with only the diary, and one with some of its packed layers waiting in main
  memory, give the same answers as the one that was told. And a program that was told two facts and made to forget one saves the same module, byte for byte, as one that
  only heard the other. Eight answers that it used to give keep 29% of their words after two facts and a nap, 88% if they are
  taught along, and 100% with `--keep`.
- **A lesson that lives only in the packed file** (`--dense all --packed F`) and was stopped goes on with the same command. With any other setting `sweep` refuses to begin, for it would overwrite what is done. `OUT/packed.part` is the note about it; without that file a new lesson begins.
- **A run that was stopped** and started again gives the same adapter and the same packed file as one without a break, byte
  for byte. It does not take over blocks that were taught with other settings; `--mixed` allows other products, for instance to go
  on with `--brief`.
- **A card that others use.** If there is no room on the card because of other programs, `sweep` and `say` wait until there is. This
  was tested with a program that took nearly all of it for 16 seconds.
- **The tokenizers** against the published ones: identical on millions of tokens of Spanish and English text and on
  20,000 random strings with odd characters for each of the three. The transformers library (5.12) leaves out SmolLM2's rule
  that every digit stands alone, and splits two line ends before a number. In the ordinary text here that is 9 of 61,000
  tokens, in the taught passages none, but the Python programs and these differ there.
- **Answers** of the untouched models: 38 of 38 of Qwen3-0.6B are identical to those of the Python programs, and two of two
  of Granite.
- **Adapters** load in the PEFT library and recite there too.
- **An outside review** of the programs by GPT-6.3-Astra (26 December 2026) found no error in the derivatives. It found a
  step that could draw the longest text twice and overrun its room, tests that no longer matched the C structures, missing
  checks on files and sizes, and gaps in `--keep` and in restarts. All of these are repaired, and none had touched a published number.
  A second review the same day was about speed. In its view the step with bfloat16 (then 11.6 ms in Qwen3-0.6B with rank 16) is close to what this card can
  do with this arithmetic: 10 ms at best. It named packs of texts whose heights did not suit cuBLAS, which cost 0.3 ms, and places in
  the quick step where unusual sizes or numbers would have gone wrong. They are repaired.
  In a third one it wrote code: one group of 32 threads for each head in the loops around the attention, and the attention itself on the
  tensor cores. It could not run anything, and both gave the right numbers at once. The step took 11.8 ms before and 10.5 after them.

Whole runs beside the Python programs, with the 32 passages of paper 5 (2,910 tokens) and ordinary text of weight 1:

| | Python | C on the card |
|---|---|---|
| **Qwen3-0.6B**, blocks 15 to 28, 1,000 steps, similar requests protected: recited | 24 | 24 |
| tokens right | 99.73% | 99.73% |
| memory on the card | 4.1 GB | 1.2 GB |
| **Qwen3-1.7B**, blocks 15 to 28, 800 steps, similar requests protected: recited | 31 | 32 |
| memory on the card | 6.5 GB | 1.8 GB |
| **SmolLM2-135M**, all blocks, 400 steps: recited, one number per seed | 22, 21, 21 | 21, 23, 20 |
| tokens right | 99.5%, 99.3%, 99.4% | 99.4%, 99.5%, 99.4% |
| error left in the last block | 0.0371, 0.0371, 0.0370 | 0.0370, 0.0367, 0.0369 |
| ordinary text moved | 0.0160, 0.0160, 0.0162 | 0.0158, 0.0158, 0.0158 |
| kept of reading, facts and copying (first seed) | 59%, 85%, 72% | 59%, 88%, 67% |
| benchmark, 40.7 untouched (first seed) | 39.0 | 38.7 |
| memory on the card | 2.6 GB | 0.6 GB |
| **SmolLM2-135M**, equation of rank 256, no ordinary text: recited | 32 | 32 |
| rank 256, weight 0.1: recited | 26 | 26 |

In training the card rounds the factors of its products to 10 binary digits (TF32), and with `--brief` to 7. In the training steps that costs nothing here:
with the same random numbers SmolLM2 recites 21, 23 and 20 passages in all three arithmetics, also with `--exact`. This page once said
that TF32 costs about three passages. That was wrong, because it compared two
versions of the program that draw different random numbers. Chance moves this tight lesson between 18 and 23. The
[Fortran version](../fortran/README.md), with the same random numbers, recites the same 21 passages with the first seed.

## Limits

- Llama, Qwen2, Qwen3, Qwen3-MoE and Granite-MoE models, one block after the other, with a bias for queries, keys and values only, and with plain rotary
  positions.
- Qwen3's tokenizer first brings text into Unicode's composed form (NFC). These programs expect text that is already in
  that form, as almost all text is.
- Prompts with retrieved passages and the v4.6 trainer exist in Python only.

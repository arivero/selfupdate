# Programs of paper 5

These programs continue [paper 4](../paper4_how_much_fits.md) on one consumer card (RTX 3060, 12 GB) with larger models. The results are in [`../paper5_data`](../paper5_data).

```bash
export PAPER5_WORK=/some/folder        # results; put SQuAD's dev-v1.1.json there
export PAPER5_MODELS=/path/to/models   # folders SmolLM2-135M-Instruct, Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

| Program | What it does |
|---|---|
| `bigmem.py` | the equation of paper 4 for Qwen3 and SmolLM2: weights in the 16 bits of the model file, all products in 32 bits, one block of the model on the card at a time, one teacher for many students |
| `validate.py ridge`, `validate.py climb MODEL N` | the refined solution against 64-bit arithmetic; the sweep against greedy recitation by the whole model |
| `capacity.py MODEL scan` | which of paper 4's 420 passages the teacher copies without an error (run this first) |
| `capacity.py MODEL JOB,... [save]` | one memory of N passages: `32r256` rank, `u0.1` weight of ordinary text, `a21-30` only these blocks, `t` the teacher's states as inputs (v4.6's rule) |
| `neighbours.py MODEL` | 600 ordinary requests that resemble the taught ones, with the untouched model's own answers (needed for the letter `n` below) |
| `train_sweep.py MODEL JOB,...` | training instead of the equation, one block after the other: `32s1000r64u1a15-28n` is 32 passages, 1,000 steps per block, rank 64, weight 1 for ordinary text, only the blocks 15 to 28, similar requests protected; `d` at the end trains only the matrix that the equation changes |
| `recite_check.py MODEL JOB N` | does the whole model with a saved memory write the N passages freely, as the sweep counted along the true text? |
| `damage.py MODEL JOB,... [exact]` | what the model can still do while a saved memory is on: paper 4's tests and the repository's 300 benchmark questions, and greedy recitation; `exact` uses full 32-bit products throughout |
| `from_peft.py MODEL NAME FOLDER` | turns an adapter of the repository's trainer into a memory for `damage.py` |
| `switch.py MODEL JOB:N,...` | the rule that switches a memory on, tried on ordinary requests |
| `questions.py MODEL JOB,...` | SQuAD's own questions about the taught passages, none of them taught: asked directly, after reciting the passage, told to repeat the right text first, and with the passage in the prompt; `none` asks the untouched model only |
| `questions_ix.py MODEL JOB,... PARTS [machado]` | the same with questions in Spanish that were written for this repository, about chapter IX of *Don Quijote* and about Machado's *La tierra de Alvargonzález* |
| `ask_packed.py MODEL_FOLDER PACKED PARTS ix/machado/squad` | the same questions to a model that runs with packed 4-bit weights; the C program `say` gives the answers. With `SHOWN=part` the untaught model has only the part with the answer in its prompt, which saves the card much memory for long texts |
| `bake_data.py`, `bake_test.py` | writing a system prompt into the weights: the model makes the requests itself and answers them with the prompt in front; the test counts how far it follows the prompt's rules on topics that were never taught |
| `study_data.py`, `study_test.py` | a lesson of questions that the model writes about each passage and answers with the passage in front of it; the test asks the questions that were kept back |
| `grow.py` | a memory that grows piece by piece without training: one small equation per block for each new text, and earlier texts are protected |
| `tell_data.py`, `tell.py` | the same with facts told in a conversation ([`data/facts`](../../data/facts)): learning questions written by a model, then other questions in a new conversation |
| `tell_test.py`, `ask_facts.py` | the same with the C program `say --learn`, and the questions to a model with any memory |
| `tell_parts.py` | does an earlier lesson survive when the model is told facts? 72 questions about the facts, 132 common ones and the 32 passages, before and after (`say --keep`) |
| `both.py MODEL DIARY FACTS JOBS` | the same facts written into the MLP, into the attention or into both halves of every block, with whole matrices |
| `tell_texts.py` | does a model know the texts that it was told? 32 passages told with `say --learn`, then SQuAD's 183 questions about them with nothing in the prompt |
| `tell_talk.py`, `listen_test.py` | a conversation of 48 messages, in which the model decides itself what is worth remembering and writes it into its weights (`say --listen`); and only the first half of that: does it find the facts? |
| `tell_bind.py` | does each value belong to the right name? Twelve groups of four look-alikes, and a fifth of every group that is never told |
| `told_in_prompt.py` | the ceiling for such a memory: the same 72 questions with the fact in the prompt, alone and among all 24 |
| `where_told.py` | in which layers the told facts land, from the module that `say --save` writes |
| `weak.py` | how much text that is not in the sums uses the directions that seem to be free |
| `apart.py` | how much of a change that is meant for one fact lands on another one that resembles it, in every layer, and how heavy their difference is in the equation |
| `direction.py` | are details that stand in front of the question's cue in a fact harder to recall than those behind it? Counted in the answers that `tell_test.py` stores |
| `where_changed.py MODEL_FOLDER NAME=ADAPTER...` | which blocks a training changed, and by how much |
| `selfmade.py MODEL` | the model reads each passage and writes questions and answers about it; the job letter `q` of `train_sweep.py` teaches them beside the recitation |
| `known.py MODEL_FOLDER TEXT...` | how much of a text an untouched model can guess |
| `knockout.py MODEL_FOLDER` | the MLP of one block at a time says only its mean: which text suffers? |
| `attends.py MODEL ADAPTERS`, `attends_show.py` | which layers look at a text in the prompt, what each takes from it, what a taught layer has learned of that, and what is left if the text is hidden in some layers; the table and the figure ([EXPERIMENTS.md](../../EXPERIMENTS.md), "Which layers look at the text?") |
| `six_fig.py` | what each layer of six models takes from the text, one small picture each |
| `amplify.py MODEL ADAPTERS` | how much of the error behind a layer comes from the layer itself, and how much from the error in front of it |
| `weave.py MODEL PASSES` | teaches layers in pairs that overlap from one pass to the next, with the control in which the gradient between the two is cut; every layer keeps its own loss |
| `reach.py`, `reach_train.py` | in which blocks the teacher fetches a text from its prompt, near and far; teaching only blocks with long or with short attention |
| `look.py FOLDER` | reads the C program's `look.tsv`: profiles by group of texts, and how far two groups share their experts |
| `summary.py`, `tables.py`, `table4.py`, `figs.py`, `build.sh` | tables, figures and the PDF |

`train_sweep.py` never sends a gradient from one block to another. There is no training through the whole model in this folder.

The largest runs need the card to themselves. A sweep over Qwen3-4B with 300 passages takes up to 10 GB, one training sweep over Qwen3-1.7B about 6.5 GB.

# Repeating the experiments of paper 6

Can a model learn a text block by block even if it is larger than the graphics card? And what do the weights lose when they are rounded to 4 bits on
the way? [Paper 6](../paper6_larger_than_the_card.md) has the answers. Here are the commands. Everything ran on one RTX 3060 with 12 GB and 30 GB
of main memory, with the programs in [`../../c`](../../c/README.md), which need `nvcc`, a C compiler and nothing else. Without a card, `make` builds `sweep` and
`say` for the processor; the small lesson then takes minutes to hours.

```bash
cd c && make cuda
M=/path/to/SmolLM2-135M-Instruct                     # a model folder as Hugging Face has it (config.json, *.safetensors, tokenizer.json)
T=../data/squad/passages32.jsonl                     # the 32 passages, each with the request that shall bring it back
P="--texts 32 --brief --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt"
```

## The small lesson, in half a minute

```bash
./sweep-cuda $M $T lesson $P --batch 16 --pieces 8 --steps 200 --rate 8e-3
```

The last lines say how many passages the model recites word for word (32 of 32 here) and how far ordinary text has moved. `lesson/` holds the adapters, which `./say-cuda $M
--memory lesson` plugs in. Add `--tests ../data/eval/memory_tests_v2.jsonl` to see what else the model still knows.

## Steps and learning rates (Figure 2)

The same work can be cut into few large steps or many small ones. What decides is steps × learning rate.

```bash
for c in "16 8 400 1e-3" "16 8 400 2e-3" "16 8 400 4e-3" "8 4 800 4e-3" "32 16 200 8e-3"; do set -- $c
  ./sweep-cuda $M $T rates_$1_$3_$4 $P --batch $1 --pieces $2 --steps $3 --rate $4 | grep recites; done
```

This is a part of the 56 lessons in [`steps_and_rates.jsonl`](../paper6_data/steps_and_rates.jsonl), which took about an hour. `steps_and_rates.py` draws the figure from them. In
larger models high rates let single blocks run away: 0.004 is at the limit in Qwen3-0.6B and Qwen3-1.7B.

## Rounding to 4 bits (Tables 1 and 8)

```bash
for r in plain scales feedback refit; do ./sweep-cuda $M $T bits4_$r $P --batch 8 --pieces 4 --steps 800 --rate 4e-3 --bits 4 --rule $r | grep recites; done
```

Each block learns in full resolution, is rounded, and the next one learns on what the rounded block puts out. With `refit` the block's last matrix is fitted
once more after the rounding. SmolLM2 then recites all 32 passages from 4 bits. With the settings of Table 1 (`--batch 16 --pieces 8 --steps 400 --rate 1e-3`) it was 27, and 0 when the
finished model was rounded at the end.

## Fourteen to thirty-two billion parameters (Tables 3 and 4)

```bash
./sweep-cuda /path/to/Qwen3-14B $T qwen14 --texts 32 --brief --steps 800 --bits 4 --rule refit --ridge 0.3 --damp 0.1 --packed qwen14.pack --states ram \
    --windows 576 --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt ../data/quijote/pg2000.txt --similar similar.json
./say-cuda /path/to/Qwen3-14B --packed qwen14.pack --recite $T --room 420 --together 4
```

The 30B learned all its 48 blocks from the pool of settings, each passage in eight of them. Lines with `"asked": "name"` can be added: they are not taught, only counted at the end.

```bash
python3 ../paper/paper6_programs/settings.py lesson pool8 $T pool8.jsonl         # 256 texts: each passage in 8 settings
./sweep-cuda /path/to/Qwen3-30B-A3B pool8.jsonl moe30 --brief --steps 800 --bound 1 --states ram \
    --windows 576 --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt ../data/quijote/pg2000.txt --similar similar.json
```

This took 1 hour and 55 minutes, 8.4 GB of the card and 14 GB of main memory. An older lesson, which left out the lower 24 blocks, had `$T --texts 32` and `--blocks 25-48`.

The 32B learned the same 256 texts and was rounded on the way. A step of 16 of the longest texts did not fit, a step of 12 did. The damage tests would not have fitted into main memory beside the lesson; they run
afterwards on the packed file (`--method measure --weights qwen32.pack --tests ...`).

```bash
./sweep-cuda /path/to/Qwen3-32B pool8.jsonl qwen32 --brief --steps 800 --batch 12 --bound 1 --bits 4 --rule refit --ridge 0.3 --damp 0.1 --packed qwen32.pack --states ram \
    --windows 864 --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt ../data/quijote/pg2000.txt --similar similar.json
./say-cuda /path/to/Qwen3-32B --packed qwen32.pack --recite $T --room 420 --together 8
```

This took 6 hours and 49 minutes, 11.7 GB of the card and about 20 GB of main memory. The packed file has 17.6 GB. While the model speaks, 26 of its 64 blocks stay on the card, and the others come from main memory for every word: six minutes for the 32 passages.

`--blocks` says which blocks (layers) are trained. Without it all of them are, as the method intends. The lesson for all 40 blocks of the 14B
took three hours, 11.2 GB of the card and about 20 GB of main memory, and the file has 7.4 GB. `similar.json` holds 600 requests
that resemble the taught ones, with the untouched model's answers. They protect such requests; `neighbours.py` in [`paper5_programs`](../paper5_programs/README.md) writes them, and
without `--similar` the lesson works as well but harms more. In the paper, *Don Quijote* had the pieces cut out that the Spanish test uses.

## Settings that were never taught (Table 2)

```bash
./sweep-cuda /path/to/Qwen3-1.7B pool8.jsonl pool17 --brief --steps 800 --bound 1 --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt --similar similar.json
python3 ../paper/paper6_programs/settings.py asked $T asked.jsonl
./say-cuda /path/to/Qwen3-1.7B --memory pool17 --together 16 --room 560 --requests asked.jsonl > answers.jsonl
python3 ../paper/paper6_programs/settings.py judge asked.jsonl answers.jsonl
```

`lesson 1` in the place of `pool8` gives the lesson with one fixed request, which comes back with this request only. `lesson wide8` draws from a wider pool, with 48 earlier exchanges in the place of 12. `CUT=1` in front of
`settings.py` writes the files of the paper exactly, with one request that was cut by mistake.

### The rule of the names, more room, whole matrices

```bash
O="--brief --bound 1 --states ram --windows 576 --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt ../data/quijote/pg2000.txt --similar similar.json"
NAMED=1 python3 ../paper/paper6_programs/settings.py lesson pool8 $T named8.jsonl                 # each line also says which words name its passage; before them nothing is asked for
./sweep-cuda /path/to/Qwen3-0.6B named8.jsonl rank128 $O --steps 800 --rank 128
./sweep-cuda /path/to/Qwen3-0.6B named8.jsonl whole $O --steps 800 --rate 3e-4 --dense all        # all numbers of the seven matrices learn, without adapters
python3 ../paper/paper6_programs/share_room.py whole /path/to/Qwen3-0.6B room 64 128              # how many directions did they use, and how would a smaller room be shared out best?
```

## The last lesson of Qwen3-14B and its sealed exam (Table 4)

```bash
F=../data/squad/passages32_final.jsonl; X=../paper/paper6_programs/exam.py
NAMED=1 python3 ../paper/paper6_programs/settings.py lesson wide8 $F eight.jsonl                  # lesson 1 in the place of wide8: one request for each passage
./sweep-cuda /path/to/Qwen3-14B eight.jsonl final $O --steps 800 --rank 128 --bits 4 --rule refit --ridge 0.3 --damp 0.1 --packed final.pack
./sweep-cuda /path/to/Qwen3-14B eight.jsonl alone $O --method measure --bits 4 --rule refit --ridge 0.3 --damp 0.1 --packed alone.pack      # rounded in the same way, taught nothing
python3 $X build ../data/squad/exam_final.json $F requests.jsonl
for n in alone final; do ./say-cuda /path/to/Qwen3-14B --packed $n.pack --together 4 --room 640 --requests requests.jsonl > answers_$n.jsonl; done
python3 $X judge requests.jsonl $F answers_alone.jsonl answers_final.jsonl
```

## A system prompt in the weights (Table 6)

`bake_data.py` and `bake_test.py` in [`paper5_programs`](../paper5_programs/README.md) let the model write its own requests, answer them with the system prompt in front, and
later count how far it follows the prompt's rules without it.

## Files

| File | What it does |
|---|---|
| `figs.py` | Figure 1: what tuning needs on the card, from [`needs.json`](../paper6_data/needs.json) and [`runs.jsonl`](../paper6_data/runs.jsonl) |
| `steps_and_rates.py` | Figure 2 |
| `epochs_show.py OUT.png "NAME=FOLDER" ...` | the picture of the change by layer and epoch, from the `epochs.tsv` that `sweep` writes; the data are in [`paper6_data/epochs`](../paper6_data/epochs) |
| `depth.py OUT.png "NAME=FILE.tsv" ...` | how much each layer has changed at the end, one panel for each model, from the same files ([picture](../figs/depth.png)) |
| `settings.py lesson`, `asked` or `judge` | a taught text comes back only in the kind of setting in which it was taught: lessons in one to eight fixed settings or from a pool, questions in four settings that no lesson has, and the count |
| `exam.py check`, `build` or `judge` | the sealed exam of the final experiment: 32 new passages in settings that no lesson has, and everything that should stay as it is ([more](../../data/squad/README.md)) |
| `share_room.py LESSON MODEL OUT RANK ...` | how many directions the change of whole matrices uses, by layer and matrix; the change cut to a budget with the same rank everywhere or with the best share; and the ranks as a file for `sweep --ranks` |
| `elsewhere.py ask` or `judge` | what a lesson from the pool does to everything else in these settings: common questions, and requests for passages that were never taught, in five settings. Does a taught text come instead? |
| `protect.py` | 600 ordinary requests for `--similar`, spread over 21 system prompts, half of them for passages that nobody taught, and half of these with beginnings like the taught ones ([`close_names.txt`](../../data/squad/close_names.txt)); the untouched model answers them. **Tried and rejected:** with it Qwen3-0.6B recited 40 instead of 89 of 128 in settings that it did not know Since 29 December it can deal the settings from the large pool (`POOL`), take fewer requests for unknown passages (`HARD`), and leave out the look-alikes of an exam (`AVOID`); lessons with these requests are still to come. |
| `settings_poem.py` with `lesson`, `asked`, `deal`, `choose`, `helped`, `exam` or `judge` | the same in Spanish for Machado's ballad *La tierra de Alvargonzález*, which is recited part after part: each part is asked for by the words in front of it, or in a conversation where the part before it is the last answer and the request is only "Sigue." For large models `deal` draws candidates from [`pool_es`](../paper6_data/pool_es), the untouched model tries them as teacher (`sweep --method look`), and `choose` keeps those that it answers without a mistake. With `helped` the teacher alone reads a hint behind each request ([why, and the first pilots](../../EXPERIMENTS.md#machados-ballad-the-hard-spot-is-the-first-word-29-december-2026)). The lesson for Qwen3-32B is running; there is no result yet |
| `go_on.py` with `asked`, `twice`, `fresh` or `count` | lessons against the failing "go on" of the ballad, and how the wrong answers begin ([what came out](../../EXPERIMENTS.md#cures-for-go-on-new-wordings-help-repetition-does-not-30-december-2026)). The lesson with two recited parts in front is made by `BACK=2 settings_poem.py deal` |
| `ballad_lessons.py MODE LESSON.jsonl` | other versions of the ballad's lesson: `A` marks the lines of each part and the one that leads them, for `sweep --one-teacher`; `B` makes continuations whose earlier exchange is taught by itself too, with its words muted (role `M`) |
| `mark_parts.py MODEL LESSON.jsonl TEXTS.tsv OUT.jsonl` | marks the lines of each part and the one that leads them in any lesson, for `sweep --one-teacher`: the longest conversation, the second longest, or both, each for half of the lines |
| `attention_and_room.py` | does a layer that attends more to the text need more room? Rank correlations over the layers of Qwen3-0.6B, from [`attention_and_room.json`](../paper6_data/attention_and_room.json) |
| `where_exam.py REQUESTS ANSWERS PARTS` | how the failing answers to the sealed exam about the ballad begin: right, with the part before, with another part. It prints counts only, so the exam stays sealed |
| `teacher_hint.py LESSON RESULTS TOKENIZER` | does a hint that only the teacher reads help the student? It counts the errors of a lesson with and without the hint and compares the texts of the same part ([what came out](../../EXPERIMENTS.md#the-hint-that-only-the-teacher-reads-30-december-2026)) |
| `which_experts.py RUN OUT.json` | how large is the change of every layer and every expert, and how often do the lesson and ordinary text visit it? ([what came out](../../EXPERIMENTS.md#to-which-experts-does-a-lesson-go-30-december-2026)) |
| `cut_experts.py RUN EXPERTS.json OUT` | copies of a memory in which chosen experts, the attention or some layers are switched off, for `sweep --method measure --memory` |
| `write_freely.py make\|count` | does a model write the texts of a lesson by itself, by setting? `sweep` counts only along the true text |
| `by_heart.py` with `pieces`, `poems`, `mariner`, `judge` or `table` | what untouched models know by heart ([Appendix E](../paper6_larger_than_the_card.md#appendix-e-which-text-next-what-a-model-knows-by-heart)): the share of next words that they guess along a text, and how far they recite Cervantes, Machado and the *Ancient Mariner* by themselves. Nothing is taught |
| `by_heart_figure.py GUESSED.json OUT.png` | Figure 5, from [`guessed.json`](../paper6_data/by_heart/guessed.json) |
| `inputs_figure.py collect` or `draw` | how the error grows from layer to layer, for lessons that differ in what enters a layer (`--inputs`, `--between`, `--dense` of `sweep`; the experiments are running) |
| `after_question.py build LESSON PASSAGES OUT`, then `sweep --method measure`, then `count OUT RUN ...` | why a large model loses a text after another question ([ten variants](../../EXPERIMENTS.md#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026)): exchanges it knows and does not know, in front of the plain request and of others, with and without the empty thinking block |
| `worlds.py data` or `judge`, `worlds.sh MODEL_FOLDER OUT` | the first experiment for a model that changes while it speaks ([two worlds](../../EXPERIMENTS.md#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026)): conversations with deleted parts, the four lessons, the answers and the count. GPT-6.3-Astra designed and wrote it. Tried in pieces on the processor; the experiment itself has not been run |
| `impression.py MODEL_FOLDER` | how deep a trace a message leaves in the layers, without any lesson ([impression beside repetition](../../EXPERIMENTS.md#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026)): the same fact under a loud heading, as a correction, told twice, contradicting or confirming an earlier draft, and with another destination. On the processor, one matrix at a time, so below 1 GB of memory for Qwen3-0.6B. For dense Qwen3 models. Designed and written by GPT-6.3-Astra |
| `harm.py MODEL_FOLDER TESTS.jsonl ADAPTERS ...` | how much the taught change of one single layer disturbs the untouched model on unseen text |
| `first_word.py sizes`, `harm`, `matrices`, `words` or `rules` | the giant first word of a text and what rounding to 4 bits does to it, layer by layer (the usage stands at the top of the file; no card needed) |
| `parts.py MODEL_FOLDER ADAPTERS ...` | is the change in the attention or in the MLP? For each kind of matrix |

The numbers of all runs are in [`paper6_data`](../paper6_data/README.md), the running notes with everything that failed in the last section of [EXPERIMENTS.md](../../EXPERIMENTS.md).

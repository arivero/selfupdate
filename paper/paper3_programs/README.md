# The programs behind paper 3

What produced the numbers of [paper 3](../paper3_recite_then_read.md), kept as it
ran and tidied only so that it runs from any checkout. The results are in
[`paper3_data`](../paper3_data).

**This branch is not meant to be merged.** The rules of `lwteacher` allow no
end-to-end training there, and the controls here are just that. Everything meant
for further use goes to `lwteacher` with pull request #5:
`scripts/solve_block_memory.py`, `scripts/rag_to_memory.py`, the deployed-view
training mode and `data/squad`.

| Folder | Content | In the paper |
|---|---|---|
| [`gpt1`](gpt1) | GPT-1 with its own trainer and solver, see its README | Tables 2 and 3, Sections 3.2, 3.3, 4 and 6 |
| `small_models` | a 4-block model that reads facts, with its weights | Table 2, Sections 3.2 and 3.4 |
| `smollm2` | choice of questions, scoring and control for SmolLM2-135M-Instruct | Tables 4 and 5, Figures 1 and 3 |
| `build` | the figures, and the step from md to PDF | |

All of it runs on a CPU. Two processors gave results that differ by one or two
answers, because 16-bit arithmetic is not the same on both.

## small_models

Run these in `small_models`. The paths in the YAML files start at the checkout.

```bash
D=paper/paper3_programs/small_models
for Y in deployed ablate_loss ablate_view; do     # all tokens and passage removed; answer tokens only; passage slots kept
  python run.py scripts/build_teacher_cache.py --experiment $D/$Y.yaml
  python run.py scripts/train.py --experiment $D/$Y.yaml
  python run.py score_recitation.py --experiment $D/deployed.yaml \
      --adapter runs/paper3_small_$Y/checkpoint
done
python curves.py base4 visible adam 1e-3 400 0 n=48 r=32 mb=48 view=remove left=1 relay=10    # recall against loss
python curves.py base4 visible adam 1e-3 600 0 n=48 r=32 mb=48 view=remove left=1 relay=50 loss=row_nmse
```

The control needs a checkout of the `classic_kd` branch:

```bash
python run.py close_answers.py --experiment $D/deployed.yaml --out $PWD/examples_closed.jsonl
sed "s#HERE#$PWD#" end_to_end_control.yaml > /tmp/control.yaml
TREE=/path/to/classic_kd python run.py scripts/train.py --experiment /tmp/control.yaml
python run.py score_recitation.py --experiment $D/deployed.yaml \
    --adapter /path/to/classic_kd/runs/paper3_small_control/checkpoint
```

`base4` is what `pretrain.py 4 5000 base4` wrote. The 8-block model is not
included; `pretrain.py 8 5000 base8` makes it in under an hour.

## smollm2

Run these in `smollm2`. On a CPU without a 16-bit unit set `FAST16=1`: the same
arithmetic, two to four times faster (see `fast16.py`).

```bash
export PAPER3_WORK=$(cd ../../.. && pwd)/runs/paper3; S=$PAPER3_WORK/sets; RUNS=../../../runs
python get_model.py                      # SmolLM2 from the package llm-smollm2, and SQuAD
python rag_ability.py 200                # its reading ability
python scan.py                           # which of 2,330 questions it answers with the passage (slow)
python pick.py; python sets.py           # question sets A and B
python recset.py                         # recitation sets R4 to R16
for Y in A_system B_system R16_system; do python repo.py scripts/build_teacher_cache.py --experiment $S/$Y.yaml; done
python first_token.py                    # Figure 1, left
```

`sync.py A B` then copies the recorded teacher answers into the question sets; it
needs the caches of `A_after` and `B_after` too. Table 4, here for set A:

```bash
P="--protect data/squad/chats_smollm2.txt data/eval/wikitext2_val_v1.txt"
python judge.py q A - untouched
python repo.py scripts/solve_block_memory.py --experiment $S/A_system.yaml $P --windows 192 --protect-weight 0.3
python judge.py q A $RUNS/smol_A_system_solved/checkpoint solved-chats
python repo.py scripts/train.py --experiment $S/A_system.yaml
python judge.py q A $RUNS/smol_A_system/checkpoint block-local
python end_to_end.py A
python judge.py q A $PAPER3_WORK/adapters/A_system_e2e end-to-end
```

Table 5, last row:

```bash
python repo.py scripts/solve_block_memory.py --experiment $S/R16_system.yaml $P --windows 48 --protect-weight 0.01
python judge.py r R16 $RUNS/smol_R16_system_solved/checkpoint solved-free
python browse_all.py R16,$RUNS/smol_R16_system_solved/checkpoint,solved-free    # only the question given
```

`scripts/rag_to_memory.py` does the same for any chat model and needs none of
this. The scores go to `$PAPER3_WORK/scores.jsonl`.

## build

`bash build/build.sh` redraws the figures from `paper3_data` and makes the PDF.

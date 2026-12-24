# Layer-wise memory on GPT-1

The separate program behind the GPT-1 numbers of
[paper 3](../../paper3_recite_then_read.md) (December 2026). GPT-1 must recite invented lines without the passage.
Everything runs on a CPU; PyTorch and NumPy are enough.

## Set up

```bash
git clone --depth 1 https://github.com/openai/finetune-transformer-lm   # weights, MIT license
mkdir text; R=https://raw.githubusercontent.com/GITenberg
curl -o text/holmes.txt      $R/The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt
curl -o text/alice.txt       $R/Alice-s-Adventures-in-Wonderland_11/master/11.txt
curl -o text/timemachine.txt $R/The-Time-Machine_35/master/35.txt
python data.py 192 0    # items GPT-1 recites with the passage; writes data_0.pt
python data.py 192 1    # a second set
```

## Run

```bash
python solve.py --law own --n 16 --mu 0.1 --lam 1e-5 --probe 1    # one equation per block
python train.py --rule new --n 16 --lr 3e-3 --steps 800           # the pull request's rule
python train.py --rule e2e --n 16 --lr 1e-3 --steps 100 --anchor 1
python probe.py                                                   # the model with the passage, asked in other words
python summary.py                                                 # every number, from the logs in ../../paper3_data
```

Rules in `train.py`: `old` (answer tokens only), `new` (the pull request), `own`
(v5's input), `e2e`. In `solve.py`, `--law own` sweeps from the bottom block up
and `--law teacher` solves the blocks independently; `--mu` is the weight of
ordinary text; `--rank` limits the rank per block; `--start` corrects a trained
LoRA saved with `train.py --save`.

One difference from the repository: GPT-1 has learned position numbers, so a
fixed ordinary preamble stands where the passage was, instead of a cut.

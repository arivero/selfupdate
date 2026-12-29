#!/usr/bin/env bash
set -euo pipefail
# Two worlds: can what stood only in a deleted part of a conversation change the answer to a new question? (EXPERIMENTS.md, "Goal 4 in more detail"; written by GPT-6.3-Astra, 29 December 2026)
# usage: SWEEP=.../sweep-cuda SAY=.../say-cuda PY=python-with-tokenizers ORDINARY="a.txt b.txt" worlds.sh MODEL_FOLDER OUT        a step whose result is there is skipped
m=${1:?model folder}; d=${2:?output folder}; here=$(dirname "$0")
py=("${PY:-python3}" "$here/worlds.py")
sweep=${SWEEP:-$here/../../c/sweep-cuda}; say=${SAY:-$here/../../c/say-cuda}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false LC_NUMERIC=C

for f in GA GB EA EB fullA fullB short near key; do
    if [[ ! -s $d/$f.jsonl || ! -s $d/ordinary.txt ]]; then "${py[@]}" data "$m" "$d"; break; fi
done
train() {
    local run=$1 lesson=$2 steps=$3 dst=$d/$1
    shift 3
    if [[ -s $dst/result.json && -s $dst/adapter_model.safetensors && -s $dst/adapter_config.json &&
          -s $dst.log && -s $dst/done && $(<"$dst/done") == "$steps" && ! $d/$lesson.jsonl -nt $dst/done ]]; then return; fi
    echo "$run ($steps steps)"
    "$sweep" "$m" "$d/$lesson.jsonl" "$dst" --inputs own --brief --rank 32 --batch 4 --pieces 4 \
        --steps "$steps" --rate 0.001 --bound 1 --states ram --seed 1 --clock \
        --ordinary ${ORDINARY:-$d/ordinary.txt} --similar "$d/near.jsonl" "$@" >"$dst.log"
    test -s "$dst/result.json" && test -s "$dst/adapter_model.safetensors" && test -s "$dst/adapter_config.json" || exit 1
    echo "$steps" >"$dst/done"
}
middle=14                               # the time of one layer sets the steps; the first one has hardly anything to learn here, and is tried four times
train trial GA 300 --blocks $middle-$middle
steps=$(awk -v L=$middle '$1=="block" && $2==L && $(NF-1)>0 {n=int(300*21600/(4*$4*$(NF-1))); print (n<300?n:300); exit}' "$d/trial.log")
[[ $steps -gt 0 ]] || { echo "Check trial.log" >&2; exit 1; }
for run in GA GB EA EB; do train "$run" "$run" "$steps"; done

cached=true
for run in FA FB U GA GB EA EB; do
    req=short; args=()
    case $run in
        F*) req=full${run:1} ;;
        G*|E*) args=(--memory "$d/$run") ;;
    esac
    a=$d/ans$run.jsonl; q=$d/$req.jsonl
    if [[ ! -s $a || $q -nt $a || $d/$run/done -nt $a || $(wc -l <"$a") -ne 180 ]]; then
        "$say" "$m" "${args[@]}" --room 512 --together 4 --requests "$q" >"$a.part"
        [[ $(wc -l <"$a.part") -eq 180 ]] || exit 1
        mv "$a.part" "$a"
        cached=false
    fi
    if [[ $a -nt $d/scores.json ]]; then cached=false; fi
done
if [[ $cached == true && -s $d/scores.json ]]; then cat "$d/scores.json"; else "${py[@]}" judge "$d"; fi

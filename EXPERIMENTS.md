# Experiment Plan & Status Board

## Campaign closed (2026-09-14)

The [final project write-up](docs/project_final_writeup_2026_09.md) supersedes
the readiness and queue snapshots below. All five v6 scientific runs are
terminal; no user jobs remain queued. Qwen partial-teacher seed 43 (448709)
completed e40 on 8 September, with whole-set primary content gain +0.020601
(95% paired item interval +0.011062 to +0.030073), below the required +0.03.
Gemma causal showed a smaller positive whole-set effect; no method satisfied
the complete promotion and replication requirements. No further runs queued.

## Historical experimental v6 readiness (2026-08-24)

The following readiness, source-hash and queue statements are dated historical
snapshots, not current operational status.

`scripts/trainv6.py` is ready for preflight as a deliberately standalone
monolith; it does not change the supported v4.6 runtime below. It pins the
existing Gemma-4-31B and Qwen3.6-27B 2,071-item answer artifacts and exposes
two owner-selected successor laws: same-input `causal_residual` and licensed
`partial_teacher`. Qwen censorship covers both its 16 softmax layers and 48
GatedDeltaNet layers; every launch must pass passage-replacement invariance,
layerwise-gradient isolation, and frozen-vocabulary gates before training.

The v6 decision surface is content-first. Canonical corpus content recall,
first-token/prefix/recitation metrics, exact-path teacher ceilings, whole-set
CE/KL coverage, all three vendored standard-damage tasks, paired uncertainty,
and per-objective/per-layer gradient attribution are emitted in-pipeline under
schema `v6_metrics_v1`. No v6 scientific run has been launched or certified;
`--preflight` output is mechanics only. Protocol and commands:
`docs/trainv6_monolith.md`.

Subtractive refactor state (2026-08-26): four independently reviewed commits
(`090eb5e`, `ea39276`, `0f4407b`, `9ed8ea7`) reduce the monolith from 2,255 to
2,149 lines without changing its presets, intervention topology, local
objective, metric denominators, or evaluation coverage. Current
`scripts/trainv6.py` SHA-256 is
`245a44441258c6380ab5aa1d9dd36b470a3779acc8b4853e0bc296eee8c77442`.
The proposed orchestration-spine extraction was rejected because it would
relocate unique stateful code or add a framework rather than subtract code.
No foldable sections were added. These are source-review findings only: no
local runtime test was used. Queued launches have passed Python compilation
and the v6 metric self-test, but no model-matched v6 preflight has yet
completed.

Queue state (2026-08-31): v6 is independent of v5. The current independent,
unheld seed-17 model-by-law preflight matrix is Gemma causal-residual
`447893`, Gemma partial-teacher `447894`, Qwen causal-residual `447895`, and
Qwen partial-teacher `447896`. Each requests exactly one `agpuh01` node and
four H100s for three hours, has no Slurm dependency, and pins the current
`trainv6.py` SHA-256 above. They are waiting for resources and accruing their
own priority. Their run names end in `_s17_r4`, keeping artifacts separate
from failed bootstrap attempts.

The active v5 recovery chain remains operationally prior but is not a v6
dependency: warm continuation `447881` is running on `agpuh02`; Qwen smoke
`447882` has `afterany:447881`; Qwen long `447883` has `afterok:447882`; and
the independent low-priority teacher ceiling `447884` waits on `agpuh01`.
The first three are routed to `agpuh02` so the dependency chain can retain a
working node-local runtime.

Bootstrap incident record: old matrices `443195`--`443198`,
`443579`--`443582`, and their failed replacements were cancelled or reached
terminal failure. They exposed a full shared `/tmp`, concurrent incomplete
venv construction, and a staged Hugging Face `refs/main` line terminator.
The runtime is now serialized and job-local except for the reusable venv;
staging selects a weight-bearing revision and writes the Hub ref as the exact
40-byte commit. Queued gate `447892` verified offline resolution of config,
tokenizer, and weight index plus `Gemma4Config`/`GemmaTokenizer` construction.
No network download was required.

CURRENT FOCUS (branch lwteacher, 2026-07-17): **pipeline-v4** — blockwise
teacher-forced training with frozen teacher KV and attention censorship.
Protocol: docs/training_pipeline_v4.md. Trainer:
src/selfupdate/train/online_v4.py. M1 (single-process) and M2 (any-GPU-count
layer shard) are implemented AND verified on agpuh01 (0.6B smoke: epoch in
6.8 s at 34,413 token-events/s; sharding bit-identical to single-process;
locality exact zeros). M3 (staged relay + merged per-epoch battery) and M4
options (adam, aligned positions, student-refresh KV) are implemented;
their verification runs concluded and were superseded by the v4.6 migration
(docs/v4_6_migration.md — live-owner evaluation mandatory, complete-model
reconstruction path deleted). docs/v4_verification_handoff.md, the interim
handoff doc for that verification pass, was removed 2026-07-23 (git history
keeps it). Scientific runs must respect the
12k-item floor; everything so far is mechanics. Envelope (owner order):
0.8B, 4B, 27B, 35B-A3B, gemma-4-26b-a4b, gemma-4-31b, DeepSeek-V4-Flash
(MLA work), Qwen3.5-122B-A10B (stage-scoped loading) — full list with
per-member demands in docs/training_pipeline_v4.md.

Updated: 2026-07-15 (below this line: pre-v4 status). Working-file convention (as issues.md,
2026-07-10; `recommendations.md` itself was removed 2026-07-23 as a stale
spec for the reporting tooling retired the same day): closed/absorbed
content is REMOVED from this file — git history keeps it. The full
chronological narrative (C1 waves, findings C2-1..C2-35, wave tables,
chimeras, 0.8-band anatomy, intrusion-200 detail) lives in this file's
history at commit `4638ddc` and in paper/paper1.pdf (docs/casebook.md,
which held the signal-anatomy detail, was removed 2026-07-23 — git history
keeps it). The machine-readable conclusion ledger and its validator
(`runs/conclusions.yaml`, `scripts/conclusion_check.py`) were removed the
same day along with the rest of the standalone report tooling.

CURRENT TRUTH: Campaign 2 closed 2026-07-05. Crown = **slide8pure**
(CER 0.007 / line-exact 99.3% / intrusion 2.5% ± 2.2 at n=200),
seed-replicated (lw_r_s43_pinned: 0.0076 / 0.991 / 1.5%). Classified
"hybrid by lab necessity, deployment-pure by transcript equivalence",
with slide8kl (0.801) standing as the measured pure-distribution bound
(Law 9).

Metrics: `runs/results.md` (auto) | report: `runs/report.pdf` | raw logs:
`runs/*/metrics.jsonl` and `runs/pipeline_*.log`.

## Current pipeline-v3.1 campaign

Commit `d1aa8d0` establishes B as simultaneous-user parallelism and K as
within-answer lookahead. Qwen3-0.6B measured B256K1 at 290 tile token-events/s
(69.4/s including teacher materialization and prefill) and B256K16 at 4,055.5
tile events/s (1,083.5/s end-to-end). K1 is ordinary online execution; K16
requires prefetched teacher output or confirmed speculative tokens.

The next campaign screens Qwen3.5-0.8B across sixteen L40S GPUs, then promotes
stable Pareto recipes to Qwen3.5-4B. The exact gates, 16-slot matrices, report
requirements, and promotion rule were in `docs/pareto_v31_16gpu_plan.md`
(pre-v4 planning doc, removed 2026-07-23 along with the rest of the
superseded pareto_v2/v31/v32 series — git history keeps it; this whole
campaign is itself pre-v4 historical status, superseded by pipeline v4.6).
Current hard gates: add batched recurrent linear-attention state to the v3.1
probe, and replace the existing 0.8B cache for scientific use because its
source generation is 58.52% hard-cut (the RAG gate permits at most 10%). This
is an allowance regression: the preserved fixed-4096 run measured only 6.81%
hard cuts, but lacks exact token IDs and must be regenerated by the current
writer before cache construction.

## Standing Goal

Find a layerwise loss that trains with bounded backward depth and still
produces behavior. "Good" means:

- recites under full-corpus eval, not just the training subset
- preserves block locality except for explicitly bounded sliding
  connected windows
- has measurable forgetting/general-CE cost
- scales to online-teacher LoRA and one-block-at-a-time training

## THE LAWS OF CAMPAIGN 2
1. **Anchor-Goodhart** (C2-2/3): regularizers protect where anchored; diversify or be fooled.
2. **Dilution** (C2-8/9): co-residence is free; more content and more params-per-item lower intrusion; batching beats drilling (overtraining law C2-6).
3. **Mimicry** (C2-22): matching the teacher's with-context trajectory near the readout installs the intrusion groove; mimicry-free windows are clean.
4. **Connectivity** (C2-26): uniform sliding k-windows — recall by k=4, cleanliness and hidden-primacy by k=8.
5. **Synergy** (C2-28): trajectories store but can't speak; per-layer CE speaks but destroys; only the composition works.
6. **Reader/writer** (C2-29/grid): the teacher is distilled as a reader; students exceed its writing 30–70×; ceilings flat in scale.
7. **Loss safety** (C2-17/23/31): distribution-shaped hidden losses amplify grooves (fisher 57.5%, lens_kl 90%); vocab_mse/nmse safe; loss choice flattens under uniform windows.
8. **Premise condition** (C2-32): teacher_kl transmits only what the teacher knows in context; premise-check per data mode.
9. **The last 3%** (C2-34): pure distribution-matching converges to teacher fidelity exactly; verbatim recall lives in the residual the teacher lacks — bounded reference-CE is irreducible in the lab, transcript-CE-equivalent in deployment.
10. **Parallelism**: PP2 evals validated; the PP2 TRAINING repro failure (0.837 vs 0.015) was the config-default confound — CLOSED 2026-07-10: lw_q_pp2fix landed CER 0.011 / line-exact 0.988 (crown-class recall under pipeline_split=14), and the trainer is certified under PP2 against single-device references (certs/pp2: summed, sliding readout, anchor, offload, LoRA variants; losses + final weights match). offload_adam works (full-FT 4B at 2.3 s/item; streamed pinned paging 2026-07-10 cut step overhead 2.65x at 0.6B); TP timing benched — probe-only by policy (PP partitions at block boundaries; TP puts a collective inside every linear).

## CAMPAIGN 2 CLOSING TABLE (2026-07-05; Qwen3-0.6B / v4 Machado unless noted)
Readout sources: T = task-CE (reference text; "transcript-CE equivalent" in deployment), K = teacher_kl, — = none.
Classification: METHOD (doctrine-clean sliding), HYB (pre-law hybrid baseline), ABL (labeled ablation), CTL (instrument control).

| arm | recall CER / line% | worst cat | bench_min | intrusion | hidden share | readout | class | verdict |
|---|---|---|---|---|---|---|---|---|
| **slide8pure (THE RECIPE)** | **0.007 / 99.3** | **+0.18** | ok | **5.0%** | **84.4%** | T | METHOD | **CLEAN** |
| slide8 | 0.017 / 97.7 | +0.35 | −1.0 | 7.5% | 74.9% | T | METHOD | CLEAN |
| slide8+nmse | 0.013 / 99.0 | +0.39 | ok | 7.5% | — | T | METHOD | CLEAN |
| slide4 | 0.009 / 98.8 | +0.47 | −3.0 | 12.5% | 55.4% | T | METHOD | intr only |
| slide2 | 0.052 / 94.4 | +0.84 | −4.0 | 20.0% | 59.9% | T | METHOD | DESTR |
| slide8kl (pure bound) | 0.801 / 3.4 | +0.15 | −1.5 | 12.5% | ~100% | K | METHOD | C2-34 law |
| final_k8 (C1 "final recipe") | 0.015 / 98.6 | +0.47 | −5.5 | 12.5% | 49.5% | T | HYB | DESTR |
| combined (v4+ch1) | 0.007 / 99.2 | +0.46 | −3.5 | 10.0% | — | T | HYB | CLEAN (2 seeds) |
| thinksel (thinking channel) | 0.037 / 95.3 | +0.18 | +0.5 | 5–17.5% | — | T | HYB | CLEAN@s17 |
| tailpure | 0.017 / 97.8 | +0.25 | −5.0 | 2.5% | 74.3% | T | ABL | CLEAN |
| tailonly-4B | 0.013 / 98.6 | +0.70 | −1.0 | 25.0% | ~0% body | T | ABL | DESTR |
| fisher | 0.058 / 96.9 | +3.22 | ok | 57.5% | 56.9% | T | ABL | DESTR |
| lensdeep2 / lenskl-uni | 0.046 / 0.892 | +2.51 / +2.09 | −5.0 | 50% / 90% | 34% / — | T / — | ABL | DESTR |
| lensonly | 0.795 / 0.4 | +8.70 | — | 0% | 0% | T | CTL | fails both |
| strict | 0.849 / 0 | — | — | — | 100% | — | CTL | stores only |
| tc-modern (teacher-stream) | 0.877 / 0 | +0.82 | −6.5 | 0% | 100% | — | METHOD | no readout |
| [expunged schedule] | — | — | — | — | — | T | EXPUNGED | damnatio |

**Ladder** (prose, 0.6B): ch1 0.000@200ep (27.5% intr — overtraining law) · ch4_av2 0.084 CLEAN · ch8_av2 0.032 (15% intr) · ch16_ext 0.078 (capability-DESTR). Recall never saturated; the destruction envelope is the constraint.
**Scale** (v4): 1.7B FT 0.023 (−8.0 hs) · 4B LoRA r16/r64 −16/−18 hs (LoRA closed) · 14B LoRA 0.066 (intr 2.5%) · full-FT-4B via offload_adam in flight.
**Teacher ceilings** (with-passage generation): 0.650 / 0.666 / 0.524 / 0.651 / 0.449 (0.6→14B) — flat; consolidation beats prompting 30–70× at every size.

(Intrusion re-measured at n=200 2026-07-05: ordering stable, every
CLEAN arm under threshold, crown at 2.5% ± 2.2; detail in history.)

## Finding index (narrative in git history @ `4638ddc` + docs/casebook.md)

| id | finding | status |
|---|---|---|
| C1-loss | Loss-search winner vocab_mse (0.024 / 0.978 at 0.6B); its storage format is portable (chimera: foreign readout reads it at 0.109) | absorbed (Law 7; superiority was tail-hybrid-specific) |
| C1-dissoc | Storage is distributed and redundant in the upper-middle stack; the readout is a fragile co-adapted top-k circuit (single-layer body ablations harmless; ablating any one top block destroys recitation) | absorbed (Laws 3/5) |
| C1-poem | Whole-poem milestone: 715-verse romance, first error at verse 708, self-chained CER 0.007 (no drift) | resolved (milestone stands) |
| C1-anchor | anchor-KL halves intrusion at zero recall cost (Bécquer +2.29→+1.06); anchor-CE recorded negative (memorizes the anchors) | absorbed (superseded by Law 1 + v2 anchors) |
| C2-1 | v2 destruction battery relabels every C1 arm destructive (final_k8 intrusion 22.5%, C1 champion 40.0%); the legacy 4-text mean hid it | resolved (battery adopted) |
| C2-2 | anchor-KL taught to the test: poetry-only anchors protect poetry (+0.37) while prose_es/procedural/facts absorb displaced damage | absorbed (Law 1) |
| C2-3 | multi-genre v2 anchors generalize protection at zero recall cost (intrusion 22.5→12.5%) | absorbed (Law 1) |
| C2-4 | q_ch8 recall 0.074 at 22k items; prose_es is the most-damaged category regardless of memorized genre | resolved |
| C2-5 | q_ch4_av2 first arm to clear every destruction threshold (weakened by C2-18 to clean-at-one-seed) | resolved |
| C2-6 | overtraining a tiny corpus is destructive (ch1 200ep: recall 0.000 but intrusion 27.5%); stop on recall closure, not schedule | absorbed (Law 2) |
| C2-7 | ch16 sect-family "index saturation" was an item-budget artifact, not an addressing wall | resolved (by C2-14) |
| C2-8 | co-residence is free at 0.6B: combined arm's poem side 0.007 / 0.992, unharmed by its housemate | absorbed (Law 2) |
| C2-9 | intrusion residual is a corpus-size problem, not anchor weight (w=1.0 stuck at 12.5%; combined 10.0% CLEAN) | absorbed (Law 2) |
| C2-10 | LoRA at 4B is MORE destructive than full-FT at 0.6B (hellaswag −16.0) | absorbed (C2-24 closes the axis) |
| C2-11 | tuned lens confirms mid-depth storage is genuinely non-vocabulary-shaped (trained-vs-base separation opens only at L22+) | resolved |
| C2-12 | selective think-censoring wins (0.037, CLEAN); the thinking channel is the gentle channel | resolved (continues as C3 item 2) |
| C2-13 | LoRA destructiveness persists at 8B (0.187, hs −8.5); LoRA recall degrades with scale at matched epochs | absorbed (C2-24) |
| C2-14 | recall does NOT saturate by ch16 (0.078 passes); the destruction envelope is the binding constraint | resolved (ladder line, closing table) |
| C2-15 | gpt-oss MoE routing is a language/register instrument (ES-vs-EN JS 0.090-0.109), not a novelty detector | negative-result (router work → future) |
| C2-16 | LoRA damage is anchor- and lr-independent; intrusion falls with model scale (0.6B 12.5% → 4B 7.5% → 14B 2.5%) | absorbed (Law 2 scale-dilution; C2-24) |
| C2-17 | Fisher metric (top-k teacher-token weighting) amplifies catastrophic remembering: intrusion 57.5%, worst of the project | ablation-class; absorbed (Law 7) |
| C2-18 | intrusion is seed-noisy at n=40; capability damage replicates tightly | resolved (bait set grown to n=200) |
| C2-19 | 1.7B full-FT is MORE destructive than 0.6B at matched recipe (intrusion 27.5%, hs −8.0) | resolved; feeds C3 item 9 |
| C2-20 | ch16_av2 passes recall (0.065) and intrusion (10.0%) but fails capability — the envelope is capability-shaped | resolved (rung × anchors grid complete) |
| C2-21 | at 4B a trained window alone recites (0.013) but intrusion 25.0%: concentration near the output buys recall at the price of intrusion | ablation-class (boundary stone; tail work → ../selfupdate_kd) |
| C2-22 | in-window trajectory mimicry installs the intrusion groove; mimicry-free window 2.5% (tailpure) at identical body training | absorbed (Law 3) |
| C2-23 | depth-biased lens-CE grooves even harder with better data (lensdeep2 intrusion 50.0%, procedural +2.51) | ablation-class; absorbed (Law 7) |
| C2-24 | the LoRA axis closes: anchors, lr, and rank (r64 bench_min −18.0) all fail; scale vehicle = full-FT + offload_adam | negative-result (axis closed) |
| C2-25 | dilution does not rescue 1.7B full-FT (combined_1p7b intr 27.5%, bench −9.5) | resolved; feeds C3 item 9 |
| C2-26 | THE CONNECTIVITY LAW: k-sweep — recall by k=4 (0.009), cleanliness + hidden-primacy by k=8 (74.9% hidden share) | absorbed (Law 4) |
| C2-27 | teacher-stream inputs never teach self-driving (tcmodern 0.877); storage pre-pass role remains | negative-result; C3 item 1 |
| C2-28 | aux-100% control fails BOTH jobs (recall 0.795, worst cat +8.70): the synergy is real | absorbed (Law 5) |
| C2-29 | teacher ceiling 0.650 at 0.6B, flat 0.449-0.666 across 0.6-14B; students exceed teacher behavior 30-70× — information travels via states + reference text | absorbed (Law 6) |
| C2-30 | slide8pure is the crown: 0.007 / 99.3% / worst cat +0.18 / CLEAN | resolved (THE RECIPE) |
| C2-31 | lens_kl HIDDEN-loss family is an intrusion catastrophe (uniform variant 90.0%); vocab_mse/nmse safe | absorbed (Law 7) |
| C2-32 | teacher_kl starves without a premise-checked sharp-reader teacher (thinkselkl 0.838) | absorbed (Law 8) |
| C2-33 | ragchannel heldout: WEAK POSITIVE state-channel transfer (0.847 vs base 0.914; first exact lines) | resolved; C3 item 4 |
| C2-34 | the last-3% law: pure KL converges to the teacher's own label agreement (97.3%); verbatim recall lives in the residual (~7 replications) | absorbed (Law 9) |
| C2-35 | disjoint k=8 windows collapse (0.810) | RETRACTED-then-resolved: the collapse was the teacher_kl confound; pinned disjoint recalls 0.023 / intr 7% clean — overlap is an optimization, not a requirement |
| ft4b | vehicle verdict: offload_adam full-FT 4B recalls 0.011 (7× the LoRA r16 0.073) BUT the C1-hybrid recipe it carried is DESTR (worst cat +0.86, intrusion 50%) — vehicle solved, crowned-recipe-at-scale pending (closes the closing-table "in flight" footer) | resolved; feeds C3 |
| attrib | gradient-share attribution: slide8 74.9% hidden share vs classical hybrid 49.5% (parity) — uniform windows shift the gradient toward trajectories | absorbed (Laws 4/5; column in closing table) |

## Governance records (owner directives / integrity ledger)

### RECLASSIFICATION (owner standard, 2026-07-05 ~04:30) — readout-source column
Every arm trained before this timestamp used a task-label CE readout
(reference-text supervision) — under the refined standard these are
BASELINES, not the method, however clean their batteries (slide8,
slide4, slide2, tailpure, final_k8, all wave-K/M/N arms). The method's
readout is teacher_kl (teacher's context-conditioned logits; no
reference text in any gradient). Unaffected: within-family contrasts
(mimicry C2-22, connectivity trend), all storage results (strict/tc arms
carry no CE), lensonly, the ceiling instruments. The closing table
carries the readout-source column; the conditional headline resolved as
C2-34 / Law 9 (crown = hybrid by lab necessity, deployment-pure by
transcript equivalence).

### ERRATUM (2026-07-05 ~05:15; applies to all C1 + pre-05:00 C2 arms)
Training-side readout terms (tail_ce, lens_ce) targeted the ORIGINAL
TEXT (task labels), not teacher outputs — disclosed in mechanism but
misframed as "the method"; correctly classed as task supervision inside
a hybrid. Eval-side use of the original text is CORRECT and unchanged
(recall is measured against the reference; owner-confirmed). Scope: ~25%
of gradient in recipe arms (attribution-measured). Bound on effect:
teacher-forced-with-context agrees with labels at 96.8% top-1 / 0.226
nats (n=16 v4 items); the purification arms slide8kl + thinkselkl
quantified the residual (→ Law 9). Unaffected: hidden-loss/storage
results, strict/tc arms, anchor-KL, contrast-based laws, metrology,
ceilings. paper1 carries the erratum + readout-source column;
terminology purged repo-wide (reference / task_label).

### DAMNATIO MEMORIAE (owner directive, 2026-07-05 ~06:00)
The schedule formerly at the expunged markers is removed from code,
configs, docs and papers: its readout CE targeted the ORIGINAL TEXT
unconditionally (the ce_kind knob never reached it), so none of its
results were valid even as baselines — task-supervised runs wearing a
distillation label. teacher_censored is RESTORED to its original
definition (stationary teacher-stream, fully parallel, no window, no CE
— the drift entered at fe3201d for "like-for-like" comparability).
Refusal guards make both states unrepresentable: the expunged schedule
name raises; teacher_censored + tail knobs raise.

### THE CONFOUND STRUCK TWICE (final-hours ledger correction, 2026-07-05 ~15:30)
The tail_ce_kind default flipped mid-campaign (04:45). FIRST STRIKE: the
05:07 lw_q_pp2 repro silently inherited teacher_kl — its 0.837 / 96.5%
teacher-forced accuracy was the last-3% fingerprint, not a parallelism
defect (the hook-crossing gradient hypothesis was unit-tested and
REJECTED; honest repro → Law 10, closed 2026-07-10). SECOND STRIKE:
every final-slate arm cloned from the crown's config (which never pinned
the knob) also ran teacher_kl: s43, slide6pure, slide8disj,
q_ch8_slide8pure, thinkslide, slide8pure_1p7b, and the xs spectrum.
Consequences, honestly:
- C2-35 RETRACTED as stated (→ RESOLVED 2026-07-10, verdicts below).
- Relabels: slide6pure → k6-KL point (0.838, CLEAN 3.5% — last-3% at
  k=6); s43 → slide8kl seed-43 replication; ch8crown → ch8-KL (0.758
  flat — last-3% ON PROSE, mildly softer collapse); thinkslide →
  think-KL (0.858 — premise condition); slide8pure_1p7b → slide8kl-1.7B.
- The crown's seed claim reopened (→ CLOSED 2026-07-10: replicated,
  verdicts below).
- Tooling fix (this cannot recur): tail_ce_kind code default is now an
  UNSET sentinel; the validator refuses any windowed run without an
  explicit choice; base.yaml carries the doctrinal default EXPLICITLY;
  all crown-family + spectrum configs pin task_label. 89/89 tests.
Lesson upgraded: "defaults are experiment variables" is now ENFORCED,
not remembered. Both confounds produced valid science (the last-3% law
gained ~7 independent replications) only because the config dumps made
them detectable — the dump IS the lab notebook; the sentinel makes it
sufficient.

### Inheritance verdicts read 2026-07-10 (C3 queue item 0)
- **Seed claim REPLICATED**: lw_r_s43_pinned CER 0.0076 / line-exact
  0.991 / intrusion 1.5% (n=200) — matches the seed-17 crown
  (0.007/0.993/2.5%). Two seeds now carry the crown recipe.
- **C2-35 RESOLVED**: lw_r_disj_pinned CER 0.023 / intrusion 7% /
  non-destructive verdict — pinned disjoint windows recall AND stay
  clean; the 0.810 collapse belonged to the teacher_kl confound.
  Sliding overlap still wins on both axes; overlap is an optimization,
  not a requirement.
- **PP2 blocker CLOSED** (Law 10 updated in place): lw_q_pp2fix CER
  0.011 / line-exact 0.988; trainer certified under pipeline_split
  against single-device references (certs/pp2).
- **xs 1.7B spectrum**: recall trend holds (slide2 0.043, slide4
  0.014; fisher fails at 0.861 with 26% intrusion — loss-safety at
  1.7B) BUT intrusion stays high across the spectrum (22.5-39.5% vs
  0.6B crown 1.5-2.5%): cleanliness at 1.7B is NOT yet reproduced —
  candidate C3 question (anchor breadth? window/params-per-item
  scaling?). Verdict numbers in runs/xs_*/eval/destruction.json.
- **lw_r_crown17_pinned NEVER RAN** (empty dir): its config YAML was
  deleted by the 2026-07-05 purge before the scheduler reached it, and
  the crown recipe's task_label readout no longer exists in this
  branch's trainer — reconstructing it would reintroduce a
  reference-text training term the branch law forbids. OWNER DECISION:
  port under an explicit ablation flag, run it in ../selfupdate_kd, or
  drop the 1.7B mimicry arm.

## C3 queue

0. DONE 2026-07-10 — inheritance verdicts read (section above).
1. Teacher-stream k-windows (storage-side; docs/windows.md taxonomy).
2. Premise-gated thinking teacher_kl (carry the passage in the thinking
   TEACHER sequence, or premise-gate per item — the C2-32 fix).
3. Qwen3.6-27B bridge grid + Gemma4-E4B as C2modern-arm-0
   (embed-scaling adapter prerequisite — see ladder notes below).
4. Wide-channel ragchannel (hold labels, boost passage exposure — the
   discriminating version of C2-33).
5. DONE 2026-07-10 — trainer refactor (docs/runtime.md; certify gate).
6. Reincarnation.
7. DONE — intrusion prompt set grown to n=200 (crown 2.5% ± 2.2).
8. DONE 2026-07-10 — evaluate.py --layer-residuals.
9. NEW — 1.7B cleanliness: the xs spectrum recalls but runs 22.5-39.5%
   intrusion vs 0.6B's 1.5-2.5% (anchor breadth? window/params-per-item
   scaling?).

Pending OWNER DECISION: lw_r_crown17_pinned (see inheritance verdicts).

## C2MODERN LADDER (2026 generation — scouted + pin-verified 2026-07-04)

All configs load under transformers 5.12.1 / kernels 0.12.0 (verified —
no stack upgrade). The C1/C2 Qwen3 ladder stays canonical for matched
comparisons; C2modern is the adoption path, entered via validation arms
that rerun the final recipe on a 2026 base.

| tier | model | shape | fits | role |
|---|---|---|---|---|
| ablation | Gemma 4 E2B / **E4B** | dense 35L×1536 / 42L×2560 | 1 card, cheap | new mechanics workhorse (replaces 0.6B/1.7B tier) |
| mid | Gemma 4 12B | dense 48L×3840, unified multimodal | 1 card LoRA | single-card quality tier |
| MoE-fine | **Gemma 4 26B-A4B** | MoE 30L, **128 experts** | 2-card / FP8 1-card | router-selective consolidation at 4× gpt-oss resolution |
| MoE-fine | GLM-4.7-Flash | MoE-lite 47L, 64 experts | 2-card | third family for generality |
| bridge | **Qwen3.6-27B** (+FP8) | dense 64L×5120, untied, multimodal tower | 2-card bf16 / 1-card FP8 / 1×H100 | the parallelism+quantization grid (owner's plan) |
| MoE-main | **Qwen3.6-35B-A3B** | MoE 40L, **256 experts top-8** | 2-card | C3 workhorse; finest router resolution |
| x-family scale | Gemma 4 31B | dense 60L×5376 | 2-card | dense scale point vs Qwen3-32B |
| C4-class | Llama 4 Scout / DeepSeek V4 Flash / gpt-oss-120b | 109B-A17B / 284B-A13B / 120B | 4-card FP8 / H100 node | the person tier |

Known adapter work before first C2modern arm (fail-loudly path,
docs/scaling.md): (a) Gemma applies the sqrt(hidden) embedding scale in
model.forward, NOT inside embed_tokens — BlockStack.embed must replicate
it or every trajectory is off by ~40×; (b) Qwen3.6/Gemma-12B multimodal
composites put the text tower off model.model.* — BlockStack +
_pp_device_map path adapter; (c) template pieces re-verification per
family (chatfmt fails loudly). Selection: **E4B = C2modern-arm-0**
(single-card final-recipe validation), then 27B bridge grid, then
35B-A3B as C3 default.

### Parallelism status (0.6B, seq 600, training hot loop, quiet pair)

single 57.9 ms/item · PP2 61.4 (+6%) · TP2 99.7 (+72%). PP2 training is
certified (Law 10; certs/pp2). TP2 runs mechanically through the block
walk (tp_plan="auto", no DTensor surgery) but is probe-only by policy —
correctness unvalidated. At 0.6B the collectives dominate (+72%); PP2's
+6% confirms activations-across-PCIe is cheap at batch 1. The 27B bridge
is where TP's fat matmuls would amortize (the `scripts/parallel_bench.py`
harness named here was never populated in this checkout — pre-existing
dangling reference, noted 2026-07-23). offload_adam: full-FT 4B at 2.3 s/item;
streamed pinned paging (2026-07-10) cut step overhead 2.65x at 0.6B.

## Lain · chapter II storage capacity (2026-12-01)

The independent [Lain experiment](lain/README.md) calibrates scratch GPTs by context length, hidden width, and depth. The verse-preserving Part I, chapter II corpus has 3,696 Qwen3 tokens. Nine tokens are necessary and sufficient for an unambiguous successor at every position. The eight-token control reached the predicted minimum of three errors.

The first matched slice verified full BOS-to-EOS recall at context nine, width 48, and one Transformer layer (80,208 parameters, perplexity 1.001899). The broader sweep is running through depth 128. Local results and plots refresh under `lain/runs/`.

Refinement at context nine reached the same storage criterion with width 24 and two layers (40,200 parameters, perplexity 1.001771). The saved model replayed the full chapter on CPU. A separate stricter trial reached perplexity 1.0000447 with width 96 and one layer, with maximum token loss of 0.0002064 nats against its 0.0001-nat limit.

The matched 4,000-step sweep also passed at width 48 for contexts 9, 18, 36, and 72 with one or two layers. Width two and one layer missed at least 3,457 targets in the GPU trials. The 256-token vocabulary change remains conditional on a successful width-two, one-layer trial.

### Longer budgets (2026-12-02)

The 30,000-step wave reduced the smallest verified model to width 20, two layers, and 31,580 parameters at context nine. It passed at step 10,500 with perplexity 1.000737691. Width 24 and one layer reached perplexity 1.000438754 with one token error. The extended width-two run still missed 3,457 targets.

The detached overnight queue is scheduled through 08:00 CET, after the 30,000-step wave. It includes a 60,000-step one-layer retry, second-seed verification, smaller widths, 96- and 128-layer probes, and a 0.00001-nat confidence target. Reports refresh in `lain/runs/chapter2-overnight-frontier/`.

### Exact context grid through 128 layers (2026-12-02)

The full grid crosses contexts 16, 32, and 64 with widths 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, and 256 and depths 1, 2, 4, 8, 16, 32, 64, 96, and 128. The 297-trial plan begins with width 64 and depth 128 at all three contexts. It has priority over the narrower context-nine refinements. The detached run uses the 4,000-step matched budget and the 08:00 CET cutoff. The coverage and measured frontier refresh under `lain/runs/chapter2-shape-frontier/`.

The context-nine one-layer retry passed at width 24 with 33,192 parameters and perplexity 1.000066404. A 30,000-step width-16, two-layer run is the smallest positive point by parameter count so far, at 23,728 parameters and perplexity 1.001045490. The width-96, one-layer confidence run passed the 0.0001-nat cap with perplexity 1.000021626.

### First Chapter II research note (2026-12-02)

The morning snapshot records the exact context bound, measured width and depth slices, and an intervention that withholds the older prefix. [Research note](lain/notes/chapter2-first-results.md) · [PDF](lain/notes/chapter2-first-results.pdf)

The exact grid and a parallel 12,000-step sweep continue through 16:00 Madrid time with hourly monitoring. Both record metrics and results with checkpoint writes disabled.

### Chapter II noon progress report (2026-12-02)

The noon report records the change since the morning snapshot, the smallest passing models, and the width-64 results through 128 layers. [Progress report](lain/notes/chapter2-noon-progress.md) · [PDF](lain/notes/chapter2-noon-progress.pdf)

The exact grid and a parallel 12,000-step sweep continue through 16:00 Madrid time with hourly monitoring. Both record metrics and results with checkpoint writes disabled.

### Chapter II contour report (2026-12-02)

The 17:00 report plots hidden width against depth for each of the three contexts. It identifies the observed passing frontiers and the registered points still awaiting results. [Contour report](lain/notes/chapter2-evening-contours.md) · [PDF](lain/notes/chapter2-evening-contours.pdf)

The report uses the outcomes available after the 16:00 Madrid time cutoff.

### Carry-forward depth refinement (2026-12-02 and 2026-12-03)

The 17:00 report includes one hidden-width by depth plot per context. The 4,000-step grid ended with 270 of 297 results and 47 passes. The two 12,000-step recipes returned all 45 results and 40 passes. Width 20 with two layers passed at all three contexts. The first new refinement trial at context 16, width 20, and four layers passed at step 5,500. [17:00 report](lain/notes/chapter2-evening-contours.md)

- Begin at context 16 with the measured two-layer width of 20. At each depth in 4, 8, 16, 32, 64, 96, and 128, try the smallest passing width from the preceding depth first. Probe narrower widths after a pass and look for a wider passing point after a miss. Carry the smallest observed passing width into the next depth. If the slice yields no passing point, carry the previous passing width forward as the next starting point.
- At each depth, bracket the observed boundary using measured outcomes at admissible even widths. Width must divide evenly across the GPT's attention heads. A budget-exhausted trial remains tied to its recipe and seed. The unmeasured shapes between observations remain open.
- Use seed 17, batch size 128, a cap of 12,000 steps, and the same exact greedy-replay and maximum token loss criterion. Use peak learning rate 0.003 through depth 32 and 0.0015 at depths 64, 96, and 128, where the previous deep sweep used that rate. After context 16, run separate ladders for contexts 32 and 64, then test passing widths with seed 41. The remaining width-256 trials in the 4,000-step grid come after the refinement runs.

The GPU runs one trial at a time through 18:13:55 Madrid time on December 3. Checkpoint writes are disabled. Hourly summaries are in `lain/runs/chapter2-refinement-hourly.md`, and `lain/runs/chapter2-depth-refinement/ladder.jsonl` records each depth's tested widths and the width carried forward.

### Longer runs in the depth refinement (2026-12-02)

At context 16, the smallest sampled passes in the 12,000-step brackets were width 16 at four and eight layers, width 14 at 16 and 32 layers, and width 18 at 64 layers. The width-16, 64-layer trial had zero token errors but a worst-token loss of 0.012380 nats. At 96 layers, width 18 passed at step 10,000. These near-cap outcomes motivated a longer step budget for narrowing the deeper models.

After the in-flight context-16, 96-layer, width-16 trial finishes, new searches at depths eight and above use 24,000 steps. The resumed ladder starts at depth 96 with the width-18 anchor from depth 64. Completed 12,000-step brackets remain in the record and supply the carry-forward starting widths. The first four-layer brackets at contexts 32 and 64 still use 12,000 steps. Each seed-41 replicate uses the same step cap and learning rate as its seed-17 passing bracket.

The 24,000-step recipe starts from the same seed and spreads cosine decay over the longer schedule. The old and new results therefore track distinct recipes. The threshold stays at zero token errors, exact greedy replay, and maximum token NLL at most 0.01 nats. The original 18:13:55 Madrid cutoff on December 3 still governs the queue.

### Finished depth brackets and parameter-count search (2026-12-03)

The carry-forward refinement returned 84 outcomes and 54 passes. All 21 depth brackets have measured passes. Width 12 passed at 128 layers in all three contexts. Width 10 passed at context 64 and 32 layers. Seed 41 reproduced 19 of the 21 passing points. The two remaining seed-41 trials had zero token errors but exceeded the loss cap. The separate seed-53 trial passed at context 16, width 12, and 128 layers.

At the 13:05 Madrid snapshot, the 4,000-step grid had 293 of 297 results and 55 passes. The width-256 trials remain first in the running queue. After that queue exits, the GPU turns to parameter counts below the existing minimum of 23,728, starting with context 9. The first three trials use width 14 at two layers, width 12 at four layers, and width 10 at eight layers. Each has between 20,090 and 20,830 parameters. Subsequent trials probe smaller widths and check selected shapes at contexts 16, 32, and 64.

The new trials use a 60,000-step cap, peak learning rate 0.003, batch size 128, and the same exact replay criterion. The smallest passing shape below the current minimum gets a second seed if time permits. The 60,000-step schedule is a distinct training recipe. The run retains metrics and outcome records with checkpoint writes disabled. The original cutoff remains 18:13:55 Madrid time on December 3. Hourly updates track the wide grid and this search in `lain/runs/chapter2-hourly-report.md`.

### Final overnight run and report (2026-12-04)

Before the final overnight run, the smallest exact replay had 20,090 parameters at context 9, width 14, and two layers. Seeds 17 and 41 both passed under the 60,000-step recipe. At the same context and cap, width 12 and four layers passed at 20,196 parameters. Width 10 and eight layers reached zero token errors but stopped above the maximum-token loss threshold at 20,830 parameters.

Two guarded lanes run through 10:00 Madrid time. One compares depth–width pairs near 20,000 parameters at the nine-token context floor. The other tests narrow shapes at contexts 16, 32, and 64. Both use the same pass criterion, omit model checkpoints, and record their 120,000- and 240,000-step recipes separately. Selected probes repeat on seed 41. The hourly report is `lain/runs/chapter2-final-night-hourly.md`.

After cutoff, the final Markdown and PDF report will use the completed outcomes and identify any registered shapes still awaiting an outcome. It includes a width–depth plot for each context, the measured parameter profile, and the exact gzip comparison. The public commit is verified before the research catalogue entry is updated.

The context-16 lane starts each depth with the smallest integer width that supplies at least 16,000 parameters, and queues narrower probes after these anchors. The depth-96 anchor is width 4 with 24,360 parameters. The separate width-2 depth-96 probe has 7,572 parameters and a 24,000-step diagnostic cap.

The wider-context lane also checks for delayed prefix robustness. Its separate context-64 probe trains two layers at width 12 through a 240,000-step recipe and repeats held-out prefix-swap and suffix-nine evaluations after full-context recall. The final report records the trajectory separately from the parameter-count search.

### Final Chapter II results (2026-12-04 snapshot)

The 10:00 Madrid snapshot records 566 outcomes and 212 verified passes. The smallest observed pass has 16,100 parameters at context 32, width 10, and four layers. Seed 17 passed at step 113,000. Seed 41 reached zero token errors but stopped above the maximum-loss cap. The smallest verified two-seed shape has 16,728 parameters at context 16, width 12, and two layers.

The context-64 probe first replayed the full chapter exactly at step 165,000. At step 240,000 the full-context error count was zero, and suffix-nine and swapped-prefix errors were 3,379 and 3,171 out of 3,634 positions. These interventions showed no sustained late improvement. The planned width-2, 96-layer diagnostic had no recorded outcome by the cutoff.

[Final report](lain/notes/chapter2-final-report.md) · [PDF](lain/notes/chapter2-final-report.pdf) · [Outcome table](lain/notes/chapter2-final-results.csv) · [Prefix trajectory](lain/notes/chapter2-final-prefix-metrics.csv)

## One 12 GB card: larger models, less harm, and experts (from 2026-12-25)

Branch `paper5`, one RTX 3060. The results so far are in [paper 5](paper/paper5_room_after_all.md). The programs in
[`c/`](c/README.md) do the sweeps without Python; one block of the model is on the card at a time, so the model's size is
limited by the disk.

### Goals (owner, 26 December 2026)

1. **Now:** go up step by step to the largest model that this card can run at all, and show that it can be taught here too,
   where the usual methods cannot. (That is true of the usual tools, which keep the whole model on the card. Since December
   2026 there is a report that moves the layers to the card at every step and so tunes adapters even on Qwen3-32B with
   7.3 GB of card memory; see "The ladder". What is particular here: a layer comes once, and learns in full resolution.)
2. **Then:** take a model that runs here only with rounded weights, teach every block in full numerical resolution, and
   round it again.
3. Other uses beside that, for instance memories as modules for such models.
4. **In the long run:** models that change their weights as the conversation goes on, while chosen parts of the conversation are deleted from the prompt ([in more detail](#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026)).

### Goal 4 in more detail: a model that changes while it speaks (28 December 2026)

A model in use fills its prompt, with the conversation, with documents and with the results of its tools. The prompt has an end, and every word in it costs time and memory in each answer. The long-range goal is a steady flow from the prompt into the weights: the model goes on speaking and working, chosen parts of its history are deleted, and the weights
take over what these parts did for it.

![The teacher reads the whole history, the student a history with chosen gaps](paper/figs/long_range.svg)

**Teacher and student.** Both are the model as it is at this moment. The teacher reads the whole history, the student the same history with chosen parts deleted. On all words that both read, each layer of the student learns to put out the teacher's state, with its own loss as in every lesson here. So the need to learn is measured. Where a deleted part made
no difference to the words after it, both agree already and nothing has to be learned. Where it made a difference, that difference is the lesson.

Much of it exists. In `sweep` each word that the student reads points to a word of the teacher's prompt (`seen` in [`sweep.c`](c/sweep.c)). Today the student reads the beginning and the end; a history with gaps is the same map with more pieces. And `say --turns 3 --listen 8 --diary FILE` is a first form of the whole: three exchanges stay in the prompt, and what
the model found worth remembering lives on in the weights only.

**What is deleted?** This choice is the new part. Most measures for it are at hand:

| Choice | Measure | What speaks for it |
|---|---|---|
| the oldest parts first | place in the history | the simplest rule, with which all others are compared |
| by what is read | the attention that later words pay to a part; the sums for the rounding contain it already | what is read often has to go into the weights before it is deleted, what nobody reads can go without a lesson |
| by the difference it makes | delete a part on trial: what do the layers lack on the words after it? | tells directly how much there is to learn |
| by surprise | how unlikely the words of a part were for the model | what it knew before need not be written again |
| by kind | rules, facts, corrections, texts to keep word for word, results of tools, small talk | rules and corrections matter longest, results of tools mostly serve once |
| by chance | other gaps in every pass | keeps the student from relying on any single part, as varied requests do for a recitation |

**When does it learn?** There are three rhythms, and each has been tried by itself:

- *While it speaks:* one equation for each half of each layer, about 40 seconds for a passage in Qwen3-4B, a few seconds for a single fact in the smallest model.
- *In a pause, the nap:* one equation for everything that was told, from the weights without it. In Qwen3-14B 24 facts take 8 minutes, and an earlier lesson stays word for word.
- *In the background:* training steps for single layers. On the teacher's states the layers learn independently of each other, so a layer can learn whenever the card is free, in any order, and stop at any moment. One pass of equations from below joins them (["All layers at the same time"](#all-layers-at-the-same-time-joined-by-equations-28-december-2026)).

**What does it learn on?** The later turns of the conversation are the best material, for there the deleted part was used. Where it has not been used yet, the model asks itself, as it does now with told facts. And what stands in front has to vary: other parts of the history, other conversations. The sealed exam has shown what happens otherwise.

**How strongly?** One would expect that a memory is stored the more strongly, the greater the impression it made, and not only the more often it was repeated (our idea of 29 December 2026). The impression can be measured here, without any output word: read the conversation once with a message and once without it, and take the
distance between a layer's two states on the words that come later. This distance is what the layer has to learn anyway. So far two things level it out. A lesson goes on until every text sits, and Adam's steps are equally long after a dull conversation and after a striking one. An experiment for it stands at the end of this section.

**What can go wrong, and what there is against it.**

- *Drift.* The teacher changes with the weights, and the errors of one round would become the targets of the next. So the text of the deleted parts stays in a diary on the disk, and from time to time everything is solved again from the original weights. The diary is the memory that counts, and the weights are its quick form.
- *Room.* A word that shall stay exactly as it is uses up one of the directions that can enter a matrix, 17,408 in an MLP of Qwen3-14B. So facts are merged, only what is asked for stays word for word, and forgetting belongs to the plan.
- *Words that the student cannot know.* If nothing in the remaining history points to a deleted part, no state can be asked for that depends on it. The rule of the names holds here as well: the teacher's state is the target only from the word on that brings the part to mind.
- *Text that must not be learned.* A document or a web page in the prompt could write itself into the model. Each part needs a mark of where it came from, and only what is allowed enters the weights. The user can see the list and strike things from it (`/facts`, `/forget`).
- *Harm.* Ordinary text is a part of every loss and every equation, as before.

**How is it measured?** Three runs of the same conversation: with the whole history, with the deleted one, and with the deleted one after learning. Compared are the answers to questions about the deleted parts, and how far the predictions in the turns that follow are from the teacher's. Then what earlier memories and common knowledge have lost, and how many seconds of
learning replace how many words of the prompt.

**A first experiment.** Qwen3-0.6B or 1.7B reads a conversation of forty turns, in which the 24 facts of [`told.jsonl`](data/facts/README.md) are scattered among small talk and half of them are used later on. A third of the history is deleted, chosen in four ways: the oldest parts, the least read ones, those that make the smallest difference, and by chance. The student
learns on the turns that follow, in each of the three rhythms. Then come the 72 questions about the facts, those that were used in the conversation and the others apart. 
**Before it, a sharper one: two worlds** (designed by GPT-6.3-Astra, 29 December 2026). Can something that stood only in the deleted part change the answer to a new question? 24 shipping routes form twelve pairs with similar names, Heron North and Heron South for instance, and each has a destination. In the second world the two destinations of every pair are
exchanged, and everything else is the same. A conversation of eight exchanges gives one route its destination, talks about other things, gives another route its destination, and ends with a request that needs the first one. The student gets this conversation without the two messages about destinations, and the lesson stops before the answer. So the student reads the same words in both
worlds, with no destination among them, and only the teacher's states differ. Then come new questions. What counts is the *switch*: a question that is answered rightly in both worlds, by the two models that learned in them. An untaught model cannot switch at all. If the model with the whole conversation gets at least 32 of 48 pairs right, and the taught one less than a fifth of those and
hardly more single answers than the untaught model, this first construction has failed. [`worlds.sh`](paper/paper6_programs/worlds.sh) runs it. It has been tried in pieces, and the experiment is still to come. Astra expects 14 switches of 40.

Three things follow for the design:

- Two histories may look the same to the student and ask for two different states. The best answer is then the middle between them, and a quarter of their squared distance remains. So a row may be asked for the teacher's state only where the remaining words tell which history it is, and that has to be judged anew after every gap.
- The gaps are closed, as in a model that really goes on with a shorter history. What the model holds in its quick memory (the cache) is computed anew after each deletion, for it still carries traces of the deleted part.
- Drift has a small test of its own: the same fact is deleted and learned once, twice, four times and eight times, and compared with one solution from the original weights.

**After that: impression beside repetition** (planned on 29 December 2026). People recognise a picture that moved them after a single showing (90%) nearly as well as a neutral one after four (93%; after a single one 74%; [Ferrari and others](https://doi.org/10.1093/scan/nss081), 27 people). Our lessons work the other way. With the same number
of repetitions they lose the most surprising words first: in 54 of 57 failing texts exactly one word was wrong, and in the median 418 other words seemed likelier to the untouched model (["What a student cannot know yet"](#what-a-student-cannot-know-yet-28-december-2026)). More weight for the words where a layer lacks most repaired much of
it. With `--focus 1` the student recited 235 of 256 texts in place of 199. Of 72 questions about told facts it answered 56 in place of 47, and 46 when the same weights went to other words by chance. With twice the room (rank 128) nothing was left to gain. All this is Qwen3-0.6B, one run each. So such weights seem to help where room or time is
short.

*A first measurement, without any lesson* (by GPT-6.3-Astra, 24 routes in three conversations each, [`impression.py`](paper/paper6_programs/impression.py), [its output](paper/paper6_data/impression.txt)). An early draft in the conversation gives a route its destination. Later a message contradicts the draft, or confirms it, and this message is deleted. How far do the states on the
later words move? The table compares with a calm message that contradicts the draft (medians over the 72 cases, mean of the 28 layers; first Qwen3-0.6B, then 1.7B):

| On which later words? | "URGENT!!!" above it | "Correction of error:" above it | told twice | another notice of the same length, then told once | it only confirms the draft | the part that is the destination | the part that is the heading |
|---|---|---|---|---|---|---|---|
| small talk behind the message | 0.85, 0.96 | 0.95, 0.82 | 1.15, 1.22 | 1.25, 1.27 | 1.00, 1.00 | 0.11, 0.12 | 0.67, 0.76 |
| the request, behind the route's name | 0.80, 0.72 | 0.79, 0.66 | 1.19, 1.16 | 1.20, 1.16 | 1.00, 1.00 | 0.19, 0.17 | 0.82, 0.79 |
| the last word before the answer | 0.98, 0.94 | 1.03, 0.96 | 1.25, 1.18 | 1.19, 1.16 | 0.80, 0.73 | 0.80, 0.78 | 0.38, 0.35 |

The last two columns are distances between two full readings that differ in the destination only, or in the heading only. Four things follow:

- A loud heading leaves no deeper trace, at least in these two small models. On the later talk most of the trace belongs to the tone and to the message being there at all.
- The fact itself shows at the last word before the answer, and there from about layer 20 of 28 on. So this is where its impression has to be measured.
- Telling it twice adds hardly more than any other message of the same length.
- The old guess counts. On the line from the other destination to the right one, a message that contradicts the draft moves the last layer more than twice as far as one that confirms it, and still ends less far on the right side: from -0.29 to +0.41 in the 0.6B, against +0.31 to +0.62 (0 is the middle, and the unit is the distance between the two); in the 1.7B from -0.31 to +0.43, against +0.36 to +0.62.

So the strength should follow the *surplus*, what is still missing to overcome the old guess. In the simplest case, one equation and a word whose input resembles no other, a fact comes back if *s n / (n + c)* is larger than *d*. Here *s* is how far the message moves the state towards the new fact, *d* how far the old guess has to be moved, *n* the
number of repetitions times the weight, and *c* the pull of the ordinary text. Where *s* is not larger than *d*, no number of repetitions helps. A doubled *s* does the work of *2 n c / (c - n)* repetitions: at least twice as many, and from *n = c* on more than any number.

The experiment uses the programs of the two worlds, once these have shown that anything passes at all:

1. *Lessons that are too short on purpose*, with equal weights. Each of 96 routes has a destination of weak impression in one world and of strong impression in the other, measured before the answer and in other wordings than those of the lesson. The old guesses are balanced. A third of the routes each is told in one, two and four conversations. The student
reads the same words in both worlds. How many repetitions is a doubled impression worth? If it is less than a tenth more, impression has no use here.
2. *Kinds of weights:* equal; by the impression, with one number for all layers or with one for each layer; the same weights at other facts, as a control; and without a fixed sum, so that a dull conversation writes little. All are compared at the same harm to ordinary text. If the weights at other facts do as well, the idea has failed.
3. *In the talking model:* what makes a strong impression is written at once, by one equation. Weak ones wait for the nap, where several of them add up. The weakest are forgotten with their words.

Predictions, written before any lesson. For two conversations and equal weights Astra expects 33% of the strong facts and 25% of the weak ones, and a doubled impression to be worth 1.6 repetitions. We had expected the opposite for facts that surprise, 45% against 55%. With weights by the impression she expects 31% of all facts in place of 25%, and 24%
with the same weights at other facts.

*What is known.* Equal strength for everything has been found to spoil learning while reading: [Wu and others](https://arxiv.org/html/2610.36794) write each piece of a long document into the weights as strongly as it bears on the question, which they read off the model's output. [Han](https://arxiv.org/html/2606.26806) writes only what surprises
and matters for the goal, two or three times in 200 events, with random choices as the control. Unlikely facts also leak more: the less likely a key word was before, the more it turns up afterwards in answers where it does not belong ([Sun and others](https://arxiv.org/html/2504.09522)). A strength taken from the change in the hidden states, in each
layer, did not turn up in our search. Two cautions remain. The loud is often unimportant, and a web page that shouts must not write itself deeper into the model than others. Whether later turns needed a message is a better witness.

### The ladder

The usual methods keep the whole model on the card. The two middle columns are the smallest amounts of card memory that
[Unsloth's documentation](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md) gives for
them, by the number of parameters. On 12 GB they stop below 8 billion parameters in full resolution, and near 14 billion on
4-bit weights. For Qwen3-30B-A3B the same documentation names [63 GB](https://unsloth.ai/docs/basics/faster-moe.md) in 16
bits and [17.5 GB](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune) in 4 bits, and the first of these
pages advises against the 4-bit way for models with experts. So this model, taught here with 5.7 GB, is the first on the
ladder that neither usual method reaches on a 12 GB card. Such runs are not made here (see the standing order in `AGENTS.md`).

Other systems keep the model in main memory or on SSDs and move every layer to the card and back at every training step.
They reach much larger models, with much more main memory: [LoHan](https://arxiv.org/html/2403.06504) fits the tuning of all
weights of a model with 175 billion parameters on an RTX 4080 (16 GB) with 256 GB of main memory,
[SlideFormer](https://arxiv.org/html/2603.16428) Llama-3.1-8B on an RTX 4080 with 128 GB, and
[KTransformers](https://github.com/kvcache-ai/ktransformers) names one RTX 4090 (24 GB) for LoRA on Qwen3-30B-A3B, and 5.5 GB
of card memory with 30 GB of main memory for DeepSeek-V2-Lite (14 billion parameters, experts). For adapters this road goes
lower: [Mandal and others](https://arxiv.org/html/2612.03585) (December 2026) tuned adapters on Qwen3-32B in 4 bits with a peak
of 7.3 GB of card memory, on a card with 24 GB, and [Makazhan](https://doi.org/10.5281/zenodo.21918325) on a model of 8 billion
parameters on a laptop card with 4 GB. (Until 28 December this page knew the first three only, none of which names a card with
12 GB or less, and that left a wrong impression.) Their price is the traffic: a lesson for Qwen3-14B took 5 times as long as with the whole model on the card. The
machine here has 12 GB on the card and 30 GB of main memory, and a block visits the card once for the whole lesson.

| Model | Weights in 16 bits | Usual method, 16 bits | Usual method, 4 bits | Block by block, measured | Status |
|---|---|---|---|---|---|
| Qwen3-1.7B | 4.1 GB | | | 1.8 GB | 32 of 32 passages, benchmark 52.3 (untouched 52.3) |
| Qwen3-4B | 8.0 GB | | | 10.6 GB with Python | 32 of 32 passages, benchmark 59.0 (untouched 58.0); to be repeated in C |
| **Qwen3-8B, taught in full, then in 4 bits** | 16.4 GB | 22 GB | 6 GB | **3.8 GB** | **29 of 32 passages (99.86% of the tokens), benchmark 60.0 (63.0 untouched and not rounded)**, 26 December |
| **Qwen3-14B, taught in full, then in 4 bits** | 29.5 GB | 33 GB | 8.5 GB | **8.0 GB** | **32 of 32 passages from 4-bit weights, benchmark 68.7 (69.3 untouched and not rounded)**, about 3.5 hours, 26 December. Its upper 20 layers were trained; with all 40, on 27 December, 32 of 32 and 69.0 ("Lessons for all layers" below) |
| **Qwen3-30B-A3B**, experts | 61 GB | 63 GB | 17.5 GB, not advised | **5.7 GB** | **32 of 32 passages, benchmark 63.3 (untouched 63.7)**, 92 minutes, 26 December |
| **Qwen3-14B, 32 other passages in eight settings, rank 128, in 4 bits** | 29.5 GB | 33 GB | 8.5 GB | **10.6 GB** | **31 of 32 passages with the request of the lesson, 30 after new greetings, 21 under new system prompts, 7 after another question, none in quite other words (sealed exam); benchmark 69.0 (69.7 untouched)**, all 40 layers, 3 hours and 21 minutes, 28 December |
| **Qwen3-32B, taught in full, then in 4 bits** | 65.5 GB | 76 GB | 26 GB | **11.7 GB** | **29 of 32 passages written freely from 4-bit weights, 232 of the 256 texts of its lesson (each passage in eight settings; the teacher 249)**, all 64 layers, 6 hours and 49 minutes, 28 December. In settings that were never taught, of 8: request in other words 8, after a greeting 6, another system prompt 5, after another question 0. Its damage tests have not been run |
| **Qwen3-32B, all weights of all 64 layers, then in 4 bits** | 65.5 GB | | | **11.7 GB** | **32 of 32 passages written freely from 4-bit weights, 248 of the 256 texts of its lesson (the teacher 248); benchmark 70.3 (70.7 untouched)**, 8 hours and 42 minutes, 29 December. In the new settings of a sealed exam 113 of 160, after another question 16 of 32 ([more](#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026)) |

Each step is judged by the same things: does it recite, what does it still do otherwise, does it answer new questions, how
much of the card did the teaching take, and does the taught model run on this card with its memory on.

Qwen3-30B-A3B kept 45 of 47 facts and all of its reading and copying tests. ("Kept" here and below: both the untouched and the taught model give one of the accepted answers, which are right answers of several untouched models. Until 28 December
we had written "word for word as before", which is true for copied sentences only.) Its Spanish suffered: of the first
chapter of *Don Quijote* it guesses 39% of the next words with the memory on, 47% without. The ordinary text in the lesson
was English. The next runs have Spanish in it as well.

For the second goal `sweep --bits 4` teaches a block in full, puts the change into its weights, rounds them in llama.cpp's
form Q4_0, and lets the next block learn on what the rounded one puts out. So the next block repairs the rounding too. The
first test is SmolLM2-135M with 32 passages and 400 steps per block:

| SmolLM2-135M | Passages recited | Tokens right | Benchmark (untouched 41.0) |
|---|---|---|---|
| in full resolution | 19 and 21 of 32 (two runs) | 99.4% | 38.7 |
| taught in full and rounded at the end | 0 | 81.1% | |
| rounded inside the sweep, `--rule scales` | 8 | 98.3% | 36.3 |
| ... `--rule feedback` | 16 | 99.1% | 38.0 |
| **... `--rule refit`** | **27** | **99.8%** | **41.0** |

`feedback` rounds a matrix column by column, and every column makes up for what the others got wrong in the products with the
inputs (GPTQ). `refit` also fits the last matrix of the block once more, by a ridge equation, to what the block still lacks
after the other six are rounded. So a 4-bit memory now recites more than the one that was trained in full resolution without
such a fit. The fit helps in full resolution too (`--finish 256`: the correction joins the adapter with rank 256): after the
same 400 steps the memory recites **28 of 32** passages instead of 19 or 21 (two runs). It does not replace the training: with
200 steps and the fit it recites 4, with 100 steps none. The fit costs a little: in unseen English prose the divergence rises
from 0.089 to 0.102, and in Spanish, which is not in this ordinary text, 57% of the next words stay the same instead of 65%.

The same adapters, merged and rounded a second time, give 26 passages and a benchmark of 39.0 with `refit`, but 5 passages with
`feedback`. The later blocks had learned to repair the errors of the first rounding, and the second one made others. The refit
finds its repair anew each time. The difference between 41.0 and 39.0 shows how little two points mean here.

How hard should the fit be held back (`--ridge`), and the feedback (`--damp`)? Both are shares of the inputs' mean square. In
SmolLM2 a lesson with 0.01 for both recites 27 passages and moves unseen prose by 0.198 (KL). With 0.3 for both it is 24
passages and 0.159, with a ridge of 1 it is 21 and 0.153. Large models have few tokens of ordinary text for each unknown, about
8 in Qwen3-14B. With so few, rounding alone costs SmolLM2 0.105 with the small values and 0.078 with 0.3. So the large models
get 0.3.

What does rounding cost an untaught model? In unseen prose, with the four rules:

| SmolLM2-135M in 4 bits, nothing taught | Same next word | Divergence (KL) | Loss (untouched 3.519) |
|---|---|---|---|
| `plain`, the rule of Q4_0 | 71.6% | 0.263 | 3.730 |
| `scales` | 76.4% | 0.162 | 3.652 |
| `feedback` | 79.8% | 0.122 | 3.589 |
| `refit` | 83.8% | 0.082 | 3.581 |

The rounded model is one file of 60 MB, which `say --packed` runs. It recites the same number of passages from there.

**The first word (27 December 2026).** In the lesson for all 36 layers of Qwen3-4B, ordinary text was suddenly moved much more in the layers 8 to 10:
4.5, 11.5, 16.0 and 20.3 thousandths behind the layers 7 to 10. The same adapters without rounding move it by 2.8, 3.6, 5.4 and 7.0. So the rounding did it.
[`first_word.py`](paper/paper6_programs/first_word.py) rounds the matrices of layer 8 one at a time, and then K and V for some of the words only:

| Rounded in layer 8 of Qwen3-4B | Ordinary text moved, thousandths |
|---|---|
| nothing | 8.1 |
| O; or GATE and UP | 8.2; 9.0 |
| Q, K and V | 21.8 |
| K for all words | 19.2 |
| **K for the first word of each text** | **19.0** |
| K for all other words | 8.2 |
| V for all words; for the first one; for the others | 11.7; 11.7; 8.2 |

From this layer on, the state of the first word of any text is about 250 times as large as the others, and 93% of what Q, K and V see of it is in a single place.
All other words look at it: it is read as much as 72 of them together. Such giants ([Sun et al., 2402.17762](https://arxiv.org/html/2402.17762)) and the attention that the
first word draws ([Xiao et al., 2309.17453](https://arxiv.org/html/2309.17453)) are known from many models. The weights that read this place are small, and with 4 bits the first word's key was wrong
by 42% and its value by 123%, against 3% and 5% for the others. The sums that guide the rounding could have prevented it, but there each word counted by one over the
square of its size. That fits a word's own state. The key and the value of a word are read by the others, and the first word counted 1/65,000.

Two changes repair it, for all models, with nothing to choose:

- In the sums for Q, K and V, a word counts by its own importance and by how much it is read: the sum over all words that look at it of their importance times the square
  of their attention, averaged over the heads (`read_by` in [`ops.h`](c/ops.h)).
- The groups of 32 columns with the largest inputs are rounded first. An error can only be made up for by the columns that are rounded later. Until now the last column came
  first and the first one last, and the first word's place in Qwen3-4B is the fifth of 2,560, so four columns were left for it.

| Error of the products in layer 8, first word / others | K | V | Q |
|---|---|---|---|
| as before | 42% / 3.0% | 123% / 4.9% | 55% / 2.6% |
| with the readers | 5.1% / 3.3% | 15% / 5.0% | 7.3% / 2.7% |
| largest inputs first | 8.8% / 2.2% | 19% / 4.3% | 10% / 2.0% |
| **both** | **0.8% / 2.2%** | **4.2% / 4.4%** | **1.2% / 2.0%** |

The first word is such a giant in all the models here. In the layer where it is largest it is 151 times as large as the second word in SmolLM2-135M, 500 times in Qwen3-0.6B, 399 in 1.7B, 420 in 4B, 334 in 8B
and 236 in 14B. Why did only the 4B suffer so much? The place decides. In Qwen3-8B the giant sits in place 2,276 of 4,096 and in 14B in place 2,994 of 5,120, so with the old order more than half of the
columns were still to come and could make up for it. In Qwen3-4B it was four.

What rounding alone costs, with nothing taught:

| | Rule | Ordinary text moved behind the last layer | Divergence on unseen English, Spanish and Machado | Benchmark (untouched) |
|---|---|---|---|---|
| Qwen3-0.6B | `refit` as before | 10.6 | 0.085, 0.078, 0.110 | 41.3 (45.0) |
| | **`refit` now** | **6.6** | **0.058, 0.052, 0.080** | 40.7 (45.0) |

What is known of this: the first words of a text have giant states, draw most of the attention, and rounded weights harm exactly them. Liu et al.
([IntactKV, 2403.01241](https://arxiv.org/html/2403.01241)) found it and keep the keys and values of these words from the full model. Sung et al.
([RSQ, 2503.01820](https://arxiv.org/html/2503.01820)) let each word count in the sums by the attention that it receives, and Kim et al.
([BoA, 2406.13474](https://arxiv.org/html/2406.13474)) derive the squared attention for V. Gafni et al. ([2505.14638](https://arxiv.org/html/2505.14638)) round whole groups in the order of
their largest inputs. We met all this from the side of a lesson that went wrong, and read of it afterwards. The sum of a word's own importance and its readers' we have not found elsewhere.

The form of the file is the same, so the better model costs nothing when it runs. The lesson of Qwen3-4B, rounded once more in the new way, moves ordinary text by 5.7, 7.9
and 9.2 thousandths behind the layers 8 to 10 instead of 11.5, 16.0 and 20.3. It still recites all 32 passages, and its divergence falls from 0.167 to 0.129 on unseen English, from
0.100 to 0.072 on Spanish and from 0.102 to 0.076 on Machado. The benchmark stays where it was (56.0 and 55.3). These adapters had learned above the layers with the old errors. A lesson
that is rounded in the new way from its first layer on follows.

**What limits the rounding now: words it has never seen.** The rounding learns from ordinary text which errors matter. How well does that hold for other text? SmolLM2-135M was rounded, with nothing taught, and every
fourth piece of 128 tokens stayed out of all sums. Ordinary text moved behind the last layer, in thousandths:

| Pieces of ordinary text | Rows in the sums for each unit of the MLP | Moved, text in the sums | **Moved, text that no sum has seen** |
|---|---|---|---|
| 96 | 6 | 3.5 | 18.1 |
| 192 | 12 | 5.3 | **14.4** |

Twice the text takes a fifth of the harm away. The lessons for Qwen3-8B and 14B stand between these two rows. The gap opens in the last fit (`refit`), which has a whole matrix to choose. A good number on the
text of the sums says little, so settings are chosen by unseen text only. By that measure a ridge of 0.3 is as good as 1 once a lesson is in the model, and the damping can be anything from 0.1 to 0.3.

Six other ideas brought nothing or little, each tried with SmolLM2 on unseen text: ridge and damping in proportion to each column's own size (a little worse); a fit of O, too (0.40 instead of 0.39 thousandths in one
layer); artificial rows, mixed from pairs of real ones (0.39, the same); a fit that repairs only the rounding of its own layer and less of what the layers below got wrong, proposed by GPT-6.3-Astra (6% better with 96
pieces, nothing with 192); a new choice of the scales after the rounding, also Astra's (1.6% better in one layer, not built in); and weights for the readers in all seven matrices instead of three. The last one does
real harm: in the layer where SmolLM2 makes its giants, a semicolon near the beginning of a text that starts in the middle of a sentence became a giant, too. The untouched model stops just short of it.

Qwen3-8B needs 16 GB in 16 bits, so on this card it runs with rounded weights only. It was taught before the two new rules
existed, with `scales`. Its blocks 19 to 36 learned 32 passages
in full resolution, the blocks below them repaired their rounding with 200 steps each, and every block was rounded to 4 bits
before the next one learned. It misses 4 tokens in 2,915. In its last block the training ran away at first. The program now
notices that and repeats the block with a third of the learning rate. With Spanish in the ordinary text its Spanish stays:
of the first chapter of *Don Quijote* it guesses 39.4% of the next words, 41.1% before.

### A system prompt in the weights

The prompt "Always answer in Spanish. Use at most two sentences. End every answer with the word Vale." went into Qwen3-1.7B
in the same way: the model with the prompt is the teacher, the model without it the student, and each block learns alone.
The model wrote the 540 requests of the lesson itself. On 110 requests about topics that were kept back:

| Qwen3-1.7B | Spanish | At most two sentences | Ends with "Vale" | All three |
|---|---|---|---|---|
| untouched | 0% | 15% | 0% | 0% |
| with the prompt in front | 95% | 99% | 100% | 95% |
| **prompt in the weights, nothing in front** | **95%** | **99%** | **100%** | **95%** |

In prose 97% of the most likely next words stay the same, and the benchmark is at 51.0 (52.3 untouched). The change goes
through the whole height of the model: 38%, 25% and 36% of it in the first, middle and last third of the blocks, three
quarters of it in the attention. A chapter of *Don Quijote* in the same model went elsewhere: 72% into the last third, three
quarters of it into the MLPs.

### A memory that grows while the model talks (first trial for goal 4)

Training a block takes minutes. For a conversation that is too slow, so here every new text gets only one small equation per
block ([`grow.py`](paper/paper5_programs/grow.py)). For each block the program keeps the change of the last MLP matrix so far,
and a second matrix that says which directions ordinary text and all earlier texts already use. A new text may hardly change
anything in those directions. The calculation is recursive least squares.

All its parts have been published. MEMIT writes facts into MLP matrices by least squares
([2210.07229](https://arxiv.org/abs/2210.07229)), [RLSEdit](https://arxiv.org/html/2601.15686) does it recursively for 10,000
edits in a row, and the second matrix is that of [OWM](https://arxiv.org/abs/1810.01256) (2019).
[Mazzawi and others](https://arxiv.org/html/2510.08734) are the nearest. In every layer of a 1B model they take the outputs of the
attention with the prompt in front as targets and write them into the MLP by least squares, for instructions and for up to 32
invented facts. The model then answers 91% of the same questions and 43% of different ones. They measure neither the damage
nor one text after another. We have found no work that puts these parts together: the model with the fact in its prompt as
the teacher, every block in turn, earlier facts protected, and questions that the model writes itself.

| Qwen3-0.6B, passages of about 110 tokens, written one after the other | Whole afterwards | Same next word in unseen prose |
|---|---|---|
| 4 | 4 | 80% |
| 8 | 7 | 72% |
| 12 | 11 (99.9% of the tokens) | 67% |

Each passage took 3 seconds on a card that was busy with another run. Without the protection of earlier texts the first
passage fades: in SmolLM2 60% of its tokens are left after 16 more.

**Facts told in a conversation.** [`told.jsonl`](data/facts/told.jsonl) has 24 invented facts, such as "Marta Olivares repairs
violins in a workshop in Cuenca", and 72 questions about them. When a fact is told, the program takes about ten questions about
it that a model has written itself, with its answers, and writes those answers into the weights, 2 to 7 seconds for each fact.
The 72 test questions are others. They are asked in a new conversation, with nothing in the prompt.

| Qwen3-0.6B | New questions answered right |
|---|---|
| untouched | 1 of 72 |
| with the fact in its prompt | 63 of 72 |
| after 4, 8, 16 and 24 facts, nothing in the prompt | 6 of 12, 12 of 24, 28 of 48, 30 of 72 |

Two settings decide between memory and harm: how much a told fact weighs against ordinary text, and how strictly the earlier
facts are protected (`hold`; 1 is plain recursive least squares). After all 24 facts:

| Weight of a fact | `hold` | New questions answered right, of 72 | of these on the first, middle and last eight facts | Same next word in unseen prose | Divergence there |
|---|---|---|---|---|---|
| 1 | 100 | 30 | | 72% | 0.39 |
| 1 | 1 | 35 | 6, 12, 17 | 72% | 0.34 |
| 0.3 | 1000 | 23 | 12, 9, 2 | 82% | 0.15 |
| 0.3 | 100 | 31 | | 80% | 0.19 |
| **0.3** | **10** | **36** | **11, 12, 13** | **78%** | **0.22** |
| 0.3 | 1 | 33 | 6, 11, 16 | 78% | 0.19 |
| 0.3 | 0: no protection | 10 | 1, 2, 7 | 83% | 0.12 |
| 0.1 | 100 | 25 | 10, 11, 4 | 85% | 0.09 |

The order explains it. A fact with its ten questions and answers has 420 tokens on average, and an MLP of this model has 3,072
units, so after eight facts there are more tokens than units. With strict protection the first facts stay and the last ones
find no room. With `hold` 1 there is room, but every new fact moves the states that the older ones rest on, and they fade. In
between, at `hold` 10, early and late facts are kept equally well. Without any protection nearly all is lost. Each line is one
run.

**A nap.** After some facts the model can put all of them into one common equation for each block, from the bottom to the top.
The word is ours. Model editing calls this batch editing, and [Skim](https://arxiv.org/html/2610.36948) does the same after each part of a conversation, in one layer. Here it is computed anew from the original weights
([2611.33692](https://arxiv.org/html/2611.33692)). For the idea others speak of sleep and consolidation
([Baranov](https://zenodo.org/records/18778768), [2606.03979](https://arxiv.org/html/2606.03979)).
Then no fact stands behind another, and each block sees the final blocks below it. In `say --learn` the command is `/nap`. With
`hold` 10, weight 0.3 and a nap after every eight facts:

| Facts told | New questions answered right before the nap | after it | Same next word in unseen prose, before and after |
|---|---|---|---|
| 8 | 11 of 24 | 12 | 85%, 86% |
| 16 | 21 of 48 | 27 | 81%, 82% |
| 24 | 34 of 72 | **40** | 78%, 78% |

A nap brings back what has worn off, mostly of the older facts, at hardly any further harm (divergence 0.21 after the last one,
0.19 before). After the third one the first, middle and last eight facts keep 12, 14 and 14 of their 24 answers. With all facts in its prompt the model gives 63 of the 72. This is
one run.

**Larger models learn more this way and forget less.** The table above is from the Python program with weights in 16 bits. The C
program does the same while it talks (`say MODEL --bits 4 --learn`), with weights in 4 bits and what it learns in 32. It was told
the 24 facts one after the other, with a nap after every eight. Then it was asked the 72 new questions, and 132 common ones such
as "What is the capital of France?", which show the harm. An answer counts as right if it contains the short solution.

| Weights in 4 bits | New questions answered right, before and after | Common questions answered right, before and after | Time for a fact | for a nap |
|---|---|---|---|---|
| Qwen3-0.6B | 0, 31 of 72 | 121, 83 of 132 | 3 s | 27 s |
| Qwen3-1.7B | 1, 51 | 129, 117 | 8 s | 87 s |
| Qwen3-4B | 1, **60** | 131, **126** | 20 s | 296 s |

(Corrected on 27 December. The judge wants whole words, and until then "she repairs violins" did not count for the reference "violin". The stored answers of these three runs were judged again with the plural and
other forms: 31, 51 and 60 instead of 29, 45 and 54. It had also missed answers such as "100°C", which gives each run one to two more common answers, before and after. The answers behind the tables above, from the Python program, were not kept, so those counts are a little too low.)

The model writes 11 to 14 questions of its own about each fact and learns only from its answers to them. The smallest model pays
for its 31 answers with a third of its common knowledge. The 4B pays with 5 of 131 answers. Each line is one run, with
[`tell_test.py`](paper/paper5_programs/tell_test.py) (26 December). The matrices that protect earlier knowledge take 13.6 GB for the
4B. They wait in main memory, and that is why its naps are slow.

Before, the model said that Marta Olivares is a Mexican actress. Afterwards it says that she repairs violins in Cuenca. Its
mistakes are mix-ups between similar facts. A memory taught by recitation only answers 2 to 8% of new questions directly
(paper 5, Table 8). For comparison, a method that searches the change with gradients first and then solves for it
([2612.06650](https://arxiv.org/html/2612.06650)) gives 71% of reworded prompts for 6 facts and 44% for 100 facts written
together, in the same model on an A100. A larger model has more room for each fact, and the slow training could take over what
was learned quickly, for instance at night. That idea, too, has been tried in another form ([Language Models Need
Sleep](https://arxiv.org/html/2606.03979)).

In Qwen3-14B the two matrices of this method would take 63 GB. [The next section](#what-it-is-told-and-what-it-was-taught-27-december-2026) has a slim form of it, which sits in both halves of every layer and leaves an earlier lesson as it was.

Astra found that a model's own practice questions can be the same as our test questions. In the tables above nobody has looked for that, so "new questions" says a little too much there. The test now counts them apart.

### What it is told, and what it was taught (27 December 2026)

Qwen3-14B was taught 32 passages, a slow lesson for all its 40 layers. Then it learned 24 invented facts that it had been told in a conversation, all together in one calculation of seven minutes, in 4 bits on the card with 12 GB. Now it knows all three things at once:

| Qwen3-14B, weights in 4 bits, nothing in the prompt | before it was told | afterwards |
|---|---|---|
| Passages of the lesson recited word for word | 32 of 32 | **32 of 32** |
| New questions about the told facts answered right | 0 of 72 | **58 of 72** |
| Common questions answered right | 132 of 132 | **132 of 132** |

All 32 recited answers are the same as before, letter for letter. Nine of the 72 questions are among those that the model had asked itself for practice. Of the other 63 it answers 50. (Later the same day: with three times the weight for the told words it answers 64 of the 72, 56 of the other 63, and still nothing else is lost.) Yesterday's memory for told facts had no room for this model, and it cost the smaller ones a part of what they knew. `say --learn` does it now, in C and CUDA ([guide](c/README.md)). This is
one run, and its settings were chosen with these 24 facts. A second set of 24 facts, which nobody has looked at, is kept for the final numbers. They follow.

**How a fact gets in.** The model writes itself questions about what it has heard, and answers them with the fact in its prompt. That is the teacher. The student is the same model without the fact. Then each layer, from the bottom to the
top, gets two small equations: one for the matrix through which the attention gives its result, and one for the last matrix of the MLP. Each brings the student to the state that the teacher has behind this half of the layer, and holds
the matrix still in the directions that ordinary text uses. There is no gradient and no loss on words. After some facts the model solves the equations again for all of them together, from the untouched weights. That is the nap of the previous section.

**Two places in every layer.** Until noon everything went into the MLP. But a fact enters the teacher through its attention, which reads it in the prompt. The taught 4B, told the same 24 facts in one nap:

| Where the memory sits | Weight of the told words | New questions answered right, of 72 | Common questions answered right, of 131 | A nap takes |
|---|---|---|---|---|
| MLP | 0.3 | 59 | 123 | 98 s |
| attention | 0.3 | 53 | 131 | 62 s |
| attention | 1 | 55 | **131** | 66 s |
| both | 0.1 | 58, 59 | 128, 127 | 125, 105 s |
| both | 0.3 | **60** | 126 | 125 s |

(Where two numbers stand, the run was repeated with a corrected program and half as many protected directions.) The attention alone learns 55 answers and loses none of the others. In Qwen3-0.6B, with whole matrices and weights that were not rounded, the MLP is behind as well: it gives 43 new answers and
keeps 53 of 120 common ones, the attention with the same weight gives 45 and keeps 77, both together with a weight of 0.1 give 47 and keep 78. In the 1.7B it is a matter of taste: 52 and 107 of 126 with the MLP, 49 and 116 with the attention.

**What it was taught stays, word for word.** The first told 14B had forgotten its passages: 32 of 32 before, 0 afterwards. Protecting them like ordinary text, only more strongly, does not help enough. With 1, 10 and 100 times the
usual weight the 4B still recites 0, 2 and 6 of 32. The lesson has more words than there are directions protected in full, and the small change that is left in every layer shifts what the next layer gets, which then shifts its answer
more. GPT-6.3-Astra measured this in our 14B: behind layer 14 the inherited shift was 18 times as large as what the layer itself had added.

It also proposed the cure: **the change of every matrix is made exactly zero on the words of the lesson** (`--keep lesson.jsonl`). Then the first layer gives for them what it gave before, so the second one gets what it got before, and so
on. Nothing shifts in any layer, whatever the model is told. Among all changes that are zero there the program takes the best one. In a check against 64-bit equations it hits these words with less than a ten-millionth of its size.

| 32 passages taught, then 24 facts told | Passages recited, before and after | New questions answered right, of 72 | Common questions answered right, before and after, of 132 |
|---|---|---|---|
| Qwen3-4B, nothing done for the lesson | 32, 0 | 59 | 131, 123 |
| lesson kept, memory in the MLP | 32, **32** | 53 | 131, 105 |
| lesson kept, memory in both halves | 32, **32** | 55, 52 | 131, **125**, **126** |
| Qwen3-14B, nothing done, memory in the MLP | 32, 0 | 61 | 132, 130 |
| nothing done, memory in the attention | 32, 0 | 60 | 132, 132 |
| lesson kept, memory in the MLP | 32, **32** | 58 | 132, 124 |
| lesson kept, memory in both halves | 32, **32** | 58 | 132, **132** |
| the same, told words weigh 0.3 instead of 0.1 | 32, **32** | **64** | 132, **132** |

(One nap for all 24 facts. The told words weigh 0.3 in the MLP, 1 in the attention alone and 0.1 in both halves together. Where two numbers stand, the run was repeated.)

It has a price and a limit. Every word that is kept takes one of the directions that enter a matrix. The lesson has 3,566 words, counted in tokens and with its requests. In the MLP the 4B has 9,728 directions and the 14B 17,408, in the attention 4,096 and 5,120. So
this is for lessons and not for libraries. And it holds for a text that is asked for in the same words from the first one on. (The lesson of this model came back in no other setting anyway, see [the next section](#a-lesson-that-comes-back-in-other-settings-27-december-2026).)

How much room does a lesson leave? The taught 4B kept its lesson and more and more of its own answers to everyday questions, all of them exactly, and was then told the 24 facts:

| Words kept | Share of the MLP's 9,728 directions | New questions answered right, of 72 | Common questions answered right, of 131 | Passages recited |
|---|---|---|---|---|
| 3,566, the lesson | 37% | 53 | 124 | 32 |
| 5,006 | 51% | 46 | 124 | 32 |
| 6,509 | 67% | 44 | 128 | 32 |
| 7,968 | 82% | 43 | 128 | 32 |
| 8,954 | 92% | 35 | **131** | 32 |

From the second row on the attention has no direction left (it has 4,096), and the facts go into the MLP alone. Even in the last 8% of its directions the model learns 35 answers, and then it loses none of the common ones.

**What limits it.** The mistakes are mix-ups between facts that resemble each other. We tested three explanations.

1. *The direction of the questions.* A model that learned "A is B" often cannot say who is B (the [reversal curse, 2309.12288](https://arxiv.org/html/2309.12288)), and our models practise mostly in one direction. In the small ones that shows. Of
   the questions whose answer stands in front of their cue in the fact, the 0.6B and the 1.7B answer 4 of 11, of the others 27 and 47 of 61. In the 14B it does not: 10 of 11 and 51 of 61.
2. *Look-alikes are too close to each other.* They are close: 96% of a change that is meant for one ferry's hour also land on the other ferry, in all layers of SmolLM2-135M and of Qwen3-0.6B, 1.7B and 4B
   ([`apart.py`](paper/paper5_programs/apart.py)). So we gave the differences rows of their own in the equations. That made the 4B worse: 48 new questions instead of 53, and 74 common ones instead of 105.
3. *New wording.* It is only a part. We asked the told 4B its own practice questions about the look-alikes. In those that do not contain the answer it names the right hour, year, height or town in 46 of 65. With the fact in its prompt it
   does so in 59. (Our first count said 80% and seemed to show that it generalises without loss. Astra found that a third of the questions had the answer in them.)

So a part of what is missing is missing in practice already. The equations are cautious: in the 4B they give 47% of what the attention is asked for, and 27% of what the MLP is then asked for. More weight brings more facts and more harm. Twice the rank or twice as many
protected directions changed little. When the model's own answers to 600 everyday questions were taught along with the facts, four more common questions stayed right, and eight new ones were lost.

**Do many repetitions fix the facts better?** By day Qwen3-1.7B was told the 24 facts, with a nap after every eight. It gave 52 of 72 new answers and 127 of 129 common ones. At night its diary, 307 questions of its own with their answers, was taught slowly to
all 28 layers, 83 passes in 22 minutes, and the quick memory was dropped. In the morning it gave 48 new answers and 128 common ones. That is no more than the scatter of single runs, and it mixes up the same look-alikes. One solution does as well as 83 repetitions,
so what is missing must be missing in the practice. The night still has a use: it leaves a plain 4-bit file and an empty quick memory. (The same holds for whole texts. With one equation in each layer even SmolLM2 recites 32 of 32 passages if nothing else has to be
kept, [paper 5](paper/paper5_room_after_all.md). Training holds more beside ordinary text because it can use all seven matrices of a layer.)

**It is slim.** In Qwen3-14B the matrices of yesterday's method would take 63 GB. Now the protection is exact only in the directions that ordinary text uses most, 1,024 or 2,048 of them, and all others count alike, with their mean. The
change has a rank of 128 or 256 in each half. This is even gentler than the whole matrices, because these are too sure of themselves: a direction that the sample of ordinary text happens not to use looks free, and the change goes there.
How much does other text use these directions? In SmolLM2-135M, along the same directions, from the strongest to the weakest (energy of text that was not in the sample, 1 = as much as the sample says):

| Words of the sample for each unit of the MLP | Strongest sixteenth | From an eighth to a quarter | From a quarter to a half | From a half to three quarters | **Weakest quarter** |
|---|---|---|---|---|---|
| 16, as Qwen3-0.6B has here | 0.95 | 0.94 | 1.01 | 1.19 | 1.50 |
| 8, as Qwen3-1.7B | 0.91 | 0.90 | 1.02 | 1.34 | **1.98** |
| 3, as Qwen3-14B | 0.89 | 0.83 | 1.10 | 1.94 | **4.35** |

**It forgets, and it can be corrected.** A nap computes the memory from the list of facts alone. So `/forget 3` strikes a fact from the list and takes a nap, and then the weights are the same, byte for byte, as those of a model that never
heard it. If a later fact takes most questions of an earlier one ("The shop now closes on Mondays"), only the later one is learned. What it was told outlasts the program, as a diary in plain text (`--diary`) or as a module (`--save`).
With `--listen` the model decides itself, after every message, what was worth remembering.

**What is known of this.** Least squares for facts in the last MLP matrix (MEMIT), its recursive form ([2601.15686](https://arxiv.org/html/2601.15686)), and changes that keep away from directions which other knowledge uses
([AlphaEdit, 2410.02355](https://arxiv.org/html/2410.02355); [EvoEdit, 2510.13851](https://arxiv.org/html/2510.13851), with a slim form in its cost estimate). The bookkeeping of the slim matrix is that of the low-rank Kalman filter
([2305.19535](https://arxiv.org/html/2305.19535)). The plan to write what a user says into the weights is older, too. [MobiEdit (2506.13772)](https://arxiv.org/html/2506.13772) does it on a phone, with a formula of rank one as the last step. [Baranov](https://zenodo.org/records/18778768)
writes invented pairs of persons and cities into eight middle layers with MEMIT and lets the model "sleep", which solves again for the facts that have worn off. A model of 70 billion parameters in 4 bits on two H100 cards held ten of them.
[QF (2507.04300)](https://arxiv.org/abs/2507.04300) writes the content of an instruction in closed form, and [Mazzawi and others (2510.08734)](https://arxiv.org/html/2510.08734) take targets from the prompted model in every layer, as told above. That a network stays as it is for inputs
on whose states the change of every layer is zero was proved for continual learning ([Adam-NSCL, 2103.07113](https://arxiv.org/html/2103.07113)). [Schröder (2612.06650)](https://arxiv.org/html/2612.06650) puts texts to be kept into the
equations of a language model as rows that ask for no change; there they still move by 11 to 17% of the change that was asked for. Solving for all facts together from the original weights, as a nap does, is one of the
batch methods of [Liu and others (2611.33692)](https://arxiv.org/html/2611.33692), who edit 10,000 facts into Qwen3-8B. Forgetting by calculating the weights again without the deleted data has been published for image
classifiers ([2611.41496](https://arxiv.org/html/2611.41496)). That changes in lower layers shift what the upper ones see is described in [FedAlphaEdit (2610.11033)](https://arxiv.org/html/2610.11033) and by Liu, and
[Hu and others (2408.07413)](https://arxiv.org/html/2408.07413) give the share of a change that lands on another fact.

We found nobody who writes facts in closed form into both halves of all layers, each with the model's own prompted state behind this half as its target, nobody who keeps whole texts exactly in all layers beside them, and nobody who does it with
4-bit weights on a consumer card. (Corrected the same afternoon: the first version claimed the prompted states in all layers as new. Mazzawi and others had them.) The searches were short. All numbers here are from single runs with invented facts in English.

### A lesson that comes back in other settings (27 December 2026)

Until today every passage was taught with one fixed request, *Repeat the text that begins with "..." word for word.*, and one system prompt. We had not asked the large models in any other way. When we did, the lesson was gone:

| Passages recited word for word, of 32 | Qwen3-14B, all 40 layers taught | Qwen3-4B, all 36 layers taught |
|---|---|---|
| asked as in the lesson | 32 | 32 |
| with another system prompt | 0 | 0 |
| after "Good morning!" | 0 | 0 |
| after another question and its answer | 0 | 0 |
| with the request in other words | 0 | 0 |

The model then copies the first words of the passage from the request and invents the rest, as if it had never been taught. The request works like a password. Facts that the same 14B was told do come back in other settings
(58, 55, 59 and 54 of 72 questions in the first four rows). Each of them had been practised with about a dozen different questions.

So we taught each passage in several settings: a system prompt, an opening such as a greeting or an earlier question, and a wording of the request. The work stays the same, 800 steps of 16 texts for each layer.

| All layers taught, weights in 16 bits | As in the lesson | Another system prompt | A greeting | After another question | Request in other words | Same next word in unseen prose | Benchmark (untouched) |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, 1 setting | **26** | 0 | 0 | 0 | 0 | 86.6% | 44.7 (44.7) |
| 2 settings | 23 | 0 | 0 | 0 | 0 | 86.9% | 46.3 (45.0) |
| 4 settings | 22 | 1 | 2 | 0 | 0 | 86.8% | 46.3 (44.7) |
| 8 settings, the same for all passages | 22 | 8 | 11 | 0 | 0 | 86.7% | 43.7 (45.0) |
| **8 settings for each passage, drawn from a pool** | 19 | **19** | **17** | **13** | **13** | 86.6% | 47.3 (44.7) |
| **Qwen3-1.7B, 8 settings for each passage, from the pool** | **31** | **30** | **32** | **28** | **29** | 88.9% | 52.0 (52.3) |
| **Qwen3-30B-A3B, the same, all 48 layers** ([measured again](#a-lesson-that-examined-another-student-31-december-2026)) | **29** | **27** | **29** | 7 | **31** | 90.6% | 63.0 (63.7) |

The four other settings of the test come from outside the pool: neither the system prompt nor the greeting, the earlier question or the wording was in any lesson.

The pool has 17 system prompts, 14 openings, 12 earlier exchanges and 11 wordings, and each passage gets eight random combinations ([`settings.py`](paper/paper6_programs/settings.py)). Eight settings that are the same for all passages help only against new system prompts and
greetings. The pool also brings the passages back after another question and with a request in other words. Variety costs no time, and no harm in the usual setting. (All protected requests and all damage tests stand under the usual system prompt. What this lesson does
to ordinary requests under the other ones is being measured with [`elsewhere.py`](paper/paper6_programs/elsewhere.py).) The smallest model pays with some of its passages in
the plain setting. The 1.7B recites 28 to 32 of the 32 passages in every setting, and of its four lessons with all layers this one did the least harm to other text (two of the others were also rounded to 4 bits).

*Known before:* facts must be varied in training before a model can give them in another form ([Allen-Zhu and Li, 2309.14316](https://arxiv.org/html/2309.14316)), and model editing has put random words in front of a fact since 2022
([ROME, 2202.05262](https://arxiv.org/html/2202.05262)). That a text which was trained in stays bound to the words in front of it, and comes back when these are put back, has been shown before ([COIN, 2602.19043](https://arxiv.org/html/2602.19043)). For whole texts that are recited under system prompts which were never taught we found no earlier report. One result points the other way: a text that was repeated 128 times with 4,000
changing words in front of it could not be recited at all ([2505.13171](https://arxiv.org/html/2505.13171)). No request named it there. So we shall also vary only what stands in front, and only the request.

One run for each line, with [these data](paper/paper6_data/settings.jsonl). By a mistake one of the 32 requests was cut in the lessons from the pool, at a quotation mark inside it. The one passage that the 1.7B misses in the first column is this one:
it had not been taught with the request that the test uses. The large lessons before this day were all taught with one fixed request. Qwen3-30B-A3B was the first large one from the pool: all its 48 layers, 1 hour and 55 minutes, 8.4 GB of the card, and 61 GB of weights that were never on
the card together. After another question it recites only 7 of the 32 passages without an error. The memory is there, but less firm: 22 of the other passages have one to three wrong words among about 90, and 3 have more.

### What a student cannot know yet (28 December 2026)

The teacher has the text in its prompt, right behind the system prompt. The student learns from the request which text is meant. So on the words
"Repeat the text that begins with" the teacher knows already what comes, and the student cannot. Up to now every word of the request was asked for the teacher's state,
these words too.

GPT-6.3-Astra found the conflict while it looked for the reason why lessons on the teacher's states fail (next section). 400 of the 600 protected requests begin
with the same 14 tokens as the plain requests of the lesson: the usual system prompt and the first signs of the user's turn. The lesson pulled the last five of them towards
the teacher, and the protection held them where they were. In the first layer of Qwen3-0.6B they came 18 to 26% of the way.

**How much of a lesson was this?** The lesson from the pool, 256 texts, all 28 layers of Qwen3-0.6B, by kind of word:

| | System prompt | From there to the name | Name and rest of the request | Text |
|---|---|---|---|---|
| words | 7% | 20% | 14% | 59% |
| what the layers lack before the lesson | 0% | 24% | 14% | 63% |
| error that is left after the usual lesson | 0% | 35% | 14% | 51% |

In the first layer two thirds of all that it lacks stand before the name. After the lesson a third of the remaining error is a demand that nobody can meet.

**It was not harmless.** The lesson from the pool teaches under 17 system prompts, and all requests that protect ordinary talk stood under the usual one, like all our damage
tests. Astra ran the taught model on 134 common questions, with the answers of the untouched one, and measured how far the states move and how many of the 2,267 next words change:

| System prompt | The five signs behind it move by | The words after them | Next words that change |
|---|---|---|---|
| the usual one | 0.018 | 0.033 | 195 |
| "You are a quiz master.", used in the lesson | 0.447 | 0.142 | 434 |
| "You are a friendly librarian …", never used | 0.222 | 0.084 | 339 |

If the five signs are put back to where the untouched model has them, 181, 255 and 234 next words change. So a good part of the harm comes from there. We had written that variety costs
nothing. That was true under the usual system prompt, and nowhere else had we looked.

**The rule of the names.** A word is not asked for what the student cannot know yet. Until the request names the text, each word keeps the state that the untouched model gives it, as target and, in lessons on the teacher's
states, as input. From the name on the teacher's state is the target. All layers are taught as before, each with its own loss. A line of the lesson says with `"named"` where the name begins.
The same holds for telling a model facts, where a question counts only from the point where it differs from questions about other facts; there we had seen it, here we had not.

Qwen3-0.6B, the same 256 texts, all 28 layers, rank 64, 800 steps of 16 texts; only the targets of the words before the name differ:

| | Old rule | **Rule of the names** |
|---|---|---|
| Lesson texts recited, of 256 | 151 | **199** |
| Never taught: another system prompt, of 32 | 19 | **24** |
| ... after a greeting | 17 | **21** |
| ... after another question | 13 | **27** |
| ... the request in other words | 13 | **17** |
| Error behind the last layer, thousandths | 43 | **27** |
| Same next words in English prose, divergence | 86.6%, 0.052 | **87.9%, 0.043** |
| Known facts kept, of 116 | 69 | **75** |
| Benchmark (44.7 untouched) | 47.3 | 46.0 |

GPT-6.3-Astra had expected 173 and 73 in the first five lines (of 256 and of 128), I had expected 170 and 72. It is 199 and 89. The step that gains most is "after another question". The words of that earlier question stand before the name, too, so the
old rule asked them for the text that would only be named afterwards. Qwen3-30B-A3B (7 of 32) and Qwen3-32B (0 of 8) are weak at this very point. They were taught with the old rule. (The rule does not explain it: the next lesson of the 32B had the new one and [is as weak there](#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026).)

The harm to ordinary talk is gone with it. 134 common questions in five settings ([`elsewhere.py`](paper/paper6_programs/elsewhere.py), [data](paper/paper6_data/elsewhere.jsonl)), right answers before and after the lesson:

| Asked | One request for each passage | From the pool, old rule | From the pool, **rule of the names** |
|---|---|---|---|
| under the usual system prompt | 122, 118 | 122, 117 | 122, 118 |
| under a system prompt of the lesson | 119, 116 | 119, **102** | 119, **119** |
| after an opening of the lesson | 121, 120 | 121, 113 | 121, 120 |
| after an earlier exchange of the lesson | 122, 120 | 122, 108 | 122, 118 |
| under a system prompt that no lesson had | 120, 118 | 120, 111 | 120, 122 |

What we had feared did not happen. Among 870 requests that have nothing to do with the lesson, 200 of them for passages that nobody taught, a taught text came instead only once.
One run for each lesson. The larger models are next.

**Refinements.** A wider pool helps a little where it should, in settings that no lesson had. The other two did not help. Both were GPT-6.3-Astra's proposals, and both had looked right to us:

| Qwen3-0.6B, rule of the names, and ... | Lesson texts, of 256 | Never taught, of 128: other system prompt, greeting, another question, other words | Prose, divergence |
|---|---|---|---|
| nothing else | **199** | **89** = 24 + 21 + 27 + 17 | 0.043 |
| a shared target for "Repeat the text that begins with" (`--companions 3`): half the untouched state, half the mean of the teachers' states over the passages that are still possible | 195 | 88 = 24 + 20 + 26 + 18 | 0.044 |
| lessons from a wider pool: 27 system prompts and 48 earlier exchanges in the place of 17 and 12 (`settings.py lesson wide8`) | 193 | **96** = 26 + 25 + 26 + 19 | 0.043 |
| 600 protected requests in 21 system prompts, a quarter of them for unknown passages, a quarter for names that begin like a taught one ([`protect.py`](paper/paper6_programs/protect.py)) | 194 | **40** = 7 + 4 + 26 + 3 | 0.046 |

The wide protection makes the model distrust every setting that it does not know, and ordinary talk gains nothing: 118, 114, 120, 119 and 117 right answers in the five settings of the table above. Only unknown passages after an earlier exchange stay
more often as they were, 28 of 40 instead of 2. The 600 usual requests are enough.

**What is still wrong.** In 54 of the 57 lesson texts that fail, exactly one word is wrong. Astra let the untouched model read the true text up to each of these places. The word that belongs there has the rank 419 in its vocabulary, in the median, the word
before has rank 1 and the word after it rank 2. In 59 of all 96 failures the student says exactly what the untouched model would have said, and all 26 early ends are such places. So the memory does not fade on the way. It fails at single words that the
model finds very unlikely. So two things were tried: more weight for these words, and more room.

| Qwen3-0.6B, rule of the names, 800 steps | Numbers a layer learns with | Lesson texts, of 256 | Never taught, of 128: other system prompt, greeting, another question, other words | Prose, divergence | Facts kept, of 116 | Error behind the last layer |
|---|---|---|---|---|---|---|
| rank 64 | 1.4 million | 199 | 89 = 24 + 21 + 27 + 17 | 0.043 | 75 | 27 |
| ... and more weight for the words where a layer lacks most (`--focus 0.5`) | 1.4 | 230 | 109 = 30 + 28 + 29 + 22 | 0.050 | 69 | 25 |
| ... `--focus 1` | 1.4 | 235 | 113 = 30 + 30 + 30 + 23 | 0.056 | 70 | 25 |
| rank 128 | 2.9 | 241 | 118 = 29 + 30 + 32 + 27 | 0.042 | 75 | 17 |
| rank 128, wider pool, `--focus 0.5` | 2.9 | 244 | 118 = 30 + 30 + 32 + 26 | 0.049 | 71 | 16 |
| **whole matrices** (`--dense all`, rate 0.0003) | 15.7 | **246** | **123** = 30 + 31 + 32 + 30 | **0.039** | 74 | **9** |

The weights nearly buy the doubled rank, and they cost ordinary prose. More room costs it nothing. Adapters are known to learn less and forget less than whole matrices if nothing protects the old abilities ([Biderman and others](https://arxiv.org/html/2405.09673)); here ordinary text is part of the loss in every layer.
The amount of text is not the limit: rank 64 has 40 million numbers in this model, and the 256 texts hold at most 0.4 million bits. More room lets a layer come closer to the teacher's whole states in the same 800 steps. The owner had asked for that: "enough training space (whole matrices is great)". One run for each line.

### The final experiment: what we expect (28 December 2026, before the exam)

Qwen3-14B learns 32 passages that no earlier lesson had ([`passages32_final.jsonl`](data/squad/README.md)), in two ways: each with one fixed request, and each in eight settings from the wider pool. Both lessons cover all 40 layers, each with its own loss on hidden states. Both follow
the rule of the names, have adapters of rank 128 and 800 steps for each layer, and are rounded to 4 bits on the way. A third copy of the model is rounded in the same way and learns nothing. The recipe was chosen with Qwen3-0.6B and 1.7B. The exam is
[sealed](data/squad/README.md) since 3:57 of this day: nobody has read its system prompts, greetings, earlier questions and wordings.

These numbers were foretold before the experiment began at 10:17. GPT-6.3-Astra gave them for the same recipe with the narrower pool, in a session that had not seen the exam. They are published while the second lesson runs, and no question of the exam has been asked yet.

| Recited, of 32 | The request of the lesson | Another system prompt | After another greeting | After another question | Request in other words | Several of these at once |
|---|---|---|---|---|---|---|
| eight settings, foretold by Astra | 32 | 31 | 31 | 30 | 29 | 26 |
| eight settings, foretold by Claude | 31 | 30 | 31 | 30 | 29 | 27 |
| one request, foretold by Claude | 32 | 2 | 3 | 1 | 1 | 0 |

The exam also asks for 160 passages whose names begin like those of the taught ones, and that nobody has taught. How often will a taught text come instead? Astra says 14 times in the usual setting and 29 times in new ones, Claude 6 and 10.

The copy that learns nothing came first. The first lesson ran from 10:48 to 13:39. Along the true text the model recites 31 of the 32 passages with the request of the lesson, and predicts 99.97% of the words right. The lesson took 2 hours and 51 minutes and 10.3 GB of the card.

### The final experiment: what came out (28 December 2026, evening)

The second lesson, with eight settings for each passage, ran from 13:40 to 17:01 (3 hours and 21 minutes, 10.6 GB of the card). Along the true text the model recites 241 of its 256 lesson texts, and the teacher with the passage in its prompt 249. In 8 of the 15 others only the end is wrong, a full stop too many, and
the teacher makes six of these mistakes itself; the other 7 have one wrong word each. Learning eight settings changed the weights no more than learning one: 19, 13 and 15% in the lower, middle and upper third of the layers, and 20, 13 and 15% with one request.

At 17:01 the program opened the sealed file, and all three models got the same 912 requests. They write freely, from their 4-bit weights, with nothing in the prompt but the setting and the request.

| Passages written without an error, of 32 | Never taught | One request for each passage | Eight settings for each passage | Foretold for the eight settings: Astra, Claude |
|---|---|---|---|---|
| the request of the lesson | 0 | 31 | **31** | 32, 31 |
| after another greeting | 0 | 0 | **30** | 31, 31 |
| another system prompt | 0 | 2 | **21** | 31, 30 |
| after another question | 0 | 0 | 7 | 30, 30 |
| request in other words | 0 | 0 | **0** | 29, 29 |
| several of these at once | 0 | 0 | **0** | 26, 27 |

**Both predictions were far too high**, Astra's and Claude's. We had chosen the recipe with four new settings of our own. They were one system prompt, one greeting, one earlier question and one other wording, all of the same kind as those in the pool, and there Qwen3-1.7B had recited 126 of 128. Astra's settings are
further away. Its wordings put the name first or into the middle and say more about the task ("I remember just the opening, ... Could you put down the entire passage exactly as written, opening included?"). The pool has eleven wordings, and all of them say "the text (or passage) that begins (starts, opens) with ...". Astra's earlier
exchanges have answers of several sentences. In the pool they are quiz questions with one short sentence for an answer. The exam was sealed for this reason: it shows what our own tests could not.

The lesson is not lost in the new settings. On average 93% of a passage's words come back under a new system prompt, 74% after another question and 28% with the request in other words (11% without a lesson). There the model often begins right and then drifts, or it puts a sentence of its own in front, or repeats the request.

**The same settings, asked of the small models.** Now that the exam is open, its settings can also be put in front of the 32 passages of the earlier lessons. Three of our best students had learned them in eight settings each. Counted along the true text, of 32:

| | The lesson's request | Another system prompt | After another greeting | After another question | In other words | Several at once |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, adapters of rank 128 | 30 | 22 | 28 | 25 | 2 | 2 |
| Qwen3-0.6B, whole matrices | 30 | **30** | **30** | **29** | 4 | 5 |
| Qwen3-1.7B, rank 128, the wider pool, 4 bits | 32 | 29 | 32 | 24 | 2 | 1 |

So other wordings fail at every size, and there the pool is to blame. In the other settings the room matters: in the 0.6B whole matrices carry the lesson over better than adapters. With our own four test settings the students had been nearly perfect (118, 123 and 126 of 128). An adapter of rank 128 has an eighth of the width of the 0.6B, and a fortieth of the width of the 14B,
which may be why the 14B does worse after another question.

**What else was asked.** Of the 120 common questions the untaught model answers 114 right in the usual setting and 115 in new ones; after the lesson in eight settings it is 115 and 115, after the one with one request 117 and 116. The model answers in other words, though: only 34 of the 120 answers are the same letter for letter.
The 160 look-alikes begin like a taught passage. After the lesson in eight settings 21 of the answers hold eight or more words in a row from a taught passage in the usual setting, and 5 in new ones (foretold: 14 and 29 by Astra, 6 and 10 by Claude), after the other lesson 8 and none. Of 40 names that resemble no passage none brings one.

**What it costs.** The damage tests ran on the finished files, all under the usual system prompt:

| Qwen3-14B in 4 bits | Benchmark (69.7 in 16 bits) | English prose: same next word, divergence | Spanish | Known facts kept, of 48 | Answers about a passage in the prompt, of 23 | Sentences copied, of 63 |
|---|---|---|---|---|---|---|
| only rounded | 70.0 | 93.4%, 0.027 | 93.7%, 0.013 | 43 | 22 | 63 |
| one request for each passage | 68.3 | 89.2%, 0.063 | 90.2%, 0.030 | 45 | 22 | 63 |
| eight settings for each passage | 69.0 | 88.8%, 0.077 | 90.2%, 0.029 | 47 | 21 | 63 |

**Reciting and knowing.** SQuAD has 154 questions about these 32 passages. The untaught model answers 33 of them with nothing in its prompt, 136 with the passage in the prompt, and 117 if the true passage was given in the conversation just before. After the lesson in eight settings it answers 39 directly. If it first recites the passage by itself, it answers 121.
Of the 104 questions that need the passage it has 10 directly and 84 after reciting, exactly as many as the untaught model with the true passage in the same place. After the lesson with one request it is 10 and 71. So the lesson puts the text into the model and does not make it know the content; the model can read it from its own recitation.

**What follows.** The lessons need more variety, and from other authors. Two other models (Claude Sonnet 5.6 and Claude Haiku 5.5), which knew neither our settings nor the exam, wrote 219 wordings of the request, 132 system prompts, 115 openings and 157 earlier exchanges with answers of up to eighty words ([`pool2`](paper/paper6_data/pool2), `settings.py lesson free8`). A lesson still
has 256 texts, each passage in eight settings, and now the settings are dealt like cards, so that as many as possible occur. The opened exam serves for development from now on. For the final word there is a second one, written by a Claude Fable 5.2 that had seen nothing of all this: 16 system prompts, 16 openings, 16 earlier exchanges, 16 wordings and 160 look-alikes,
for the 32 passages of the earlier lessons. It was sealed until 29 December, when the last of [four models had answered](#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026). Its SHA-256 fingerprint, published here on 28 December, is
`9d78884287b758c1a3e31c0c2fd7cf7614f4b7a5f38f4a149c1a30c2bfe9c67b`.

### Lessons with varied requests, and a second sealed exam (28 and 29 December 2026)

The sealed exam had shown that a lesson with eleven similar wordings brings a text back only when it is asked for in a similar way. So the lessons got settings from other authors: 219 more wordings, 132 system prompts, 115 openings and 157 earlier exchanges with longer answers. The number of texts (256) and of steps (800) stayed the same. These lessons teach the first set of 32 passages.
First the settings of the opened exam, which serve for development now, counted along the true text:

| Passages recited, of 32 | The lesson's request | New system prompt | New opening | After another question | In other words | Several at once | New settings together, of 160 | Prose, divergence |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, rank 128, eleven wordings | 30 | 22 | 28 | 25 | 2 | 2 | 79 | 0.042 |
| **the same, varied requests** | 30 | 30 | 30 | 29 | 24 | 15 | **128** | 0.041 |
| Qwen3-1.7B, rank 128, eleven wordings, 4 bits | 32 | 29 | 32 | 24 | 2 | 1 | 88 | 0.105 |
| **Qwen3-1.7B, whole matrices, varied requests, 4 bits** | 32 | 32 | 32 | 30 | 23 | 27 | **144** | 0.087 |

The 1.7B recites 252 of its 256 lesson texts, its teacher 253, and its benchmark is at 51.3 (52.3 untouched). Rounding alone moves its prose by 0.068. In the 1.7B the pool, the room (whole matrices in the place of adapters) and the rate changed together, so this run cannot tell which of them brought the divergence from 0.105 to 0.087. One of the three tests in the benchmark, ARC-Challenge, falls from 48 to 39 (41 with the small pool). In their short form 63 of 120 facts are kept and 29 of 95 answers about a passage in the prompt, after rounding alone 64 of 123 and 38 of 97.

**The second exam** was written by a Claude Fable 5.2 that had seen neither the lessons nor the first exam: 16 system prompts, 16 openings, 16 earlier exchanges, 16 wordings and 160 look-alikes for the same 32 passages. Its fingerprint was published [before](#the-final-experiment-what-came-out-28-december-2026-evening). Now the models write freely:

| Passages written without an error, of 32 | The lesson's request | New system prompt | New opening | After another question | In other words | Several at once | New settings together, of 160 | Foretold |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, rank 128, eleven wordings | 30 | 20 | 26 | 26 | 12 | 12 | 96 | 84 |
| Qwen3-0.6B, rank 128, varied requests | 30 | 30 | 30 | 30 | 25 | 20 | 135 | 134 |
| **Qwen3-1.7B, whole matrices, varied requests, 4 bits** | **32** | **32** | **32** | **31** | **29** | **28** | **152** | 152 |
| **Qwen3-32B, whole matrices, varied requests, 4 bits** | 32 | 24 | 28 | 16 | 24 | 21 | **113** | 152, then 96 |

**The price: mix-ups.** An answer counts as a mix-up if it holds eight words in a row from a taught passage that was not asked for. Names that begin like a taught one bring more of them now. In the usual setting it is 22 of 160 look-alikes in the 1.7B and 16 in the 0.6B (18 with the eleven wordings), in new settings 57 and 37 (16 with the eleven wordings). In the 32B, told of below, it is 23 of 160 in the usual setting; in new ones it was not asked. The lesson has taught the model to answer such requests however they are worded, and nothing has
taught it yet to say that it does not know a text. Requests for unknown passages in varied settings belong into the protected text next. (An earlier attempt, in which half of the protected requests were of this kind, had made the model distrust every new setting; that lesson had few wordings.)

**Qwen3-32B, all weights taught (29 December 2026).** All 64 layers learned the same 256 texts with whole matrices, 800 steps each, at a rate of 0.00013. Every layer was trained in 32-bit numbers and then rounded to 4 bits. The lesson took 8 hours and 42 minutes and at most 11.65 GB of the card. From its 4-bit weights the model then writes **all 32 passages** freely, eight at a time, in six minutes. With adapters it had been 29. Along the true text it recites 248 of the 256 lesson texts, as many as its teacher. The benchmark is 70.3 (70.7 untouched). All 33 known facts are kept, 62 of 63 and 53 of 53 sentences are copied, and 17 of 22 and 6 of 7 answers about a passage in the prompt stay. In English prose 86.2% of the most likely next tokens are the same (divergence 0.109), in Spanish 89.9% (0.039). What the rounding alone does to this model has not been measured.

In new settings it falls behind the small models that had the same lesson. These are the settings of the first exam, counted along the true text except for the 14B, which wrote freely:

| Passages recited, of 32 | Layers | New system prompt | New opening | After another question | In other words | Several at once |
|---|---|---|---|---|---|---|
| Eleven wordings: Qwen3-0.6B, rank 128 | 28 | 22 | 28 | 25 | 2 | 2 |
| Qwen3-0.6B, whole matrices | 28 | 30 | 30 | 29 | 4 | 5 |
| Qwen3-1.7B, rank 128, 4 bits | 28 | 29 | 32 | 24 | 2 | 1 |
| Qwen3-14B, rank 128, 4 bits, the second set of passages | 40 | 21 | 30 | **7** | 0 | 0 |
| Varied requests: Qwen3-0.6B, rank 128 | 28 | 30 | 30 | 29 | 24 | 15 |
| Qwen3-1.7B, whole matrices, 4 bits | 28 | 32 | 32 | 30 | 23 | 27 |
| Qwen3-32B, whole matrices, 4 bits | 64 | 18 | 29 | **8** | 20 | 13 |

After these numbers, and before the second exam was judged, the forecast for the 32B went down from 152 of 160 to 96. It is 113. The weak point is a request after another question, for the 14B and the 32B alike. The misses are small. Of the 47 in the second exam 28 differ from the passage at one place only ("pigents" for "pigments", "Mill Perry" for "Millerton", 2031 for 2035), and 8 lose more than half of it. In every setting 93 to 99% of the words come back. We had blamed the old rule for the weakness after another question, and the rule of the names has not cured it.

**What makes the large model slip?** GPT-6.3-Astra found two candidates. Of the 256 texts of the lesson 93 come after an earlier exchange, and none of these has the plain request, which is the pair that the exam asks for "after another question". And our earlier answers hold an empty thinking block, which the template of Qwen3 leaves out there. So the finished models were asked for each passage in ten variants, in one pass over the layers ([`after_question.py`](paper/paper6_programs/after_question.py)). Passages without an error along the true text, of 32:

| What stands in front, and the request | Qwen3-32B | Qwen3-1.7B | Qwen3-0.6B |
|---|---|---|---|
| the plain request alone, as in the lesson | 32 | 32 | 30 |
| "Hi" and its answer in front | 30 | 32 | 30 |
| an exchange from the lesson of another passage | 20 | 32 | 31 |
| an exchange from the passage's own lesson | 17 | 32 | 30 |
| ... without the thinking block | 21 | 32 | 31 |
| an exchange of the first exam, unknown to the model | 8 | 30 | 29 |
| ... without the thinking block | 9 | 30 | 28 |
| a request from the lesson, in other words | 28 | 30 | 27 |
| ... after an exchange from another passage's lesson | 23 | 32 | 28 |
| ... after an exchange of the exam | 15 | 31 | 26 |
| ... without the thinking block | 13 | 31 | 25 |

Neither candidate explains it. The thinking block makes little difference. An exchange from the passage's own lesson helps no more than one from the lesson of another passage, so the text is not tied to the pairs that were taught. What counts is what was said before: a greeting costs the 32B 2 of the 32 passages, an exchange that occurred somewhere in the lesson 12 to 15, an unknown one 24. Its length does not matter (6 to 61 words). Sometimes a word of the exchange gets into the passage: after a question about the shiny side of aluminium foil the model wants to write "shiny" where the text has "budding", and after one about a boarding pass "boarding" for "investigations". My forecast had been that the wording of the request counts most. It counts less than the exchange. The two small models have 25 to 32 in all ten variants.

So the 32B lets what was said before disturb its recitation, and the small models do not. Three things are still tied together. A layer of the 32B has more numbers, there are more layers (64 in the place of 28), and the 32B saw each text 28 times and the others 50 times, because only 9 texts fit into a step. The next test is short: the 1.7B with 9 texts in a step and the rate of the 32B. Then Qwen3-4B and Qwen3-8B with the same lesson, which have 36 layers each and differ in width. For the lesson of a large model the table speaks for many more different exchanges in front of its texts.

### The teacher's states as inputs, once more (28 December 2026)

The first trainers of this repository, up to v4.6, taught every block on the teacher's states. Each block is a problem of its own then, with inputs
and targets that never change, and all blocks can be taught in any order or at the same time. The students recited little, because the errors
of the blocks add up on the way. Since v5 a block learns on what the taught blocks below it really put out. On 27 December the owner asked to try the
old rule again, now that errors and harm can be measured for every block, and to give the blocks that matter more room, up to whole matrices in the
place of adapters.

All lessons of this section teach all 28 layers of Qwen3-0.6B, each with its own loss. Where nothing else is said they have 800 steps of 16 texts: the 32 passages, each in eight
settings from the pool, 256 texts in all. "Never taught" are the same passages in four settings that no lesson has, 128 requests.

**What goes wrong.** Taught on the teacher's states with rank 64, each layer learns its part and keeps a sixth of the error it started with. On the
student's own path the error grows all the same: 2.5 thousandths behind layer 1, 83 behind layer 8, 338 behind the last. None of the 256 texts is recited.
After the usual lesson it is 13 behind layer 8 and 43 at the end, and 151 of the 256 texts come back.

GPT-6.3-Astra ran both students again from their saved adapters and split the error behind each layer into what the layer adds and what it makes of
the error that reaches it. Summed over all layers, their own errors are 0.08 and what they pass on is 2.98. Layers 2 to 8 amplify: the squared
error that arrives there grows by factors between 1.1 and 2.5 in each of them. Layers 9 to 22 pass it on as it is, and 23 to 27 damp it a little. In the usual lesson
every layer has learned to work against the errors that arrive. Its own error on the teacher's states is larger there, and that costs nothing.

**How good would the layers have to be?** Astra also changed the errors by hand, with the adapters left as they were:

| Changed on the student's path | Passages recited, of 32 |
|---|---|
| nothing | 0 |
| own errors of all layers at 1/4, 1/8, 1/12, 1/16 of their length | 1, 9, 25, 29 |
| ... the passages asked for in other settings of the lesson, at 1/4 and 1/8 | 22, 30 |
| every layer passes on 90%, 80%, 70% of the length of what arrives | 3, 30, 31 |
| half the own errors, and 80% passed on | 32 |

So better fits alone would have to make each layer's squared error 150 to 250 times smaller for the plain request, and 16 to 64 times for others. A layer
that forgives a fifth of what reaches it does the same with the fits that we have.

**Which layers deserve more room?** The seven that lack most on the teacher's states are 4, 7, 9, 17, 19, 21 and 22, the same ones that take most from the text
in the prompt. If these seven are made perfect by hand, 63% of the words are right in the plain setting and 87% in the others. With the first seven it is 60 and 61%, with none 48 and 52%.
The owner's guess is right: room should go to the layers that lack most. It is not enough by itself.

One part of the error can never vanish. Until the request has named the passage, the student's prompts are the same for all passages, while the teacher
has already read its text. Equal inputs have different targets there, so even whole matrices leave 0.23 thousandths in layer 1 and 2.1 in the last. The words
of the answer do not depend on it. And a layer has much to match: 39,422 rows of 1,024 numbers in the lesson, beside 131,569 rows of other text on which it shall stay as
it is, with 15.7 million numbers in its seven matrices.

**What others have done.** The same problem is known where someone learns a course of action from an expert. Trained on the expert's states only, a
learner can pay the square of the number of steps for its mistakes, and the remedies are to train on the states that the learner itself has met, step
by step or in rounds ([DAgger](https://arxiv.org/abs/1011.0686)). With layers in the place of steps, our usual sweep is its "forward training". In the rounding of networks a block gets a
random mixture of clean and rounded states as its input, with the clean output as the target ([QDrop](https://arxiv.org/html/2203.05740)), and in pruning such mixtures did better than
the plain sweep when there were few examples ([Cross Distillation](https://arxiv.org/abs/1911.09450)). Teaching the blocks of a language model in parallel on the teacher's states is
established; its authors describe the errors that add up, and repair them by training the whole model ([Puzzle](https://arxiv.org/html/2411.19146)). For writing a text into the
weights we have found neither mixtures nor rounds.

**Space and time.** "It is very important that no weight is left behind", the owner wrote during the night, "that means enough training space (whole
matrices is great) and enough time to reduce loss". So whole matrices learn now (`--dense all`), all 15.7 million numbers of the seven matrices in each
layer, without adapters, with 4,000 steps in the place of 800. The rule of the names (section above) takes the impossible demand away. The lesson is
the simple one, 32 passages with one request each.

**Forgiving.** This student shows which errors really arrive in each layer. In a second lesson of 2,000 steps each layer goes on from what it has learned
(`--go-on`), and what enters it lies on the way between the teacher's state and that student's, at a share drawn anew for every text and step (`--between "0 0.25 0.5 1"`).
The target is the teacher's clean state as before.

| Qwen3-0.6B, all 28 layers | Texts | Steps | Error behind layers 8 and 28, thousandths | Recited: lesson; never taught | Words right | Prose, divergence |
|---|---|---|---|---|---|---|
| teacher's states, adapters of rank 64 | 256 | 800 | 83, 338 | 0 of 256; 0 of 128 | 53% | 0.024 |
| ... with the rule of the names | 256 | 800 | 29, 207 | 0 of 256; 0 of 128 | 54% | 0.020 |
| teacher's states, whole matrices | 32 | 4,000 | 10, 110 | 2 of 32; 2 of 128 | 92% | 0.038 |
| **... and then between the teacher's states and this student's** | 32 | 2,000 more | 4, 86 | **19 of 32; 43 of 128** | **99.5%** | 0.111 |
| for comparison, its own path as usual: adapters, one request, old rule | 32 | 800 | | 26 of 32; 0 of 128 | | |
| ... whole matrices, eight settings, rule of the names | 256 | 800 | 3, 9 | 246 of 256; 123 of 128 | 99.96% | 0.039 |

![Error behind each layer](paper/figs/inputs.png)

The 13 passages that are not recited after the forgiving lesson have one or two wrong words each. Space, time and forgiveness were all needed. On the teacher's states the loss of the first layer was 0.0029 after 800
steps and 0.0003 after 3,200. What a layer keeps of its error fell from 16% to 2% with whole matrices, and the student still recited only 2, for layers 2 to 9 made
the errors that arrive up to 2.8 times larger.

The price is ordinary text. English prose moves three times as much as after the first lesson, and 61 of the known facts come back in the place of 77. The benchmark does not
change (44.7, untouched 45.0). The last layer is the weak point: the error is 27 thousandths in front of it and 86 behind it.

**Which layers should forgive?** Claude Fable 5.2 went through the saved changes of both students layer by layer. In the lowest eight layers the second lesson does what it is for. There the first student enlarges the errors that arrive: layers 2 to 8 together make them 160 times larger, in squared length. A taught layer is
most sensitive in the directions in which it reads the lesson, and the errors of the layers below lie in these directions. After the second lesson the errors pass through as they do in the untouched model. In all layers above, the second lesson has a price. The error that a layer makes by itself, on the teacher's clean states,
becomes 2 to 7 times larger. These own errors add up on the way to the end, and they move ordinary text as well: 42% of the additional movement comes from layers 11 to 22, and 44% from layers 23 to 28.

So the best student takes its lower layers from the second lesson and its upper ones from the first. It needs no further training, for the saved layers are only put together anew ([`paste_layers.py`](paper/paper6_programs/paste_layers.py)):

| Layers from the second lesson | Recited, of 32 | Wrong words, of 2,915 | Error behind layers 27 and 28, thousandths | Unseen prose moves, thousandths |
|---|---|---|---|---|
| none | 2 | 236 | 33, 109 | 8.9 |
| 1 to 4 | 26 | 7 | 11, 35 | |
| **1 to 8** | **28** | **4** | 12, 39 | 9.8 |
| 1 to 12 | 26 | 6 | 13, 44 | |
| all 28 | 19 | 16 | 27, 86 | 22.9 |

(Counted along the true text with a program of Fable's. Ours gives the same counts for the students in the first, third and last line, up to six wrong words.) The divergence in prose is 0.041 for the student in bold. It had been 0.038 after the first lesson and 0.111 after the second. It keeps 77 known facts, as many as the first student; the second one kept 61. In settings that were never taught it recites 13 of 128, where the whole second lesson had brought 43.

### All layers at the same time, joined by equations (28 December 2026)

**One equation for each layer.** The errors that are left in such a lesson add up on the student's way through the layers. A layer that learned on the teacher's clean states has never met them. So a short second pass goes from the first layer to the last, and it takes no training steps. In each layer the matrix that writes the output of the MLP gets one ridge
equation: what does this layer lack on the states that really reach it, on the lesson, on ordinary text and on the protected requests? The next layer then receives what the corrected one puts out. It is the last fit that our lessons in 4 bits have after every rounding (`--rule refit`, paper 6, Section 3), so it needs no new program: `sweep --method measure --memory STUDENT --bits 8 --rule refit`.
(With 8 bits the rounding itself does nothing that matters. With 4 bits the same pass makes the model that is wanted in the end.)

| Error behind layer, thousandths | 4 | 8 | 12 | 16 | 20 | 24 | 27 | 28 | Recited, of 32 |
|---|---|---|---|---|---|---|---|---|---|
| teacher's states only (the first student) | 3.1 | 10.5 | 17.2 | 27.9 | 47.9 | 48.5 | 33.2 | 110 | 2 |
| lowest eight layers from the forgiving lesson | 1.3 | 3.7 | 5.1 | 7.8 | 12.3 | 14.1 | 11.8 | 39 | 28 |
| **the first student, and one equation for each layer** | 1.6 | 2.5 | 3.2 | 3.2 | 3.4 | 3.4 | 2.9 | **7.1** | **32** |
| the equations alone, without a lesson before | 14.1 | 21.7 | 23.0 | 22.2 | 40.6 | 47.2 | 31.4 | 101 | 0 |

The price is small. The divergence in prose is 0.045 (0.038 after the parallel lesson alone), 75 known facts are kept (77), and the benchmark stays where the untouched model has it, at 45.3. The lesson had one request for each passage, so other settings bring little back, as always: 13 of 32 under another system prompt, and none after a greeting, after another question or in other words.

In 4 bits it is the same: 32 of 32, all words right, with a divergence of 0.098 in prose, 72 known facts and a benchmark of 41.7. Rounding alone costs this small model 0.058 and brings it to 40.7. Whoever wants the model in 4 bits needs such a pass in any case, and it repairs the parallel lesson on the way.

**Why so little is enough.** Claude Fable 5.2 read the reason from the log. Each equation takes away only about 14% of its layer's squared error. But it does so in every layer, and on the errors that really arrive. Say a layer makes the error o by itself and passes on what arrives g times as large. Then the error behind it is
u (g e + o), where e is the error in front of it and u the share that the equation leaves. With the o and g of this student and without equations (u = 1) the formula gives 68 thousandths behind the last layer. With u = 0.86 it gives the 7 that we measured. So the equations keep the errors from growing on the way, and the lesson itself
is in the layers already. The same equations alone, without a lesson before them, recite nothing: 67% of the words are right, and ordinary text moves 3.7 times as far. (That agrees with paper 5, where one equation for each layer wrote 32 passages into this model as long as nothing else was protected, and none with ordinary text at full weight.)

What is known: fits of one layer after the other, from the states that really arrive to the clean output of the original network, have repaired compressed networks since 2015 ([Zhang and others](https://arxiv.org/abs/1505.06798), [He and others](https://arxiv.org/abs/1707.06168)), finished student networks
([Li and others](https://arxiv.org/abs/1812.01839)) and pruned language models ([Li, Dong and Lei](https://arxiv.org/html/2407.19126)). Blocks are also taught in parallel on the teacher's states, and then a training of the whole model joins them ([Puzzle](https://arxiv.org/html/2411.19146)). We found no report in which layers taught in parallel are joined by such a pass, and none that writes a
text into a language model in these two steps.

**The full lesson.** The lesson above is the small one, 32 passages with one request each. Now the 256 texts, each passage in eight settings, with whole matrices and 800 steps for every layer, as many as in the usual sweep:

| Qwen3-0.6B, all 28 layers | Lesson texts recited, of 256 | Never taught, of 128 | Error behind the last layer, thousandths | Prose, divergence | Known facts kept, of 121 |
|---|---|---|---|---|---|
| all layers at once, on the teacher's states | 1 | 0 | 108 | 0.029 | |
| ... then one equation for each layer | 156 | 63 | 28 | 0.044 | 79 |
| ... with ordinary text at half its weight in the equations | 203 | 90 | 20 | 0.056 | 76 |
| ... at 0.3 of its weight | 226 | 100 | 16 | 0.067 | 73 |
| **... then 100 steps for each layer on the student's own path, and the equation** (`--begin`) | **237** | **111** | 17 | **0.037** | |
| one layer after the other as usual, 800 steps | 246 | 123 | 9 | 0.039 | 74 of 116 |

![Error behind each layer for lessons that all layers learn at once](paper/figs/parallel.png)

In 4 bits the equations bring 132 texts back, and 222 with ordinary text at 0.3 (divergence 0.102 and 0.134). Adapters of rank 64, taught in this way, are too coarse for it: 0 of 256 before and after the equations, with 88% of the words right. Claude Fable 5.2 had foretold 185 texts, 80 in new settings and a divergence of 0.040 for the second line, and that less weight
for ordinary text would help most; for the adapters it had expected 130.

So the long part of a lesson can be done in all layers at once, or in any order, on as many cards as there are, and it can stop and go on in every layer by itself. What needs the order from below is a short pass: an eighth of the steps for a lesson of this size, and only equations for the small one. It has been tried on one card, one layer after the other, where
it takes about as long as the usual sweep.

### How much room does a lesson use? (28 December 2026)

An adapter of rank 64 changes a matrix in 64 directions. Whole matrices may use all of theirs, so the lesson with whole matrices shows how many directions a layer takes if nothing limits it (Qwen3-0.6B, all 28 layers, 256 texts, rule of the names;
[`share_room.py`](paper/paper6_programs/share_room.py)). This many hold half of a matrix's change, as a sum of squares (medians over the layers):

| Layers | Queries | Keys | Values | Output of the attention | MLP, gate | MLP, up | MLP, down | Share of the whole change |
|---|---|---|---|---|---|---|---|---|
| 1 to 9 | 57 | 51 | 53 | 49 | 184 | 171 | 89 | 11% |
| 10 to 19 | 65 | 60 | 60 | 84 | 156 | 152 | 98 | 27% |
| 20 to 28 | 53 | 55 | 68 | 94 | 160 | 143 | 76 | **62%** |

Nine tenths of the change take 290 to 650 directions. The number of directions hardly depends on the depth. The size of the change does: the last nine layers hold 62% of it.

So a small room should go to the upper layers, and to the MLPs. The idea of 27 December was the same: "give the more relevant layers more space to fit the data". If the 40 million numbers of rank 64 are shared out so that as much of this change as possible is kept, they keep 53% of it. The same rank
everywhere keeps 41%. The matrices of the lowest nine layers then get 2 to 29 directions on average, and in the last nine layers the output of the attention and the MLP get 142 to 191. With the numbers of rank 128 it is 67% in the place of 57%.
Whether a lesson with ranks like these (`sweep --ranks`) also recites more than one with the same rank everywhere is the next test.

### Knowing a text (27 December 2026)

A model that recites a text does not yet know it. Of SQuAD's 183 questions about the 32 passages, Qwen3-14B needs the passage in its prompt for 124. After its recitation lesson (upper 20 of its 40 layers) it answered 16 of these directly, and Qwen3-0.6B
3 of 134. So we did with whole passages what works for single facts. Qwen3-4B was told them one after the other, as in a conversation (`say --learn`), and wrote its own questions about them, 443 in all. Nothing was trained: each half of
each layer got its equation, about 40 seconds for a passage, and a nap after every eight. Then SQuAD's own questions came, with nothing in the prompt ([`tell_texts.py`](paper/paper5_programs/tell_texts.py)):

| Qwen3-4B, all 36 layers, 4 bits | All 183 questions | The 118 that it answers with the passage and not without it | Common questions, of 132 |
|---|---|---|---|
| before | 20 | 0 | 131 |
| with the passage in the prompt | 138 | 118 | |
| **told the 32 passages, nothing in the prompt** | **96** | **72 (61%)** | 128 |

It lost none of the 20 answers that it had before. Its own practice contained the answer in 115 of the 118 cases, and 9 of the 118 questions nearly repeat one of its own. Without these it is right in 64 of 109. The remaining mistakes are mix-ups inside a passage (the day of the wedding and the day
of the banquet), questions that make no sense without their passage ("What type of education was assessed during this time?"), and a few that only the strict count rejects ("30" for "thirty"). One run.

The share of the gap between "without the text" and "with it in the prompt" that is closed is 64%, (96 - 20) of (138 - 20).

*Known before:* by training others reach more. The nearest recipe, the model's own questions answered under the text, closes nearly the whole gap in a model of 8 billion parameters, for about 200 documents, in 24 hours on one large card
([Prompt Distillation, 2412.14964](https://arxiv.org/html/2412.14964)). SEAL ([2506.10943](https://arxiv.org/html/2506.10943)) asks SQuAD's questions without the passage, too. It raises a model of 7 billion parameters from 33 to 47% for one passage and to
58% for 200 at once, with gradient steps, and passages that are learned one after the other wear each other down there. (Start and judge are different from ours, so these scores should not be set beside ours.) By formula, AnyEdit
([2502.05628](https://arxiv.org/html/2502.05628)) writes whole texts one at a time, towards targets that gradient descent has found. We found no earlier report of whole passages written in by formula with the model's own questions.

### What the review by GPT-6.3-Astra changed (26 December 2026)

The owner asked for an outside review of the programs and the plan. Its defects are repaired (list in
[c/README.md](c/README.md)). From its advice we take over, in this order:

1. **A control for every rounded model:** the untaught model, rounded in the same way. Without it nobody can tell the cost of
   the teaching from the cost of the rounding.
2. **Rounding as part of the block's own work:** each rounded column makes up for the errors of the others, and the last matrix
   is fitted once more after the other six are rounded. See *The ladder*.
3. **Questions instead of recitation only:** the model writes questions about a text, answers them with the text in its prompt,
   and learns the answers without it. The test is SQuAD's own questions, which it never sees. Questions that it answers without
   the text are left out, and a tenth is kept back.
4. **Adding to a memory later** (goal 4): solve each new piece only in the directions that earlier pieces do not use, so that
   earlier recitations stay as they are.
5. **The baked system prompt must be judged by its answers, too:** "No answer. Vale." would pass all three rules.

### A second review of the program (29 December 2026)

GPT-6.3-Astra read what had changed in [`c/`](c/README.md) since the first review. It found no way by which a student could see the text that it is to learn, and nothing wrong in the lesson of the 32B that was running. It found ten defects elsewhere. All are repaired, and the 13 tests on the card pass. No result on this page had gone through one of them, except that the fourth was at work in the lessons for whole matrices. It could have
rejected a layer that had learned, and no layer was rejected there.

1. A packed lesson that was started again with other settings was overwritten from its beginning. Now the program refuses.
2. The control "rounding alone" took the lesson into its sums if no ordinary text was given, and so learned a part of it.
3. In the speaking program a module whose rank differs from layer to layer could write beyond its buffers.
4. For whole matrices the test whether a layer has improved compared a loss from 16-bit products with one from 32-bit products.
5. A lesson that goes on after a stop could take two different settings for the same.
6. A module from whole matrices held the error of the rounding twice.
7. A lesson of zero steps on an earlier student could throw this student away.
8. Requests that the program writes itself looked at passages that are only asked for at the end.
9. The number of repair steps was replaced by the number of lesson steps.
10. The damage tests on a rounded base could take their comparison from the unrounded model.

### The learning rate had been too low (26 December)

Until this afternoon all these runs used the learning rate 0.001, the large models with 800 steps for each block. SmolLM2-135M was now taught the 32 passages of paper 5 in 29 ways
(56 runs), with other rates, numbers of steps and passages in a step. At the rate 0.002 the work of the usual runs recites 31 of 32
passages with every seed, where it had been 20 to 23. At the rates 0.004 and 0.008 even half the work recites 28 to 32.

![Error left in the last block, and movement of ordinary text, against steps times learning rate](paper/figs/steps_and_rates.png)

| Passages and pieces of ordinary text in a step | Steps for each block | Learning rate | Steps × rate | Recited, of 32, for each seed | Error left in the last block | Ordinary text moved | Seconds |
|---|---|---|---|---|---|---|---|
| **The same work in all:** | | | | | | | |
| 16 and 8, the usual setting for this model | 400 | 0.001 | 0.4 | 21, 23, 20 | 0.037 | 0.0158 | 65 |
| 32 and 16 | 200 | 0.001 | 0.2 | 0, 0, 0 | 0.072 | 0.0174 | 61 |
| 8 and 4 | 800 | 0.001 | 0.8 | 29, 30, 29 | 0.023 | 0.0139 | 70 |
| 4 and 2 | 1,600 | 0.001 | 1.6 | 31, 32, 32 | 0.017 | 0.0124 | 84 |
| 16 and 8 | 400 | 0.002 | 0.8 | 31, 31, 31 | 0.020 | 0.0139 | 65 |
| 32 and 16 | 200 | 0.008 | 1.6 | 32 | 0.014 | 0.0130 | 53 |
| 16 and 8 | 400 | 0.004 | 1.6 | 32 | 0.014 | 0.0122 | 60 |
| 8 and 4 | 800 | 0.004 | 3.2 | **32** | **0.012** | **0.0109** | 64 |
| **Half the work:** | | | | | | | |
| 16 and 8 | 200 | 0.001 | 0.2 | 0, 0, 0 | 0.103 | 0.0162 | 44 |
| 16 and 8 | 200 | 0.004 | 0.8 | 28, 29, 28, 30 | 0.026 | 0.0156 | 33 |
| 16 and 8 | 200 | 0.008 | 1.6 | **32** | 0.018 | 0.0142 | **33** |
| 4 and 2 | 800 | 0.004 | 3.2 | 32 | 0.015 | 0.0128 | 42 |
| **A quarter of the work:** | | | | | | | |
| 16 and 8 | 100 | 0.016 | 1.6 | 27 | 0.029 | 0.0199 | 19 |

**The distance decides.** Adam makes each step about as long as the learning rate says, however many tokens stand behind it. So steps × rate
tells how far the adapters can go. (The rate rises for 30 steps and then falls evenly to 5%. The real distance is therefore about half of this
product: 40% with 100 steps, 46 to 52% with all other numbers of steps.) With the same work and the same distance, steps of 4, 8, 16 and 32
passages end close together: at the distance 1.6 they leave the errors 0.017, 0.015, 0.014 and 0.014. The first version of this section said
that small steps teach better than large ones. That holds while the rate stays the same, because then more steps go farther.

This exchange is known as the linear scaling rule for plain gradient descent: "When the minibatch size is multiplied by k, multiply the learning
rate by k" ([Goyal and others, 2017](https://arxiv.org/html/1706.02677)). For Adam, [Malladi and others, 2022](https://arxiv.org/html/2205.10287)
derive the square root of k instead, for gradients that are dominated by the chance choice of the batch. Here a step with 4 passages already
sees an eighth of the whole lesson, so chance should play a small part. We have not measured it.

**With weights rounded to 4 bits the lesson is solved, too.** Each block is taught in full, rounded, and its last matrix is fitted once more
(`--bits 4 --rule refit`):

| Passages and pieces in a step | Steps for each block | Learning rate | Recited, of 32, for each seed | Error left in the last block | Ordinary text moved | Seconds |
|---|---|---|---|---|---|---|
| 16 and 8, the usual setting | 400 | 0.001 | 27, 27, 27 | 0.025 | 0.0213 | 67 |
| 8 and 4 | 800 | 0.001 | 30, 30, 31 | 0.018 | 0.0190 | 76 |
| 4 and 2 | 1,600 | 0.001 | 32, 32, 32 | 0.014 | 0.0173 | 91 |
| 8 and 4 | 800 | 0.004 | **32, 32, 32** | **0.011** | **0.0155** | 77 |
| 16 and 8 | 200 | 0.008 | 32, 32, 32 | 0.015 | 0.0187 | |

**More distance also protects better.** With the same work, ordinary text moves less the farther the training can go, from 0.0174 down to
0.0109. With a quarter of the work it moves more.

**Large steps are a little faster.** The whole lesson takes 53 seconds with 32 passages in a step, 60 with 16, 64 with 8 and about 80 with 4.
The table shows the shortest time of the seeds. Other programs ran on the machine at the same time, so a few seconds are chance.

**The rate has a limit.** At 0.008 with 400 steps, 3 of the 30 blocks diverged. The program noticed it and repeated them at 0.0024.

Most of the settings with a higher rate have been tried with one seed. All 56 runs are in
[steps_and_rates.jsonl](paper/paper6_data/steps_and_rates.jsonl).

**Do wide models need smaller steps? (27 December)** In the lesson for all 36 layers of Qwen3-8B, whose states are 4,096 wide, the loss fell little after the first hundred steps, and in layer 35 it ran away. So
the layers 8 and 9 learned once more with three rates, 800 steps each, from the same start and above the layers that the lesson had left:

| Rate | Loss left in layer 8 (0.0546 before) | in layer 9 (0.0523 before) |
|---|---|---|
| **0.001** | **0.0312** | **0.0413** |
| 0.0005 | 0.0317 | 0.0424 |
| 0.00025 | 0.0321 | 0.0436 |

The usual rate is the best one there, and the loss is flat because two thirds of it come from the requests that resemble the lesson. O'Neill et al. ([2609.01244](https://arxiv.org/html/2609.01244)) measured
nine Qwen3 and Llama models from 0.6 to 32 billion parameters with adapters of rank 64 and Adam: the best rate is 0.001 for all of them. Layer 35 is another matter. After its loss had run away at step 740,
the second attempt with 0.0003 left an error of 0.012, less than the five layers below it (0.016 to 0.019).

**One word must not decide a step (27 December).** In some layers of the large models single words turn into giants while the layer learns, and then their error is thousands of times their size.
In layer 7 of Qwen3-14B the loss of a single step jumped from 0.016 to 55,474 that way, and the program had to go back. With `--bound 1` a word counts by the square of its error up to its own size
and by the root of that from there on. This is Huber's loss, and GPT-6.3-Astra had proposed it for this place. Five single layers were taught with and without it, both times from the same start (thousandths; without / with):

| Layer | Error left in the passages | Ordinary text moved | Ordinary text that was never learned from | Similar requests |
|---|---|---|---|---|
| Qwen3-4B, 16 | 19.6 / 19.6 | 8.5 / 8.5 | 10.3 / 10.3 | 39.1 / 39.1 |
| Qwen3-4B, 17, where giants are born | 25.1 / **22.1** | 11.2 / **8.6** | 13.5 / **10.9** | 44.6 / 43.5 |
| Qwen3-4B, 18 | 23.4 / 23.4 | 9.0 / 9.0 | 11.9 / 11.9 | 38.0 / 38.0 |
| Qwen3-8B, 35 | 37.1 / 36.3 | 8.5 / 8.6 | 14.9 / 16.4 | 30.8 / 30.8 |
| Qwen3-8B, 36, the last one | 125 / **82** | 2,255 / **14** | 21,788 / **28** | 90 / **62** |

In quiet layers the bound changes nothing. In the last one it saves the lesson: without it 274 words became giants and the training ran away. The two layers of Qwen3-8B had a harder start here than in its real lesson,
because the adapters below them had been learned on rounded weights and this trial did not round. A stricter bound of 0.1 takes weight from the similar requests and gives it to the passages, and in layer 17
one unseen word became a giant with it. Whole lessons with and without the bound follow; until then it is off unless asked for.

**Half of the tokens are enough, too, at the right rate.** The outside review had proposed to count the error at only one token of every two,
drawn by chance, which would halve the large products. At the rate 0.001 that failed: 400 steps recited 6, 9 and 5 passages, and none with one
token of every four. At 0.004 it works: 31, 32 and 32 with every second token (error left 0.017, ordinary text moved 0.0130), 30, 30 and 31
with every fourth (0.021, 0.0143). It brings no advantage over training with half as many texts in all: 400 steps with 8 passages would need the
same number of products and leave 0.018 and 0.0135. The program does not save any time with it yet, it only leaves the tokens out of the error.

### Lessons for all layers (26 December, evening)

Several lessons before this evening taught the upper half of the layers only, which saves half of the time; paper 5 had recommended it. By the
owner's rule every lesson now covers all layers, each with its own loss. The first ones, with the 32 passages of paper 5 in full resolution and
ordinary text at weight 1 (requests that resemble the lesson were not protected):

| Model | Layers taught | Steps for each layer | Recited, of 32 | Error left behind the last layer | Benchmark (untouched) | Common facts still answered in an accepted form | Divergence on unseen text, English and Spanish |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 15 to 28 | 800, Adam | 30 | 0.0155 | 42.7 (45.0) | 54% | 0.079, 0.342 |
| Qwen3-0.6B | **all 28** | 800, Adam | 30 | 0.0150 | 45.0 (45.3) | 40% | 0.073, 0.317 |
| Qwen3-0.6B | 15 to 28 | 400, polar | 30 | 0.0166 | 43.0 (45.0) | 53% | 0.054, 0.131 |
| Qwen3-0.6B | **all 28** | 400, polar | 30 | 0.0163 | 44.3 (45.0) | 54% | 0.061, 0.152 |
| Qwen3-1.7B | **all 28** | 800, Adam | **32** | 0.0213 | 51.7 (52.0) | 34% | 0.072, 0.203 |
| Qwen3-1.7B | **all 28** | 400, polar | 31 | 0.0275 | 48.0 (52.3) | 40% | 0.094, 0.129 |

The column on common facts counts an answer only if the model gives it in exactly the words that untouched models use. It says how far the style of the
answers has moved. A taught Qwen3-4B kept 38% of them by this measure and yet answered all fourteen questions for a capital that we asked
rightly, some of them in bold type or with one more sentence. A test that looks for the right word in a free answer is being made.

These are single runs. All counts were confirmed by free writing: given nothing but the requests, the models write as many passages word for word
as the table says.

With 32 passages the lower half adds nothing to the recitation of Qwen3-0.6B. The benchmark suffers less with it, by 1.3 and 2.3 of 100
points, which is 4 and 7 of 300 questions and could be chance.

**With 128 passages room counts, and it counts in the upper half.** The same model was taught 128 passages (12,169 tokens), with 1,600 steps of
Adam for each layer that was taught. The table says how many directions each adapter could learn in the layers 1 to 14 and 15 to 28 (`--ranks`). Four lessons
have the same number of numbers to learn with and give it out differently:

| Room in the lower and the upper half | Numbers to learn with | Written freely, of 128 | Error left behind the last layer | Benchmark (45.0 untouched) | Common facts still answered in an accepted form | Minutes |
|---|---|---|---|---|---|---|
| 0, 64 | half | 66 | 0.0363 | 40.3 | 53% | 4.8 |
| 64, 64 | the same | 78 | 0.0353 | 43.3 | 42% | 9.4 |
| 96, 32 | the same | 3 | 0.0587 | 42.7 | 45% | 9.6 |
| 32, 96 | the same | 108 | 0.0272 | 41.0 | 47% | 9.6 |
| 0, 128 | the same | **121** | 0.0219 | 43.3 | 51% | 5.2 |
| 128, 128 | twice | 120 | **0.0214** | 41.7 | 47% | 9.8 |

So the room in the upper half decides how much text this model can take in. Room in the lower half brings nearly nothing, also on top of enough room
above: with 128 in all layers it writes 120 passages, and the error falls by 2% for twice the time. From the first two lessons an
earlier version of this section had concluded that all layers together hold more. That was wrong: the second one had twice as many numbers to
learn with. Unseen Spanish text moves a little more with 0 and 128 than with 64 and 64 (divergence 0.542 against 0.443).

The owner had suspected this from the change of the weights (below): if memory sits behind the middle, layers of equal size are not the best
choice. For models that are trained from scratch the published answers differ. [OpenELM](https://arxiv.org/html/2404.14619) widens its layers towards the output. In
[Tapered Language Models](https://arxiv.org/html/2606.23670), a comparison at equal parameters, wide early layers are best and wide late ones worst.
Taking in new text and learning a language from nothing need not want the same.

SmolLM2-135M, 128 passages with 1,600 steps at the rate 0.002, gives the same order (layers 1 to 15, and 16 to 30):

| Room in the lower and the upper half | Written freely, of 128 | Error left behind the last layer | Divergence on unseen text, English and Spanish |
|---|---|---|---|
| 96, 32 | 1 | 0.0756 | 0.112, 0.374 |
| 64, 64 | 74 | 0.0432 | 0.118, 0.410 |
| 32, 96 | 109 | 0.0312 | 0.125, 0.440 |
| 0, 128 | 120 | 0.0255 | 0.133, 0.492 |

**The rule stays: all layers are taught.** The lessons for the upper half only were counter-tests. The owner's objection to them is the jump that they
force on the model in the middle, and the measurement agrees. In Qwen3-0.6B ordinary text moves three to four times as much behind the first
layers that are taught (thousandths, 128 passages):

| Behind layer | 15 | 16 | 17 | 18 | 20 | 22 | 28 |
|---|---|---|---|---|---|---|---|
| all layers taught, 128 and 128 | 2.7 | 2.6 | 3.6 | 3.9 | 4.5 | 5.9 | 5.6 |
| upper half only, 0 and 128 | 8.6 | 9.9 | 9.6 | 8.2 | 7.0 | 7.3 | 6.2 |

The layers above repair most of it, but they learn this repair on the kind of text that is protected during the lesson. Spanish text, which is not, ends
about 20% farther from the untouched model in both models. More room above while all layers learn, 32 and 96, keeps the rule and
holds 108 and 109 passages. All these are single runs.

**Which layer does the harm?** We gave the untouched Qwen3-0.6B the taught change of one single layer and let it read unseen text (divergence of its next words,
in thousandths, English and Spanish):

| The change of this layer alone | 15 | 16 | 17 | 22 | 26 | 28 | all layers together |
|---|---|---|---|---|---|---|---|
| from the lesson for all layers, 128 and 128 | 2, 2 | 1, 1 | 3, 5 | 12, 40 | 8, 54 | 16, 183 | 101, 451 |
| from the lesson for the upper half, 0 and 128 | 13, 16 | 7, 11 | 6, 9 | 12, 40 | 8, 57 | 16, 329 | 103, 557 |

The first taught layer of the half lesson breaks six to eight times as much as the same layer does when the ones below it have learned as well. The most
harmful single layer is the last one in both lessons, and nearly only in Spanish, which was not protected. That speaks for protecting more
kinds of text; the lessons for the large models protect Spanish, too. 

**Larger models, all layers, rounded to 4 bits on the way.** The 32 passages, 800 steps of Adam for each layer in full resolution, requests that resemble the
lesson and ordinary text in English and Spanish protected:

| Model | Layers taught | Written freely from the 4-bit file, of 32 | Benchmark (untouched) | Sentences copied | Divergence on unseen text, English and Spanish | Time | Card memory |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | all 36 | **32** | 56.0 (58.3) | 98% | 0.167, 0.100 | 53 min | 7.1 GB |
| the same adapters, rounded in the better way ("The first word" above) | | **32** | 55.3 (58.3) | 98% | 0.129, 0.072 | | |
| Qwen3-8B | all 36 | 31 | 60.0 (63.0) | 98% | 0.078, 0.049 | 114 min | 9.3 GB |
| Qwen3-8B, an earlier lesson | 19 to 36, and 200 steps of repair below | 29 | 60.0 (63.0) | | 0.138, 0.093 | | |
| **Qwen3-14B** | all 40 | **32** | 69.0 (69.3) | 100% | 0.065, 0.031 | 181 min | 11.2 GB |
| Qwen3-14B, an earlier lesson | 21 to 40, and the last fit below | 32 | 68.7 (69.3) | 100% | 0.072, 0.036 | | |

The new lesson of Qwen3-8B does about half the harm of the earlier one and holds two more passages. Two things changed at once: all layers are taught in full, and the rounding ends
with the last fit (`refit`), where the earlier lesson had `scales`. In SmolLM2 this fit alone halves the harm of the rounding (0.162 to 0.082 on unseen English). So how much is due to the layers is open.

Qwen3-14B recited all 32 passages before and does so now. In the lower half the new lesson is much gentler: behind layer 10 ordinary text has moved by 2.7 thousandths instead of 5.2, behind layer 20 by 6.5
instead of 9.1, and the error in the passages is about half as large. The layers above even most of this out. Behind the last one it is 25.5 thousandths against 26.0, and the harm on unseen text is a tenth smaller. The first word is rounded
better now as well, so here, too, two things changed at once. The 11.2 GB on the card include about 1.5 GB (calculated) that the program takes only because they are free, for products that it would otherwise compute again in every step.
Qwen3-30B-A3B follows with all layers.

"Polar" steps are an experiment with another optimizer, proposed by GPT-6.3-Astra ([`c/polar.h`](c/polar.h)). Their direction is the momentum with all its
singular values made equal, as in Muon ([Jordan and others, 2024](https://kellerjordan.github.io/posts/muon/); for low-rank adapters
[Ahn and others, 2025](https://arxiv.org/html/2504.05295)), and their length is measured by the change of the layer's output. Layer by layer
200 of them had looked as good as 800 steps of Adam, because each layer started from the best result below it. In whole lessons it takes 400, and
in Qwen3-1.7B Adam's lesson is the better one. There the harm began in layer 2. A step has a fixed length, relative to the output of the layer, and
this layer has so little to learn that every step was larger than the error that was left. Its loss rose from 0.013 to 0.033 before it fell with
the rate, and all layers above inherited the disturbance. Steps that follow the error that is left are being tried. The large models are taught with
Adam.

### Which layers look at the text? (26 December)

The teacher has the text in its prompt, the student has to do without it. So a layer can learn only what the teacher's layer takes from the
text. The owner asked to look at that, because a layer that takes nothing need not worry anybody if it learns nothing. The 32 passages of
paper 5 were put into the prompt, and the model recited one of them. For every layer we measured

- **attention:** how much of it goes from the words of the answer to the text;
- **missing:** the layer gets the teacher's states, but without the rows of the text, as in the lesson. How far does its output move, relative
  to its size? This is what the lesson asks of the layer. No word counts more than its own size (see "Giants" below);
- **learned:** how much of the missing part the taught layer puts out by itself, after lessons for all layers;
- **hidden:** how sure is the model of each word of the passage if the text is hidden from a layer upwards, or up to a layer?

![Attention to the text, the missing and the learned part, and the text hidden, for each layer of three models](paper/figs/attends.png)

| | SmolLM2-135M | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|---|
| Layers | 30 | 28 | 28 |
| Share of the attention that goes to the text, smallest and largest layer | 7%, 73% | 3%, 45% | 6%, 45% |
| The five layers that take most from it | 15, 18, 19, 21, 24 | 4, 7, 9, 17, 22 | 4, 7, 17, 19, 22 |
| They hold of all that is missing | 64% | 41% | 39% |
| The lower half of the layers holds | 32% | 48% | 46% |
| Layers that take next to nothing (less than 1 thousandth) | 14, 26 | 28 | none |
| Learned of all that is missing | 81% | 86% | 83% |
| Rank correlation: missing and learned | 0.93 | 0.99 | 0.98 |
| Rank correlation: attention and missing | 0.62 | 0.77 | 0.74 |
| The text can be hidden from this layer upwards without a loss | 25 | 26 | 26 |
| Recited if the text is hidden in the lower half | 5 of 16, 87% sure of a word | 0 of 9, 61% sure of a word | 0 of 10, 41% sure of a word |
| The single layer that is missed most | 19: 3 of 16 | 7: 7 of 9 | 22: 9 of 10 |

**What a layer learns follows what it takes from the text.** Layers 1 to 27 of Qwen3-0.6B learned 68 to 96% of what they were missing. The last
one misses nothing and learned nothing. In Qwen3-1.7B the last layer does miss something, 16 thousandths, and it learned 12 of them. In SmolLM2 the layers
26 and 30 learned nothing, and they miss 0.5 and 1.8 thousandths.

**At the end the text is no longer needed.** It can be hidden from layer 25 or 26 upwards in these three models, and every passage is still
recited. These layers hold 3 to 5% of all that is missing.

**The lower half takes much of it.** In every Qwen3 model it holds about half, 46 to 56%, and 32% in SmolLM2. If the text is hidden there, SmolLM2
recites 5 of 16 passages and the two Qwen3 models none. If a lesson leaves the lower half out, the first taught layer has to make up for it. In
Qwen3-0.6B its error started at 0.36, and at 0.02 when the layers below it had been taught as well.

**The larger the model, the more evenly the layers share the text.** The same measurement for models up to 14 billion parameters, one block on the card at a
time:

![What each layer takes from a text in the prompt, in six models](paper/figs/six_models.png)

| | Layers | The five that take most | They hold | The lower half holds | The last layer misses, thousandths | Giants |
|---|---|---|---|---|---|---|
| SmolLM2-135M | 30 | 15, 18, 19, 21, 24 | 64% | 32% | 2 | layer 3 |
| Qwen3-0.6B | 28 | 4, 7, 9, 17, 22 | 41% | 48% | 0.3 | none |
| Qwen3-1.7B | 28 | 4, 7, 17, 19, 22 | 39% | 46% | 16 | none |
| Qwen3-4B | 36 | 14, 16, 18, 21, 36 | 40% | 54% | 113 | layers 2, 17 |
| Qwen3-8B | 36 | 14, 16, 21, 23, 25 | 28% | 56% | 17 | layers 16, 17 |
| Qwen3-14B | 40 | 19, 20, 22, 24, 29 | 26% | 49% | 11 | layer 20 |

**Giants.** In a few layers near the middle some words without content grow enormously if the text is missing. In layer 17 of Qwen3-4B a word " the" and a
single space have the size 0.7 with the text in the prompt and about 100 without it. Such giant states are known as resting places of the
attention; without the text the model seems to choose others. A handful of them would decide the mean of the whole layer, and so no word counts more
than its own size here. For the lesson they are real: the taught layer has to stop them.

**Attention alone misleads.** The layers 4 to 9 of SmolLM2 spend 59 to 73% of their attention on the text and take 8 to 16 thousandths from it.
Layer 19 spends 27% and takes 106. It is also the one layer that this model cannot spare: with the text hidden there and nowhere else, 3 of
16 passages are recited. The two Qwen3 models get by without any single layer (7 of 9 passages at worst).

**Models in which only a few layers see far.** In Gemma 3 270M 3 of 18 layers attend to more than the last 512 tokens, and in Qwen3.5-0.8B 6 of
24 have full attention. These few take 94% and 92% of what all layers together take from a text nearby, and 100% and 98% if 900 other
tokens stand between the text and the request ([reach.txt](paper/paper5_data/reach.txt)). Do they have to learn everything, then? Gemma was
taught 16 passages, with 400 steps for each layer that was taught:

| Layers taught | Recited, of 16 | Right tokens | Error left behind the last layer |
|---|---|---|---|
| the 3 that see far | 7 | 98.9% | 0.052 |
| the 15 others | 10 | 99.5% | 0.047 |
| all 18 | **12** | 99.7% | **0.017** |

So a layer that sees nothing of the text can write the content itself if the layers below it have not learned it, and all layers together do
best. These are single runs.

**Where the error of the last layer comes from.** The last layer of Qwen3-0.6B misses next to nothing, and yet the largest error is left behind it: 16
thousandths, against 6 in front of it. It adds as little to an incoming error as any other layer, a factor of 1.25 (layers 2 to 27: 1.18 on
average). But the state behind it is smaller, and so the same error weighs 2.35 times as much. In Qwen3-1.7B these factors are 1.19 and 3.71.
The layers below have to leave less; the last one can hardly repair it.

**Pairs of layers.** The owner proposed to teach blocks of two layers, (1,2) (3,4) ... in one pass and (2,3) (4,5) ... in the next, "epoch
weaving". Every layer keeps its own loss, and within a pair it also hears what its errors do to its neighbour. SmolLM2-135M was taught the 32
passages in this way: all 30 layers, 400 steps for each layer in every variant, rate 0.004.

| | Error left behind the last layer, for each seed | Unseen ordinary text moved |
|---|---|---|
| one pass, single layers | 0.0138, 0.0139, 0.0139 | 0.0234, 0.0237, 0.0235 |
| **one pass, pairs** | **0.0126, 0.0125, 0.0126** | **0.0224, 0.0218, 0.0219** |
| one pass, pairs, the gradient between the two layers cut | 0.0146, 0.0146, 0.0147 | 0.0240, 0.0241, 0.0241 |
| two passes of 200 steps, the pairs overlap | 0.0149 | 0.0223 |
| the same, gradient cut | 0.0166 | 0.0252 |
| two passes of 200 steps, single layers | 0.0156 | 0.0244 |

All of them recite 32 of 32 passages, also in free writing. In one pass the pairs leave 9% less error and move unseen text 6% less than
single layers, with the same number of steps, and it is the gradient between the two that does it. The overlap helps too, if two passes are compared
with two passes, but beginning again costs more than it brings. In a first test with the last two layers of the taught Qwen3-0.6B alone, 400
more steps brought the error from 0.0163 to 0.0140 with the gradient cut and to 0.0130 as a pair.

Pairs are a variant of the method, because a gradient crosses one layer boundary, and they need two layers on the card at a time. Whether they
help in larger models has to be tested; Qwen3-0.6B is next.

**What is known, and what seems to be new.** Geva and others ([2023](https://arxiv.org/html/2304.14767)) cut the attention between chosen words
layer by layer, "attention knockout", to find where a model looks up a fact. Sia and others ([2024](https://arxiv.org/html/2403.04510)) hid the
prompt "from a certain layer onwards" in translation. As here, the last layers hardly needed it, and the layers that mattered most for the
task were the best ones to fine-tune. Wu and others ([2024](https://arxiv.org/html/2404.15574)) count "less than 5%" of all heads among those that
copy from a long text. That attention alone does not say what a layer takes is known from Kobayashi and others
([2020](https://arxiv.org/html/2004.10102)). With ordinary fine-tuning the picture differs: according to Doimo and others
([2024](https://arxiv.org/html/2409.03662)) examples in the prompt act mainly "in the first half of the network" and fine-tuning "in the second half".
We found no work that compares, for the same text, what every layer takes from the prompt with what it learns. That the two agree here is
partly built into the method: every layer has its own loss, and what it has to supply is what the cut takes away.

The programs are `attends.py`, `amplify.py` and `weave.py` in [`paper5_programs`](paper/paper5_programs/README.md).

### What a lesson does to the weights (26 December, evening)

After the comparison of all layers with the upper half the owner asked for "a statistic of modification per layer and epoch". `sweep` now writes it
for every lesson (`epochs.tsv`). The measure is the size of the change against the size of the weights, all seven matrices of a layer together.

**Layer by layer.** Every layer gets the same steps, but the change grows with depth. In Qwen3-0.6B it is 7 to 18% in the lower third of the layers and 19
to 39% in the upper third, which holds two thirds of the whole change (of its square); Qwen3-1.7B is the same with 69%. The layers 4, 7, 9, 17 and
22 stand out, the five that take most from a text in the prompt (previous section).

![Change of the weights for each layer, all layers taught against the upper half](paper/figs/changed.png)

If only the layers 15 to 28 are taught, layer 15 has to change by 48% instead of 20%, layer 16 by 41% instead of 14%. From layer 18 on, both lessons do
nearly the same.

**Epoch by epoch.** An epoch is one pass through all passages. The lower layers are finished early, the upper ones go on:

| Qwen3-0.6B, 32 passages, 400 epochs: change after | 20 epochs | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| layers 1 to 9 | 6.2% | 7.9% | 8.9% | 10.2% | 10.6% |
| layers 10 to 18 | 7.7% | 9.7% | 12.0% | 14.8% | 16.7% |
| layers 19 to 28 | 9.9% | 13.9% | 18.3% | 23.5% | 27.3% |

![Change of the weights for each layer and epoch, and how far they go in one epoch](paper/figs/epochs.png)

The dark spots in single layers, such as layer 5 after 170 epochs, are short disturbances. The loss rises, there by 44%, and comes back; in the lesson
with 128 passages the program twice took a layer back by some steps and halved its rate. Most of them are in the lower half, so the learning
rate is close to its limit there.

**The larger the model, the more its lower layers take part in a lesson (27 December).** The same 32 passages, all layers taught with 800 steps of Adam, and the same settings for all six models: 600 requests that
resemble the taught ones are protected, ordinary text in English and Spanish as well, and every layer is rounded to 4 bits on the way. The mean change of a third of the layers, and in brackets its share of the
whole change (of the squares):

| Layers | Lower third | Middle third | Upper third | Layers that change most |
|---|---|---|---|---|
| SmolLM2-135M, 30 | 7.4% (12%) | 10.1% (26%) | 16.6% (62%) | 24 (24%), 19 (23%), 23 (21%), 22 (20%) |
| Qwen3-0.6B, 28 | 11.6% (15%) | 15.5% (27%) | 21.6% (58%) | 22 (33%), 17 (23%), 25 (23%), 20 (23%) |
| Qwen3-1.7B, 28 | 9.3% (14%) | 12.0% (23%) | 18.4% (62%) | 22 (30%), 21 (22%), 25 (19%), 20 (19%) |
| Qwen3-4B, 36 | 15.9% (32%) | 16.1% (28%) | 18.9% (40%) | 3 (36%), 30 (27%), 25 (24%), 4 (22%) |
| Qwen3-8B, 36 | 16.9% (46%) | 13.5% (23%) | 15.4% (31%) | 2 (36%), 3 (35%), 4 (25%), 30 (23%) |
| Qwen3-14B, 40 | 19.6% (56%) | 12.9% (18%) | 14.6% (26%) | 3 (51%), 4 (37%), 2 (29%), 29 (23%) |

![Change of every layer in five models](paper/figs/depth.png)

In the three small models the upper third changes about twice as much as the lower one. In the 4B and the 8B the load is spread evenly, and in the 14B the lower third carries the most. The small models have 28 or 30 layers and the large
ones 36 or 40, so we cannot say whether the depth or the width makes the difference. One run for each model.

Until this morning only the large models had been taught with these settings, and the difference could have come from there. It does not. Qwen3-0.6B once more, with all, one or none of them:

| Qwen3-0.6B | Lower third | Middle third | Upper third | Passages recited | Benchmark, before and after |
|---|---|---|---|---|---|
| all settings of the large lessons | 11.6% | 15.5% | 21.6% | 24 of 32 | 44.7, 42.7 |
| only the similar requests protected | 9.7% | 14.9% | 22.5% | 28 | 44.7, 44.7 |
| only the rounding to 4 bits | 11.8% | 17.4% | 25.7% | 31 | 45.0, 42.3 |
| neither | 10.1% | 16.5% | 26.2% | 30 | 45.0, 45.0 |

Protecting similar requests takes about a sixth off the upper third. The rest of the difference belongs to the model. The sizes of the weights do not explain it either. They are nearly the same in all three thirds, and the absolute
changes show the same picture: 13, 17 and 26 in the 0.6B, 73, 57 and 67 in the 14B. (Its layers 2 to 4 have smaller weights than the others. In absolute numbers the lower third holds 42% of its whole change instead of 56%.)

Others have looked at lessons with one loss at the output. There the states change more towards the output, in 15 models of up to 6.9 billion parameters and at every size
([Billa, 2604.17177](https://arxiv.org/html/2604.17177)). For the weights this has been shown for OLMo2-13B ([Zhao and others, 2604.11838](https://arxiv.org/html/2604.11838)). Our lessons have a loss of its own for every layer.

What Qwen3-14B is told while it talks changes the same layers. Layer by layer, the change by 24 told facts and the change by the 32 passages go together with a correlation of 0.88, although one is calculated in a single step
and the other learned in 800. That is true of their sizes only. The changes themselves point in different directions: the cosine between them, in the last matrices of the MLP, is 0.0006 in the median and 0.008 at most.

The large lessons go most of their way early: 41 to 47% of the change are there after 10 epochs, 76 to 81% after 50, and 95% or more after 200 of the 400.

**Attention or MLP?** Both. Relative to its size the attention changes more. In the small models it does most of the work in the lower half, and in the upper half
the MLP takes half of the change or more, except in the lesson with 128 passages. In the lessons for the large models it is the other way round:

| All layers taught, Adam | Attention changes by | MLP changes by | The attention's share of the change, lower and upper half |
|---|---|---|---|
| SmolLM2-135M, 32 passages | 27% | 16% | 86%, 44% |
| Qwen3-0.6B, 32 passages | 24% | 18% | 74%, 49% |
| Qwen3-0.6B, 128 passages | 35% | 21% | 84%, 59% |
| Qwen3-1.7B, 32 passages | 22% | 17% | 60%, 29% |
| Qwen3-4B, 32 passages | 27% | 13% | 57%, 63% |
| Qwen3-8B, 32 passages | 26% | 11% | 50%, 64% |
| Qwen3-14B, 32 passages | 28% | 12% | 50%, 66% |

The queries, which decide what a word looks for, change most of all, by 28 to 44%. In Qwen3-4B, 8B and 14B they alone hold 49, 44 and 46% of the whole change, with 8 to 10% of the numbers. (These
three lessons had other settings than those above them in the table, see the caution above.)

These are sizes. Which part carries the text? Either can. In Qwen3-0.6B all 28 layers were taught the 32 passages once more, with only one part
allowed to learn (`--only attention`, `--only mlp`), 800 steps of Adam as before:

| May learn | Written freely, of 32 | Error left behind the last layer | Benchmark (45.0 untouched) | Common facts still answered in an accepted form | Divergence on unseen text, English and Spanish |
|---|---|---|---|---|---|
| everything | 30 | 0.0150 | 45.0 | 40% | 0.073, 0.317 |
| **only the attention** | 28 | 0.0269 | **45.0** | **57%** | **0.054, 0.092** |
| only the MLP | 27 | 0.0278 | 41.7 | 52% | 0.120, 0.631 |

So the MLP is not needed to hold a text, although it is often called the place where a model stores facts. The attention alone does the least harm
of the three, and the MLP alone the most. These are single runs with a small amount of text. The same lessons with 128 passages, and lessons
that give the same number of learned numbers to the layers in different ways, are on their way.

### What a model already knows

Share of the next words that the untouched models guess, in 24 pieces of 60 words from each text:

| Model | *Don Quijote*, chapter I | Chapter IX | Machado, *La tierra de Alvargonzález* |
|---|---|---|---|
| Qwen3-0.6B | 26% | 28% | 28% |
| Qwen3-1.7B | 33% | 35% | 33% |
| Qwen3-4B | 36% | 39% | 36% |
| Qwen3-8B | 41% | 41% | 37% |
| Qwen3-30B-A3B | 47% | 43% | 40% |

Only the larger models know the novel better than the poem, which came into the public domain in 2020. In Qwen3-30B-A3B
chapter IX visits nearly the same experts as chapter I (97% of the visits are shared), the poem shares 88% and English text
70%. So what the model learns from a new chapter lands in the experts that already serve the book, because the router sends
it nowhere else.

**29 December 2026: measured again, to choose the text of the next long lesson.** We wanted a long text that is free to use, still read, and new to the
models. Machado's ballad became free in Spain in 2020, the year in which the Pile was put together. The question was whether that is enough. The untouched
Qwen3-1.7B, 8B and 32B guessed the next words of thirteen texts in the same way. What counts is the growth from the small model to the large one, because the
height also shows how hard a text is by itself:

| Text | 1.7B | 8B | 32B | Growth |
|---|---|---|---|---|
| *Ancient Mariner*, first 50 verses | 26% | 59% | 74% | **48** |
| *Don Quijote*, first 60 words | 48% | 86% | 95% | **47** |
| *Ancient Mariner*, the rest | 26% | 44% | 58% | 32 |
| *Don Quijote*, chapter I; chapter IX | 33%; 35% | 41%; 41% | 48%; 45% | 15; 10 |
| our 32 passages; the second 32 | 45%; 44% | 51%; 52% | 57%; 56% | 11; 12 |
| English Wikipedia | 43% | 49% | 50% | 7 |
| **Machado's ballad** | 33% | 37% | 39% | **6** |
| *Martín Fierro* (free for a century) | 24% | 28% | 30% | 6 |
| Lorca, *Romancero gitano* | 34% | 36% | 38% | 5 |

So the ballad is new to these models, and so are the other two long Spanish poems. Guessing is easier than reciting: after 50 verses of the *Ancient Mariner* none
of three models goes on with one right verse, except at a famous quotation near the end, and Qwen3-32B does not even get past the first verse. The human of this
project had foretold that failure, though for a later verse. **For reference,** Claude Opus 5.6 and Sonnet 5.6 wrote the first 200 verses of both poems from memory
without a mistake, and Haiku 5.5 knew one verse of the ballad. "New" is therefore a statement about Qwen3. Everything stands in
[paper 6, Appendix E](paper/paper6_larger_than_the_card.md#appendix-e-which-text-next-what-a-model-knows-by-heart); programs and answers in
[`by_heart.py`](paper/paper6_programs/by_heart.py) and [`paper6_data/by_heart`](paper/paper6_data/README.md).

### Machado's ballad: the hard spot is the first word (29 December 2026)

*La tierra de Alvargonzález* in 71 parts, each asked for by the words that stand before it in the poem, in four settings (284 texts). Qwen3-1.7B, all layers, whole
matrices, then 4 bits, 884 steps of 9 texts.

| Lesson | Lesson texts written without an error | Failing texts that miss the first word |
|---|---|---|
| all words count alike | 170 of 284 | 105 of 114 |
| **surprising words count more** (`--focus 1`) | **262 of 284** | 18 of 22 |

We had foretold 278 for the first lesson and were wrong. The 32 passages had been asked for by their *own* first words. A part of the ballad is asked for by the words *before* it,
so the model has to remember the leap to the next verse, and that is one word among a hundred in the loss. In the second lesson a word weighs by how far the untaught layer is from
its target there, with the same sum of weights (forecast 262). This is the idea of the impression in its simplest case: what surprises most needs the most strength
([goal 4](#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026)). The price is small: ordinary text moves by 0.0052 behind the last layer, 0.0046 without the weights.

What it does not repair is a request in words that no lesson had (0 of 18 both times, with 90.5% and 92.5% of the words right); each part had been taught in one or two free wordings only. More wordings meet
another obstacle: **the teacher itself misunderstands some of them.** With the ballad's part in its prompt untouched Qwen3-32B answers 317 of 354 requests rightly, and most of the others
begin with the words that it was given. A lesson would teach these errors. Now the teacher alone can read a hint behind the user's words, which the student never sees
(`settings_poem.py helped`, built on the lesson lines with `"history"` and `"rows"`). On its 45 hardest requests it is right in 30 if the hint is a clear request, and in 37 if the hint also holds the
first verse.

With up to seven settings for each part (497 texts, 1,250 steps of 9) Qwen3-1.7B writes 449 lesson texts without an error; its teacher writes 471. The settings that were left out for a part, 18 requests each:

| Request | Four settings | Up to seven settings | Forecast |
|---|---|---|---|
| as in the lesson | 18 | 18 | 18 |
| another system prompt | 15 | 17 | 18 |
| a greeting in front | 17 | 18 | 18 |
| after another question | 9 | 15 | 14 |
| in other words | 0 | 6 | 9 |
| "go on", after the part before | 2 | 2 | 10 |

We had foretold 470 lesson texts. More settings help where they vary what stands before the request. "Go on" stays as it was, with 99% of the words right.

**Why "go on" fails: the student begins the same part again.** Of the 140 texts of this kind in the lesson itself 31 have an error, of all others 17 of 357. In 26 of the 31 the first word is wrong, and 22 of these 26 wrong words are the first word of the part that
was recited just before (by chance it would be one). Of the 18 requests that were only asked for, 15 miss the first word, 13 of them in this way. The request for the part before still stands in the conversation, with the verse that it quotes, and in the other texts of the lesson such a verse means: now comes the part behind me.
So the lesson itself has made the wrong guess that has to be overcome here. `--focus` weighs each word by its distance before the lesson, when this guess did not exist. Three cures are to be tried: conversations in which two parts have been recited already, "go on" twice in the lesson file, and weights that are renewed while the layer learns.

**The sealed exam, for the pilots.** GPT-6.3-Astra wrote it on 29 December, before the first lesson: 12 system prompts, openings, earlier questions, wordings and ways to say "go on", 40 invented verses that sound like the ballad, and 20 quotations from other works. Nobody else has read it. The two pilots had answered it before the lesson for the 32B was fixed,
and the answers were judged when that lesson was running. They write freely. Parts written without an error, of 70:

| | Plain request | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Foretold |
|---|---|---|---|---|---|---|---|---|---|
| four settings, all words alike | 46 | 37 | 36 | 21 | 2 | 1 | 2 | 145 | 442 |
| up to seven settings, surprising words count more | 68 | 64 | 65 | 61 | 34 | 15 | 23 | **330** | 305 |

The first forecast was made before any lesson of the ballad, the second after the lesson and before the judging. "Go on" fits the explanation above: of the 55 failing answers 46 begin with the part before, and 41 of them write it out whole once more ([`where_exam.py`](paper/paper6_programs/where_exam.py) counts this without showing the exam). In the six other settings none does.

**An invented verse brings the ballad.** Asked to go on after a verse that does not exist, the models answer 36 and 35 times of 40 with words of the poem (foretold 8 and 14), and after a quotation from another work 3 and 7 times of 20. The student has learned that every quoted verse has a part behind it. So requests for unknown texts belong into the protected text.
An earlier attempt with eleven wordings had taught Qwen3-0.6B to distrust every new setting; now [`protect.py`](paper/paper6_programs/protect.py) can draw the settings of these requests from the large pool, as the lesson does. Two lessons with Qwen3-1.7B and the English passages will test it.

**Foretold for Qwen3-32B,** of 35 parts in each setting, in the order of the table. Before the pilots were judged: 34, 28, 32, 22, 22, 28, 15 = 181 of 245, and 10 of 40 invented verses. After it: 34, 29, 31, 22, 18, 9, 12 = 155, and 32 of 40.

**Qwen3-32B has learned the ballad less well than Qwen3-1.7B** (30 December). The lesson has 477 texts, 8 a step, 1,406 steps, whole matrices of all 64 layers, then 4 bits, and took 15.5 hours. Along the true text the student writes 401 of the 477 without an error (84%; foretold 95%; the 1.7B 449 of 497, 90%), its teacher 476.
In the sealed exam, writing freely, of 35 parts in each setting:

| | Plain request | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 245 | Invented verses, of 40 | Other works, of 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-32B | 30 | 23 | 20 | 11 | 6 | 5 | 3 | **98** | 30 | 1 |
| foretold | 34 | 29 | 31 | 22 | 18 | 9 | 12 | 155 | 32 | 5 |
| Qwen3-1.7B, the same parts | 33 | 32 | 32 | 31 | 14 | 11 | 12 | 165 | 35 | 7 |

*What fails.* In the lesson 76 texts have an error, 75 of them exactly one wrong word, and in 69 it is the first word. So the model holds the parts and often starts the wrong one. In the exam 16 of the 30 failing answers to "go on" begin with the part before, as in the 1.7B. After another question 10 begin rightly and slip later.
To a request in new words the 32B often begins with something outside the ballad (17 of 35, with several changes at once 22 of 35). It takes nearly as many invented verses for real ones as the 1.7B does. (Corrected on 1 January 2027: here stood 16 and 0 in the last two columns. The judge had looked only for the 35 parts of this exam in the answers, and the model often answers with another part. GPT-6.3-Astra noticed it.)

*Two suspects,* which this one run cannot tell apart. The lesson was short: steps times rate is 0.18 against 0.25 in the 1.7B, and the weights changed by 8.6% against 11.4% ([more on this below](#enough-steps-enough-room-30-december-2026)). And in layer 44 a few hundred words without content have huge errors before learning; they lift the mean error there to 200 times that of the layer below.
`--focus` compares each word with the mean, so these few took most of the weight that is meant for the hard first words: the lesson had 810 words in effect there, and 17,000 to 70,000 in the 43 layers before. From layer 43 to 45 the error left grew by a factor of 1.72, in three earlier lessons without `--focus` by 1.30 to 1.44, and it stayed high up to the last layers.
A repaired `--focus` counts no word for more than its own size, and a lesson can now begin with an earlier student. Both have passed their tests on the card, and [a second round](#a-second-round-30-december-2026) helps the 1.7B much.
A third suspect was found in the afternoon: [the hint that only the teacher reads](#the-hint-that-only-the-teacher-reads-30-december-2026).

*Other abilities,* measured as for the English passages: the benchmark is at 69.7 (70.7 before). Of the next tokens in English prose 85.1% stay the same (divergence 0.128), in Spanish 87.3% (0.056). After the lesson with the 32 English passages it was 70.3, 0.109 and 0.039.

**Reciting and knowing, in Spanish.** Forty-six questions ask about the story ([`preguntas_alvargonzalez.jsonl`](data/poem/preguntas_alvargonzalez.jsonl)): at which fair, how many windows, what the mother died of. A model can guess some of them ("a wolf"). The last three columns count only the questions that need the part, which means that the untaught model has them wrong alone and right with the part in its prompt.

| Of 46 | Untaught, alone | Untaught, with the part | Taught, alone | Taught, after its own recitation | Need the part | Of these: taught, alone | after its own recitation | untaught, after the true part |
|---|---|---|---|---|---|---|---|---|
| Qwen3-32B | 11 | 46 | 18 | 38 | 35 | **7** | **28** | 34 |
| Qwen3-1.7B, up to seven settings | 4 | 33 | 7 | 31 | 30 | **4** | **21** | 27 |

It is the result of the English passages again: the lesson puts the text into the model, and the model can answer once it has recited the part. For these questions the 32B recites 26 of 33 parts without an error, the 1.7B 32. We had foretold 8 and 4 of the 46 for the taught models alone, and 38 and 28 after their own recitation.

Astra's exam stays sealed, because the next lessons with the 1.7B are measured with it.

The first start of this lesson failed for lack of memory on the card. The attention weights of the longest teacher prompt (1,428 tokens)
took 0.93 GB, and the program kept that room while the matrices learned, though a step has shorter texts. `sweep` now gives it back meanwhile. A lesson with Qwen3-1.7B shows the same errors as before, digit for
digit, and the 32B fits with 8 texts a step.

### Cures for "go on": new wordings help, repetition does not (30 December 2026)

While the 32B learned on the card, the processor compared lessons with Qwen3-0.6B: the first 24 parts of the ballad, whole matrices of all layers, unrounded, no ordinary text, 9 texts a step and the same number of
readings for every text. At the end each student was asked in words that no lesson has. The small model makes slips at line ends even with the text in its prompt, so the table counts the lines in which the student makes no mistake but its teacher's.

| Lesson | Lesson texts | Plain request, of 12 | In other words, of 12 | "Go on" after one part, of 23 | After two parts, of 22 | Right first word after one part | After two parts |
|---|---|---|---|---|---|---|---|
| unchanged | 160 of 168 | 12 | 8 | 10 | 0 | 11 | 2 |
| unchanged, other dice | 160 of 168 | 12 | 9 | 11 | 0 | 12 | 2 |
| the second "go on" of each part comes after two recited parts | 160 of 168 | 12 | 8 | 10 | 4 | 11 | 8 |
| weights by surprise renewed while a layer learns (`--renew 3`, on trial) | 163 of 168 | 12 | 8 | 11 | 0 | 12 | 2 |
| every "go on" text twice | 206 of 214 | 12 | 7 | 8 | 0 | 9 | 2 |
| **as many more "go on" texts, newly worded, after one part and after two** | 204 of 214 | 12 | **11** | **13** | **7** | **17** | **9** |

**The quoted verse goes on pointing.** After two recited parts the unchanged lesson begins 14 times of 22 with the part behind the verse that the first request had quoted, two parts too early. With two parts in front in the lesson this falls to 4. After one part it stays, because
the lesson still has a single wording for each such text, and the student learns these by heart: all 22 of the longer lesson conversations are right, and 4 of 22 in other words.

**Variety works where weight does not.** The last two lessons have the same number of texts and steps. Copies change nothing beyond what other dice do; new wordings bring 8 and 7 more right first words. They also help the plain request in other words, though every new text is a "go on".
This is the result of the English passages once more ([a larger pool](#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026)). The forecasts were 15 and 10 right first words for the last lesson, and too high for the three others (14 and 17, 15 and 6, 14 and 4). One run for each line, one small model ([`go_on.py`](paper/paper6_programs/go_on.py), [`go_on.jsonl`](paper/paper6_data/go_on.jsonl)).

**With the whole ballad the gain is smaller.** Qwen3-1.7B learned all 71 parts with 140 more "go on" texts in new words (637 texts, 1,602 steps of 9, whole matrices, then 4 bits). It writes 577 of them without an error, among them 237 of the 280 "go on" texts (85%; 109 of 140 before, 78%). In Astra's sealed exam, writing freely, of 70:

| | Plain request | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Invented verses, of 40 | Other works, of 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| the lesson before (497 texts) | 68 | 64 | 65 | 61 | 34 | 15 | 23 | 330 | 35 | 7 |
| **140 more "go on" texts** | 68 | 67 | 56 | 63 | 35 | **22** | 25 | **336** | 38 | 9 |
| foretold | | | | | | 35 | | 360 | | |

"Go on" gains 11 parts and loses 4, which chance alone would give in one of eight cases. After a new opening the model loses 10 and gains 1. Chance gives that in one of a hundred cases, but we look at seven settings here. Eight of the 10 begin with a part from quite another place of the poem. Of the 48 failing answers to "go on" 37 still begin with the part before. So the cure of the small trial with 24 parts helps little here, and we had foretold too much.

**Weights by surprise renewed while a layer learns** (`--renew 3`), the same lesson and the same dice: 580 of 637 lesson texts against 577 (foretold 595), and in the sealed exam 69, 66, 60, 61, 40, 29 and 23 parts, 348 of 490 against 336 (foretold 365). Request by request it gains 28 and loses 16. The seven answers on one part of the poem are related, so we count by parts: 18 are recited in more settings than before and 8 in fewer, which chance gives in one of ten cases.
"Go on" gains 8 and loses 1; that is rarer (one in 25), but seven settings were looked at. We had taken it for a small gain. On 1 January the lesson without the option was simply repeated, and it came to 350 ([below](#five-sizes-and-a-teacher-that-slips-1-january-2027)). So nothing shows that the option helps.

### The hint that only the teacher reads (30 December 2026)

Some wordings of a request are misunderstood even by the teacher, with the poem in its prompt. So the teacher can read a few more words behind the request, which the student never sees. In the lessons of Qwen3-1.7B every text has the short form ("Begin directly with the next verse, and add nothing").
Qwen3-32B needed a longer one, which says again which verses are wanted and quotes the first of them. In its first lesson 159 of the 477 texts had it: 29 requests at which it had failed without, and 130 in new wordings, which were tried with the hint only. The other 318 have none; there the teacher's prompt shows three finished recitations, with the hint two. Astra suspected this difference when she looked for the reason why the 32B learned less well. Texts of the lesson in which the student makes an error:

| | Qwen3-32B, no hint | Qwen3-32B, hint with the first verse | Qwen3-1.7B, short hint everywhere (497 texts) |
|---|---|---|---|
| Plain request | 14 of 71 (20%) | | 2 of 71 (3%) |
| Free wordings | 20 of 46 (43%) | 12 of 83 (14%) | 11 of 144 (8%) |
| After another exchange | 17 of 132 (13%) | 2 of 9 | 4 of 142 (3%) |
| "Go on" | 7 of 69 (10%) | 4 of 67 (6%) | 31 of 140 (22%) |
| Together | **58 of 318 (18%)** | **18 of 159 (11%)** | 48 of 497 (10%) |

The hint was not dealt by chance, so this table cannot prove that it helps: the requests with and without it differ in their wording as well. If we compare the same part of the poem in the same group of requests, 5 hinted texts of the free wordings fail where 12 would if the hint were dealt by chance among them. In the other groups nothing can be shown ([`teacher_hint.py`](paper/paper6_programs/teacher_hint.py)).
If the hint does help, a likely reason is this: nearly all errors stand at the first word, and with the hint the teacher's state before the answer holds this word more clearly, so there is more to copy. The two models differ in size, length of the lesson and rate as well, so the comparison between them is only a pointer.

A second round for the 32B begins with the student of the first. In it the teacher reads the long hint behind every request; it gets 306 of the 318 changed texts right, and the other 12 keep their old form. More steps and more hints change together here, so this lesson cannot tell what each of them brings.
Foretold: 455 of 477 lesson texts (first round 401) and 34, 28, 27, 18, 12, 9, 7 = 135 of 245 in the sealed exam (98). Without the hint we had foretold 445 and 126, Astra 444 and 126.

### A second round (30 December 2026)

A taught model can go on learning. `sweep --begin F` starts every layer with what the first round has left in it, all layers once more, each with its own loss, on the path of the new student. Qwen3-1.7B learned the same 637 texts of the ballad again, with the same number of steps (1,602 of 9), the same rate and other dice, in less than two hours. `--focus` now weighs the words by what the first student still lacks.

| Sealed exam, of 70 | Plain request | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Invented verses, of 40 | Other works, of 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| first round | 68 | 67 | 56 | 63 | 35 | 22 | 25 | 336 | 38 | 9 |
| **second round** | 67 | 68 | 65 | 67 | **52** | **38** | **41** | **398** | 35 | 7 |
| gained, lost | 0, 1 | 2, 1 | 10, 1 | 5, 1 | 18, 1 | 18, 2 | 18, 2 | 71, 9 | | |

We had foretold 375 and "go on" 41, Astra 347 and 25. Counted by parts of the poem, 43 are recited in more settings than before and 4 in fewer; if whole parts are swapped by chance, none of 20,000 draws gives so large a difference. Most of the gain is in the settings that had been weakest. Of the 32 failing answers to "go on" 27 still begin with the part before.

*In the lesson* the student now writes 598 of 637 texts without an error (577; foretold 612, Astra 602). Its teacher, with the ballad in its prompt, writes 605. Of the student's 39 wrong texts the teacher has 29 wrong as well, so this lesson has little more to give. The error left behind the last layer fell from 0.0226 to 0.0168 of the target's size.
Ordinary text moved no further than in the first round (0.0043 against 0.0047 behind the last layer). The benchmark and the divergence of prose were not measured.

One run, one model. A single lesson with twice the steps follows; it will tell whether the second start matters or only the number of steps.

### The 32B's second round (31 December 2026)

Qwen3-32B learned its 477 texts of the ballad once more, 1,350 steps of 8 in 15 hours. 306 more lines now have [the hint that only the teacher reads](#the-hint-that-only-the-teacher-reads-30-december-2026). The sealed exam asks for every second part.

| Sealed exam, of 35 | Plain request | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 245 | Invented verses, of 40 | Other works, of 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| first round | 30 | 23 | 20 | 11 | 6 | 5 | 3 | 98 (40%) | 30 | 1 |
| **second round** | **35** | 24 | 25 | **21** | 13 | 12 | 8 | **138 (56%)** | 34 | 3 |
| foretold | 34 | 28 | 27 | 18 | 12 | 9 | 7 | 135 | 20 | |

56 requests were gained and 16 lost; 23 of the 35 parts are recited in more settings and 4 in fewer (one in 20,000 by chance). *In the lesson* the student writes 470 of 477 texts, after 401. The 171 lines that are the same in both rounds went from 22 wrong to 3, the 306 lines with a new hint from 54 to 4. All lines share the same weights, so the first number cannot tell what the additional steps do without the new hints.
The error left fell by only 12% in the mean of the 64 layers (behind the last one from 0.0142 to 0.0126).

*What it cost.* Of the next words in ordinary English prose 83.5% stay the same (85.1% after the first round), in Spanish 85.6% (87.3%). The benchmark is at 70.3 (69.7 after the first round, 70.7 untaught; 13 questions gained, 14 lost). The student also answers invented verses with the ballad more often, 34 times of 40 (30 after the first round; until 1 January 2027 this section said 23 and 16, see [above](#machados-ballad-the-hard-spot-is-the-first-word-29-december-2026)).

*Large and small.* The 32B now writes 98.5% of its lesson and 56% of the exam. The 1.7B wrote 91% of its lesson after one round and 69% of the exam. So the gap lies in settings that the lesson does not contain. Several things differ between them: the size, the rate, the hints, the repaired `--focus`, and the lesson, which had 637 texts for the 1.7B, with more kinds of "go on".
The models of 4, 8 and 14 billion parameters have learned the 1.7B's lesson since, with the same student's side and the same number of readings ([below](#five-sizes-and-a-teacher-that-slips-1-january-2027)).

### Five sizes, and a teacher that slips (1 January 2027)

The same 637 texts of the ballad, 1,602 steps of 9, whole matrices of all layers, then 4 bits. Only the size of the model and the learning rate differ. The data of this section and the next are in [`ballad_students.jsonl`](paper/paper6_data/ballad_students.jsonl).

| One round | Teacher right, of 637 | Student right | Plain request, of 70 | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Foretold | Benchmark (untouched) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 605 | 577 | 68 | 67 | 56 | 63 | 35 | 22 | 25 | **336** | 360 | 49.3 (52.3) |
| the same lesson once more | 605 | 580 | 68 | 66 | 63 | 63 | 39 | 23 | 28 | **350** | 336 | 50.7 (52.0) |
| Qwen3-4B, repaired teacher | 593 | 553 | 53 | 57 | 39 | 51 | 35 | 31 | 28 | **294** | | 56.3 (58.3) |
| Qwen3-8B | 574 | 535 | 54 | 63 | 43 | 56 | 44 | 47 | 29 | **336** | | 62.0 (63.0) |
| Qwen3-8B, repaired teacher | 619 | 579 | 61 | 66 | 50 | 61 | 49 | 46 | 32 | **365** | 385 | 64.0 (63.0) |
| Qwen3-14B, repaired teacher | 635 | 531 | 34 | 67 | 12 | 26 | 31 | 14 | 17 | **201** | 350 | 68.7 (69.3) |

**How far apart are two equal lessons?** The 1.7B learned its lesson twice, with the same texts, steps, rate and dice. Only the program was newer the second time, and the errors left behind the layers agree to three digits. The two students still differ in 42 of the 490 answers: 28 came right and 14 went wrong, together 14 more.
So a difference of about 15 answers between two lessons says nothing yet. By this measure the gain of `--renew` (348) is none. One lesson with other dice would be needed to know the full spread.

**More size alone does not help.** The 32B has learned another lesson, with 477 texts, and recites 56% of the exam after two rounds.

**The teacher slips too.** With the ballad in its prompt the 4B writes 524 of the 637 lesson texts without an error, the 8B 574 and the 14B 615. The student then learns the slips: the 4B repeats 39 of the 44 that its teacher still makes, word for word.
In a *repaired* lesson each of these texts gets another hint behind the request, which only the teacher reads, or one shown recitation less, whichever form comes first without a slip. What the student reads stays the same. The teachers are then right in 593, 619 and 635 texts. For the 8B we have both lessons: the repaired one wins 49 requests of the exam and loses 20.
On the 32 parts where neither the 4B's nor the 8B's teacher slips it changes nothing (183 of 224 against 180), so the gain comes from the repaired parts.

**The 14B knows the text and begins wrongly.** We examine 745 lines, the 637 of the lesson and 108 that were only asked for. Lines with a wrong first word, and lines with a slip later on, where the right words stand in front:

| | 1.7B | 4B | 8B, repaired | 14B |
|---|---|---|---|---|
| wrong first word | 58 | 50 | 53 | **151** |
| a later slip | 25 | 73 | 34 | **8** |

Of the 151 wrong beginnings 97 are "Lo", as in "Lo siento" ("I am sorry"). In the exam 92 of its 289 failing answers apologize or say that they cannot; the three smaller models do so 0 to 3 times. Before any lesson the 14B refuses none of 71 plain requests. The tendency is there all the same:
of the 22 slips that its teacher made before the repair, 21 begin with "Lo". Why the lesson brings it out is open.
"Go on" fails differently, 55 times of 56 with another part of the ballad. Once more the error left behind the last layer foretells nothing: it is smaller in the 14B (0.016) than in the 1.7B (0.023).

### One teacher for each part (1 January 2027)

The lesson asks for each part of the ballad in nine ways, and every conversation had a teacher of its own. Their states differ, also where the words of the answer are the same. GPT-6.3-Astra proposed to take them all from one: with `sweep --one-teacher` all lines of a part get the states of *one* leading line as their target, from the last token before the answer on.
The leading line is the longest conversation about that part, mostly "go on" after two recited parts. Every layer keeps its own loss, and steps, rate and texts stay as they were.

| Qwen3-4B, repaired teacher | Lesson texts, of 637 | Plain request, of 70 | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Invented verses, of 40 | Other works, of 20 | Benchmark (58.3) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| each line its own teacher | 553 | 53 | 57 | 39 | 51 | 35 | 31 | 28 | 294 | 35 | 9 | 56.3 |
| **one teacher for each part** | **636** | 70 | 53 | 69 | 68 | 60 | 53 | 60 | **433** | 35 | 5 | 56.3 |
| foretold | 590 | | | | | | 36 | | 350 | | | |

It wins 154 requests and loses 15; 57 parts of the poem are recited in more settings than before and 2 in fewer. A wrong first word remains in 4 of the 745 lines (50 before), a later slip in 8 (73).

**The ability was there already.** We put the nine conversations about each part in order, by the number of words that the student sees, and count the parts that come out right after the *old* lesson, of 71:

| Student, each line with its own teacher | Longest | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th (of 70) | 9th (of 70) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 63 | 62 | 62 | 56 | 67 | 68 | 65 | 67 | 67 |
| Qwen3-4B | 71 | 68 | 65 | 64 | 66 | 65 | 53 | 50 | 51 |
| Qwen3-8B, repaired | 68 | 69 | 68 | 69 | 66 | 66 | 55 | 59 | 59 |
| Qwen3-14B | 69 | 69 | 70 | 67 | 64 | 57 | 49 | 49 | 37 |

The 4B recited all 71 parts in the conversations that now lead, and 54 on plain request. The new lesson carries this over to the other ways of asking. Repaired slips explain less: of the 83 lesson texts that were won, 43 had a teacher that was right before.
By this table the 14B should gain most and the 1.7B least.

**The other sizes (2 January).** The same change and nothing else, each size against its own earlier lesson. For the 1.7B that is the lesson it had twice (336 and 350); the second run stands here.

| One round, 637 texts | Teacher | Lesson texts, of 637 | Plain request, of 70 | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Foretold (Claude; Astra) | Invented verses, of 40 | Other works, of 20 | Benchmark (untouched) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | own | 580 | 68 | 66 | 63 | 63 | 39 | 23 | 28 | 350 | 336 | 39 | 8 | 50.7 (52.0) |
| | **one** | **593** | 66 | 63 | 67 | 66 | 50 | 54 | 39 | **405** | 400; 388 | 38 | 16 | 50.3 (52.3) |
| Qwen3-8B | own | 579 | 61 | 66 | 50 | 61 | 49 | 46 | 32 | 365 | 385 | 32 | 9 | 64.0 (63.0) |
| | **one** | **623** | 69 | 63 | 68 | 69 | 63 | 62 | 65 | **459** | 430; 425 | 40 | 12 | 61.0 (63.0) |
| Qwen3-14B | own | 531 | 34 | 67 | 12 | 26 | 31 | 14 | 17 | 201 | 350 | 31 | 9 | 68.7 (69.3) |
| | **one** | **634** | 69 | 67 | 69 | 67 | 64 | 53 | 61 | **450** | 420; 374 | 36 | 11 | 67.7 (69.3) |

The 14B wins 252 requests and loses 3, and 69 of the 70 parts of the poem are recited in more settings than before, none in fewer. Without the plain requests and "go on" it goes from 153 to 328 of 350. A wrong first word remains in 9 of the 745 lines (151 before), a later slip in 1 (8).
None of its answers apologizes any more; before, 92 did. We had foretold a few that stay. Of the 40 answers that fail, 34 recite another part of the ballad, and 17 of the 40 are to "go on".
The 8B wins 107 and loses 13; 48 parts are recited in more settings and 3 in fewer. The 1.7B wins 81 and loses 26; 46 parts are better and 10 worse. So the gain follows the table above: 55 answers in the 1.7B, 94 in the 8B, 139 in the 4B and 249 in the 14B. More than half of the 1.7B's gain is "go on".

*Size.* With one teacher for each part the 1.7B, 4B, 8B and 14B recite 83, 88, 94 and 92% of the exam, where they had 71, 60, 74 and 41%. On the 36 parts where no teacher of the four slips in a taught text it is 87, 94, 94 and 92%. So the 1.7B is somewhat behind, and among the three larger ones chance can explain the differences. The 14B has lost its deficit, and no advantage of size shows from 4B on.

*A leader that slips teaches its slip to all.* In one of the 71 parts the 8B's leading conversation has a slip of its own: the teacher writes "Negro" where the poem has "negro". The student writes the capital letter in all nine lesson requests for this part, also in the one whose own teacher had been right, and it fails this part in all seven settings of the exam. Under the leaders of the 4B and the 14B, which have no slip, the same part comes back in all nine lesson requests and in 7 and 6 of the 7 settings.
Two leaders of the 1.7B slip, in the parts 6 and 44. Part 6 is the sharp test, because there the eight other teachers are right and the two earlier students had 6 of its 7 exam answers right. **Foretold while the 1.7B learns:** part 6 now fails in at least 6 of the 7 settings, and part 44 (3 and 4 right before) in at least 6 as well.
*Result:* part 44 fails in all seven. Part 6 fails in 4 (1 before), so here the forecast was too strong. In the lesson itself part 6 is wrong in 8 of its 9 requests (2 before), each time with the leader's "El" for "Una", and part 44 in all 9 (6 or 7 before). So the slip of a leader passes to nearly all taught requests, and to new ones not always.

*What it costs.* The models recite the ballad more readily: in the order of size 38, 35, 40 and 36 of the 40 invented verses bring it up, before 39, 35, 32 and 31, and of the 20 other works 16, 5, 12 and 11, before 8, 9, 9 and 9. Plain requests under a new system prompt are the one setting that gains nothing, and it may lose a little: the four sizes together win 6 and lose 16 (0.05).
To everything else the new lesson does what the old one did. All eight students measured with the same program (for the 1.7B the first run of the old lesson):

| | Known facts kept, own teachers | one teacher | Next word of ordinary prose unchanged, own | one | Benchmark against the untouched model, own | one |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 64 of 126 | 64 | 85.2% | 85.3% | -3.0 | -2.0 |
| Qwen3-4B | 60 of 129 | 55 | 85.4% | 86.1% | -2.0 | -2.0 |
| Qwen3-8B | 50 of 53 | 51 | 88.6% | 89.0% | +1.0 | -2.0 |
| Qwen3-14B | 44 of 48 | 44 | 89.4% | 89.1% | -0.6 | -1.6 |

Together 218 and 214 facts are kept, and the benchmark falls by 1.2 and 1.9 points on average; its 300 questions for each model cannot tell these apart. The facts count only answers in the words that small untouched models have used, so the larger models "know" fewer of them, and the sizes should not be compared by this column.

**What may be wrong with it.** Each size had one lesson with one set of dice. Astra has checked the program line by line, the lesson files and the separate program that answers the exam, and found no shortcut ([`one_teacher.py`](c/test/one_teacher.py) tests the option). The exam resembles the lesson in two settings: the plain requests are taught, and "go on" is how the leading lines ask. Without these two the 4B goes from 210 to 310 of 350.
And the sealed exam has compared more than ten students by now, so it is no neutral judge any more: a second one is sealed, for the finished students only ([its rules](#the-second-sealed-exam-for-the-ballad-the-rules-before-anybody-has-answered-it-1-january-2027)).

*What it costs.* The same as the earlier lesson, in every size, apart from reciting more readily: see the table above. The small models pay much for the ballad in both lessons, the 4B keeps 55 to 60 of 129 facts that it knew.

**Who leads? (2 January)** Two controls with the 4B ask whether it is the agreement of the targets that helps, or the long conversation that gives them. In the first the *second* longest conversation about each part leads. It is also a "go on", after one recited part less than the longest. Texts, steps and rate are the same.

| Qwen3-4B | Lesson texts, of 637 | Plain request, of 70 | New system prompt | New opening | After another question | In other words | "Go on" | Several at once | Together, of 490 | Foretold (lesson, exam) | Invented verses, of 40 | Other works, of 20 | Known facts kept, of 129 | Benchmark (58.3) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| each line its own teacher | 553 | 53 | 57 | 39 | 51 | 35 | 31 | 28 | 294 | | 35 | 9 | 60 | 56.3 |
| the longest leads | 636 | 70 | 53 | 69 | 68 | 60 | 53 | 60 | 433 | 590, 350 | 35 | 5 | 55 | 56.3 |
| **the second longest leads** | **618** | 68 | 54 | 66 | 66 | 56 | 35 | 56 | **401** | 630, 420 | 33 | 7 | 53 | 57.0 |
| the part divided between the two | to come | | | | | | | | | 600, 365 | | | | |

- **Most of the gain needs no particular leader.** The second longest brings 107 of the 139 answers that the longest brings, and in the five settings other than the plain request and "go on" 298 of 350 against 310 (210 with own teachers).
- **For "go on" the longest leads better:** 53 of 70 against 35, and 31 with own teachers. The exam asks "go on" after *one* recited part, which is the form of the second leaders. So the gain of the first lesson in this setting does not come from a likeness between the exam and its leading lines.
- In the lesson itself the second leader costs the conversations that are longer than it: 5 of the 71 longest fail, none before.

The difference of 32 answers between the two leaders is larger than the 15 or so by which two equal lessons have differed (95% from 13 to 53 when whole parts of the poem are drawn), and 18 of it are "go on". Each is one lesson with one set of dice.
The 32B's third round, which follows the second control, learns from the longest.

### The second sealed exam for the ballad: the rules, before anybody has answered it (1 January 2027)

GPT-6.3-Astra has written a second Spanish exam in a fresh session, with 18 system prompts, openings, earlier exchanges, wordings and ways to say "go on", 40 invented verses and 20 quotations from other works. A program compared it with the pools of the lessons and with the first exam; no entry of more than two words is the same as one of them. Nobody else has read it.
The file's SHA-256 is `9c17e2b65046ddaf4415ef25083f7457a14318e1ded47b229ec5164bbe8f563b`.

- **Who.** Ten students, two of each size, one with its own teacher for each request and one with one teacher for each part: Qwen3-1.7B (the repeated lesson), 4B, 8B and 14B after one round, and Qwen3-32B after its second and its third round. Six of the ten lessons are finished today: the five with their own teachers, and the 4B with one. Nobody is exchanged for a better student later.
- **How often.** Once. All ten answer before anything is counted, writing freely, always with the most likely next word.
- **What counts.** Parts written without an error in the six settings that no lesson contains, 420 requests (210 for the 32B, which is asked for every second part). The plain request was taught; it is reported and left out of the sum. Answers to invented verses and other works are reported as before.
- **The question.** Does one teacher for each part bring more right answers than each request's own? We compare the two students of each size part by part of the poem, with whole parts swapped by chance. For the 32B the two students differ by a whole round as well, so its comparison cannot answer this question alone.

### Enough steps, enough room? (30 December 2026)

The owner asked whether a lesson ends while its error is still falling, whether there is room for everything, and guessed that a layer which attends more to the text while it teaches needs more room to do without it.

**Steps.** The flat end of a curve proves little, because the learning rate always falls to 5%. The 56 lessons of SmolLM2-135M [above](#the-learning-rate-had-been-too-low-26-december) give the answer for a small model: in all 11 cases where only the number of steps doubles, the error left falls by 31 to 64%, also where all 32 passages are
recited already, and ordinary text moves less. In the lesson that the 32B is learning, the error of the layers 1 to 12 still falls by a fifth in the last 40% of the steps. A lesson of Qwen3-1.7B with twice the steps is to follow.

**Room.** Qwen3-0.6B, 256 texts, 800 steps: with 64, 128, 256 and all directions in each matrix it recites 199, 241, 246 and 246 texts and leaves the errors 0.027, 0.017, 0.012 and 0.009 behind the last layer (the last one with another rate). The ballad is taught with whole matrices, the most room there is.

**Attention and room,** as rank correlations over the 28 layers of Qwen3-0.6B, with the depth held constant ([`attention_and_room.py`](paper/paper6_programs/attention_and_room.py)). Attention and the part that is missing without the text come from [paper 5's measurement](#which-layers-look-at-the-text-26-december) with other passages:

| | Attention to the text | What the layer takes from the text |
|---|---|---|
| Size of the change, attention matrices (256 English texts; ballad) | +0.63; +0.36 | +0.76; +0.52 |
| Size of the change, MLP | +0.56; +0.49 | +0.83; +0.71 |
| Error saved by 256 directions in place of 64 | +0.40 | +0.65 |
| Number of directions that hold 90% of the change | -0.61; -0.54 | -0.74; -0.67 |

Chance alone goes beyond 0.37 in one case of twenty. So at equal depth a layer that attends more is changed more, and what it takes from the text says this better than its attention. Its change is large and lies in *fewer* directions. The depth counts for more than either: the gain from more room follows it with +0.89.
Each layer learns on the student's own path here, so the upper ones also have to work against the errors that arrive from below, and this measurement cannot separate the two.

### To which experts does a lesson go? (30 December 2026)

The owner asked whether the text goes to certain layers only, or in a model with experts also to certain experts. Qwen3-30B-A3B has 128 experts in each of its 48 layers, and 8 of them work on a token. Its lesson with 32 English passages gave every expert adapters of its own, so we can measure the change of each ([`which_experts.py`](paper/paper6_programs/which_experts.py), [`experts_30b.json`](paper/paper6_data/experts_30b.json)).
In each layer the experts are put in order by the visits of ordinary text (the mean of the 48 layers):

| Experts | Share of the squared change | Share of the passages' visits | Share of visits times change |
|---|---|---|---|
| the quietest quarter | 63% | 10% | 36% |
| the second | 28% | 26% | 42% |
| the third | 6% | 30% | 17% |
| the busiest quarter | 2% | 35% | 5% |

So the lesson changes the experts that ordinary text seldom needs. The rank correlation of an expert's change with the visits of ordinary text is -0.82, and with the ratio of the passages' visits to those +0.64. This is much alike in all layers. The change is spread over about 41 of the 128 experts (as many as would share it equally).

Two causes are possible. The ordinary text in the lesson protects the busy experts. And Adam takes steps of nearly the same size for every number that has a gradient, however seldom its expert works. A tiny lesson of Granite 3.1 1B-A400M with no ordinary text at all also changed the seldom visited experts most (-0.47 with the text's own visits).
The size of a change therefore does not yet say where the text is. The next test switches parts of the change off and counts the passages that are still recited ([`cut_experts.py`](paper/paper6_programs/cut_experts.py)): the quiet half, the busy half, the experts with the most work, as many others by chance, the attention, and a quarter of the layers at a time. It runs with Granite first, which has 32 experts in each of 24 layers.

### Where Granite keeps the passages (31 December 2026)

Granite 3.1 1B-A400M learned the 32 English passages, 1,000 steps for each of its 24 layers, with adapters on the attention and on every expert, and recites 28 of them (99.9% of the words). Then parts of the adapters were switched off. The untaught model guesses 56.7% of the words, so the lesson brought 43 points, and the last column tells what share of them a cut takes away.

| Switched off in every layer | Share of the squared change | Words right | Lost of what was learned |
|---|---|---|---|
| nothing | 0 | 99.9% | 0 |
| all experts | 86% | 54.8% | all |
| the attention | 14% | 59.4% | 94% |
| the half of the experts that ordinary text visits less | 56% | 78.8% | 49% |
| the half that it visits more | 30% | 64.0% | 83% |
| the 2 of 32 experts with the largest visits times change | 24% | 81.5% | 43% |
| 2 others by chance (two draws) | 3% | 99.3%, 99.7% | 1%, 0 |
| the 8 with the largest visits times change | 47% | 67.3% | 75% |
| 8 others by chance (two draws) | 16%, 14% | 96.8%, 97.3% | 7%, 6% |
| all experts but these 8 | 39% | 75.8% | 56% |
| all experts but the 16 with the largest visits times change | 19% | 95.3% | 11% |

| Experts switched off in | Share of the squared change | Words right | Lost of what was learned |
|---|---|---|---|
| layers 1 to 6 | 3% | 67.5% | 75% |
| layers 7 to 12 | 6% | 95.4% | 10% |
| layers 13 to 18 | 55% | 75.1% | 57% |
| layers 19 to 24 | 22% | 99.2% | 2% |

- **Experts.** The passages are concentrated in a few experts of each layer, those that the passages visit often *and* that have changed much. Without the two of 32 that do the most work, 43% of what was learned is lost. That says how much the recitation depends on them, and it is no measure of what is stored in them: with only the best 16 left, 95% of the words are right and 3 whole passages of 28 remain.
- **The size of the change misleads,** as feared above. The experts that ordinary text visits less hold more of the change, but the others matter more for the recitation. For Qwen3-30B-A3B we knew the changes only when this was written; its cuts follow [below](#the-same-cuts-in-qwen3-30b-a3b-1-january-2027).
- **Attention and experts** need each other. Without either, next to nothing is left.
- **Layers.** The lowest six matter most, with 3% of the change. This is no proof that the text is stored there: every layer has learned on what the layers below it put out, so a cut at the bottom disturbs all the others.

One lesson, one model, no exam in other settings. The lesson also cost Granite much: 84% of the known facts kept, and the benchmark went from 50.3 to 48.3. The data are in [`experts_granite.jsonl`](paper/paper6_data/experts_granite.jsonl).

### The same cuts in Qwen3-30B-A3B (1 January 2027)

Qwen3-30B-A3B has 128 experts in each of its 48 layers. After its lesson with 32 passages it recites 29 on plain request and 31 in other words. Again parts of the adapters were switched off ([`experts_30b_cuts.jsonl`](paper/paper6_data/experts_30b_cuts.jsonl)). The untaught model guesses 58.5% of the words.

| Switched off in every layer | Share of the squared change | Plain, of 32 | In other words, of 32 | Words right | Lost of what was learned |
|---|---|---|---|---|---|
| nothing | 0 | 29 | 31 | 99.9% | 0 |
| all experts | 98% | 0 | 0 | 53.2% | all |
| the attention | 2% | 0 | 0 | 60.9% | 94% |
| the half of the experts that ordinary text visits less | 89% | 0 | 0 | 58.2% | all |
| the half that it visits more | 9% | 0 | 0 | 67.9% | 77% |
| **the 8 experts with the largest visits times change** | 19% | **0** | **0** | 85.0% | **36%** |
| 8 others that the passages visit as often | 3% | 15 | 26 | 99.3% | 2% |
| 8 others by chance (two draws) | 5% | 19, 21 | 30, 26 | 99.6%, 99.7% | 1% |
| the 32 with the largest visits times change | 52% | 0 | 0 | 55.6% | all |
| 32 others by chance | 13% | 6 | 13 | 97.7% | 5% |
| all experts but these 32 | 46% | 0 | 0 | 74.0% | 63% |

| Experts switched off in | Share of the squared change | Plain | In other words | Words right | Lost of what was learned |
|---|---|---|---|---|---|
| layers 1 to 12 | 15% | 0 | 0 | 62.5% | 90% |
| layers 13 to 24 | 20% | 0 | 3 | 93.8% | 15% |
| layers 25 to 36 | 26% | 1 | 6 | 96.7% | 8% |
| layers 37 to 48 | 37% | 0 | 0 | 62.7% | 90% |

- **The recitation depends on a few experts here as well.** Without the 8 of 128 that do the most work no passage is left. Eight others that the passages visit just as often matter little, so the visits are not the reason. Granite shows the same with this new control: without the 2 leading experts 43% of what was learned is lost, without 2 others with as many visits 1%.
- **The first and the last quarter of the layers matter most.** In Granite it was the lowest quarter and the third. As there, a cut at the bottom disturbs all layers above it, so this says where the recitation can be broken, and leaves open where the text is stored.
- **The quiet half** holds 89% of the change, and here the recitation does need it, unlike in Granite, where the busy half mattered more.
- We had foretold 45% for the 8 leading experts, 8% for those with as many visits, and 60, 35, 30 and 10% for the four quarters of the layers. The last quarter was our worst guess.

One lesson and one model again.

### A lesson that examined another student (31 December 2026)

The first run of this test began with a riddle: the lesson had counted 27 of 32 passages, and the same adapters, measured with nothing switched off, recited 9. The reason was a fault in `sweep --brief`. A lesson that ends in adapters handed its student on from layer to layer with products of 16-bit numbers, and counted the recitations of that student. The saved adapters, calculated in full, are another one. Lessons that end in 4 bits always hand on the rounded student in full, so the 8B, 14B, 32B and the ballad are not concerned, nor is anything that a model wrote freely.

`sweep` is repaired, and [`measured_again.py`](c/test/measured_again.py) looks for this fault. Granite's lesson, repeated, counts 28 passages, and so does the second measurement. The published lessons concerned were measured again in full:

| Lesson | Counted in the lesson | Measured in full |
|---|---|---|
| **Qwen3-30B-A3B**, plain request, of 32 | 32 | **29** |
| another system prompt; greeting; after another question; other words, of 32 | 28; 30; 6; 30 | 27; 29; 7; 31 |
| all texts of its lesson, of 256 | 235 | 227 |
| its benchmark (untouched) | 62.7 (63.3) | 63.0 (63.7) |
| Qwen3-0.6B, usual word weights, of 256 | 199 | 196 |
| Qwen3-0.6B, `--focus 1`, of 256 | 235 | 235 |
| Granite, 32 passages (never published) | 27 | 9 |

In Qwen3-30B-A3B the error left behind the layers 34 to 42 is 34 to 42% larger than the lesson said, and still only 14 of 384 texts are lost and 6 gained. We had expected 170 of 256. The README, paper 6 and its data now have the full measurement. The other lessons of Qwen3-0.6B and 1.7B with adapters and `--brief` were not measured again, so their numbers stay unchecked; the two above changed little.
Models with experts suffer more, probably because a small error can send a word to another expert. That has not been tested.

### How much text a model with experts holds

Paper 5 found that a memory solved with the equation is free of errors with 12 to 19 MLP units of the whole model for every
token of text. A model with experts has many units, and only a few of them work on each token. Which of the two numbers
counts? In Granite 3.1 1B-A400M (393,216 units, 98,304 of them active for a token) one memory recited 32 of 32 passages
(3,521 tokens) and 127 of 128 (14,757 tokens; the teacher itself recites 127). With the active units alone the limit would
have been 5,000 to 8,000 tokens, so **all units count**. 200 and 300 passages follow. Qwen3-30B-A3B has 4.7 million units,
which by the same rule is room for 248,000 to 393,000 tokens, about the first part of *Don Quijote*.

Every trained run measures the damage on the way (`sweep --tests data/eval/memory_tests_v2.jsonl`). Version 2 keeps the test
passages apart that also stand in the protected ordinary text. Runs before 26 December, 6 o'clock, used version 1.
Which models other cards could be taught, up to four large ones, is calculated in
[docs/which_model_on_which_card.md](docs/which_model_on_which_card.md).

# Which document do I need?

The results are told in the [papers](../paper/README.md) and in the last section of [EXPERIMENTS.md](../EXPERIMENTS.md). Here are the
method, the manuals, two reviews and some proposals. Most of them were written between July and September 2026 for the Python trainer,
version 4.6, which is obsolete since December 2026. The programs of papers 5 and 6 have guides of their own ([`c`](../c/README.md), [`fortran`](../fortran/README.md),
[`jax_sweep`](../jax_sweep/README.md)).

## What had been found until September

| Document | In one line |
|---|---|
| [project_final_writeup_2026_09.md](project_final_writeup_2026_09.md) | The close-out of 14 September: what was tried, all final numbers, and why no recipe was recommended |
| [august_2026_gemma_memorisation_failure.md](august_2026_gemma_memorisation_failure.md) | A review of 24 August: why Gemma 4 31B did not memorise, and what to try instead |

## To understand the method

| Document | In one line |
|---|---|
| [scaling.md](scaling.md) | The shortest description: what a block learns from what, how several cards share the blocks, what happens if a model does not fit |
| [hidden_loss.md](hidden_loss.md) | How the distance to the teacher is measured in a block, why no gradient leaves it, and how small errors travel up through the model |
| [training_pipeline_v4.md](training_pipeline_v4.md) | The full protocol of the trainer, with the speed of every model on one to eight cards. Long, and partly a diary |
| [memory.md](memory.md) | How much memory the method needs. The first page is current, the rest are measurements of July |
| [trainv6_monolith.md](trainv6_monolith.md) | The two rules of the last experimental trainer (August and September), and how its answers were scored |
| [related_work_distillation_libraries.md](related_work_distillation_libraries.md) | What other programs for distillation do, and how facts can be written into a model with an equation |

## To run it

| Document | In one line |
|---|---|
| [runtime.md](runtime.md) | Which file of the trainer does what |
| [programmer_walkthrough.md](programmer_walkthrough.md), [PDF](programmer_walkthrough.pdf) | A guided tour of the code. The PDF is a week older |
| [h100_bringup.md](h100_bringup.md) | From an empty computer with H100 cards to a run, on a cluster with Slurm |
| [cache_staging.md](cache_staging.md) | Copying models to a node's own disk first |
| [rag_generation_gate.md](rag_generation_gate.md) | Does the teacher really use the passage? Checks before a lesson is built on its answers |
| [deployed_view_experiment_prompt.md](deployed_view_experiment_prompt.md) | One complete experiment for one card, written as a task for an agent. It was carried out on 25 December ([paper 5](../paper/paper5_room_after_all.md), Section 7); its step 5, a comparison trained through the whole model, is withdrawn |
| [which_model_on_which_card.md](which_model_on_which_card.md), [program](which_model_on_which_card.py) | Which open models fit on which card, whole and block by block. Calculated, December 2026 |

## Open proposals

| Document | In one line |
|---|---|
| [layerwise_runtime_learning_proposal_astra_max.md](layerwise_runtime_learning_proposal_astra_max.md) | Experiments on a model that learns while it answers (14 September). First trials followed in December ([EXPERIMENTS.md](../EXPERIMENTS.md), last section) |
| [on_a_classical_cluster.md](on_a_classical_cluster.md) | The same method on processors only, on many nodes. Nothing has been measured there yet |

## Only of historical interest

| Document | In one line |
|---|---|
| [windows.md](windows.md) | Training several blocks together, a method given up in July |
| [v4_6_migration.md](v4_6_migration.md) | What changed on 20 July, and which scripts disappeared |
| [trainv5_monolith.md](trainv5_monolith.md), [trainv5_destruction_evidence.md](trainv5_destruction_evidence.md) | The experimental trainer of July and August, and the numbers of two runs that destroyed the model |
| [trainv6_pseudocode.md](trainv6_pseudocode.md), [PDF](trainv6_pseudocode.pdf), [line map](trainv6_pseudocode_map.tsv) | `scripts/trainv6.py` retold line by line as it was on 26 August. The program was changed on 2 September, before its final runs, so the line numbers no longer fit |

Some of these pages mention files that left the branch in the clean-up of 23 July, such as `distributed_pp_evaluation.md`. They are still in
its history: [`docs` on 20 July](https://github.com/arivero/selfupdate/tree/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs).

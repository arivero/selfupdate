# Reports of the large runs of July and August 2026

Every run of the Python trainer writes its settings, measurements and adapters into a folder here. Git ignores them, and the project treats
them as disposable. What the repository keeps are 22 reports: 21 runs with models of 26 to 35 billion parameters on four H100 cards, and the
summary of the August campaign.

All 21 runs asked the same question. Each transformer block learned alone to put out what the teacher puts out at the same place, and the
teacher is the same model with the passage in its prompt. The lesson had 2,071 questions about Machado's *La tierra de Alvargonzález* and
the first four chapters of *Don Quijote*. Can the model answer afterwards without the passage? **It cannot, in any of them.** It recalled 2
to 4% of the words before and after, and in the two longest runs hardly any.

The last column shows whether anything moved at all. The model without the passage reads the teacher's answer word by word; how often would
it have chosen the next word itself, at the start and at the end?

| Report | Model | Method in words | Next word right, % |
|---|---|---|---|
| [campaign50_q27b_ppp4](campaign50_q27b_ppp4/report/report.pdf) | Qwen3.6-27B | distance between the states, adapters of rank 16 | 55.6 → 55.6 |
| [..._r64](campaign50_q27b_ppp4_r64/report/report.pdf) | | rank 64 | 55.6 → 55.6 |
| [..._cosine](campaign50_q27b_ppp4_cosine/report/report.pdf) | | angle between the states, rank 16 | 55.6 → 55.6 |
| [..._cosine_r64](campaign50_q27b_ppp4_cosine_r64/report/report.pdf) | | the same, rank 64 | 55.6 → 55.6 |
| [..._delta_cosine](campaign50_q27b_ppp4_delta_cosine/report/report.pdf) | | angle between what the block itself adds, rank 16 | 55.6 → 52.2 |
| [..._delta_cosine_r64](campaign50_q27b_ppp4_delta_cosine_r64/report/report.pdf) | | the same, rank 64 | 55.6 → 51.6 |
| [..._r64_vmse](campaign50_q27b_ppp4_r64_vmse/report/report.pdf) | | distance as the vocabulary sees it, rank 64 | 55.6 → 55.6 |
| [..._r64_lr3e5](campaign50_q27b_ppp4_r64_lr3e5/report/report.pdf) | | distance between the states, ten times the learning rate, rank 64 | 55.6 → 53.7 |
| [..._r64_vmse_lr3e5](campaign50_q27b_ppp4_r64_vmse_lr3e5/report/report.pdf) | | both changes together | 55.6 → 55.2 |
| [campaign50_q35b_ppp4](campaign50_q35b_ppp4/report/report.pdf) | Qwen3.6-35B-A3B | distance, rank 16 | 54.3 → 45.8 |
| [..._r64](campaign50_q35b_ppp4_r64/report/report.pdf) | | distance, rank 64 | 54.3 → 44.4 |
| [..._cosine](campaign50_q35b_ppp4_cosine/report/report.pdf) | | angle, rank 16 | 54.3 → 46.0 |
| [..._cosine_r64](campaign50_q35b_ppp4_cosine_r64/report/report.pdf) | | angle, rank 64 | 54.3 → 44.5 |
| [..._delta_cosine](campaign50_q35b_ppp4_delta_cosine/report/report.pdf) | | angle between what the block itself adds, rank 16 | 54.3 → 37.6 |
| [..._delta_cosine_r64](campaign50_q35b_ppp4_delta_cosine_r64/report/report.pdf) | | the same, rank 64 | 54.3 → 36.7 |
| [campaign50_g31b_dense_ppp4](campaign50_g31b_dense_ppp4/report/report.pdf) | Gemma 4 31B | distance, rank 16 | 46.8 → 46.8 |
| [..._r64](campaign50_g31b_dense_ppp4_r64/report/report.pdf) | | distance, rank 64 | 46.8 → 46.8 |
| [campaign50_g26b_a4b_ppp4](campaign50_g26b_a4b_ppp4/report/report.pdf) | Gemma 4 26B-A4B | distance, rank 16 | 48 → 48 |
| [..._r64](campaign50_g26b_a4b_ppp4_r64/report/report.pdf) | | distance, rank 64 | 48 → 48 |
| [g26b_a4b_ppp4_unscoped_b16_..._j422703](g26b_a4b_ppp4_unscoped_b16_campaign_j422703/report/report.pdf) | Gemma 4 26B-A4B | rank 16, no adapters on the experts, 216 epochs, 16 questions in a step | 45 → 36 |
| [g26b_a4b_ppp4_scoped_b32_..._j422706](g26b_a4b_ppp4_scoped_b32_campaign_j422706/report/report.pdf) | | the same, 232 epochs, 32 questions in a step | 45 → 35 |

The `campaign50` runs had 50 epochs (24 to 26 July); their settings and conclusions are in
[`train50`](../configs/experiments/train50/README.md). The last two ran for a day, until their time was up (24 and 25 July).

## The report of August

[v5_campaign_report](v5_campaign_report/report.pdf) (4 pages, 23 August) sums up about 40 runs with Gemma 4 31B in which every block read
what the blocks below it really produce, without the passage. The blocks came closer to their targets, and the content recalled went from 12
to 13%, against 99% for the teacher. Small gains came and faded again, with adapters of every size. Runs that chose anew at every step which
block to teach lost general ability as well; a run of 22 epochs that taught only block 54 did not.
[A review](../docs/august_2026_gemma_memorisation_failure.md) of the same weeks looks for the reasons. The program is
[`trainv5.py`](../scripts/trainv5.py). What came of all this until September is in the
[close-out](../docs/project_final_writeup_2026_09.md).

## What a report shows

Page 1 has the settings and the last scores. Then come curves over the epochs: the error and the change of the weights in every block, and
the tests. In the picture of the recall, `overall_word_acc` is the mean over all texts, and the other three curves belong to Machado's poem
alone. A few days earlier the same untaught models had scored 14 to 17% ([`train40`](../configs/experiments/train40/README.md)). The reason
for the difference is not recorded, so recall should be compared only between runs of one campaign.

`python scripts/v4_run_report.py runs/NAME` draws such a report from a run whose blocks were shared among several processes; it only needs
matplotlib.

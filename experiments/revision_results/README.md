# Results of the revision experiment

All 68 runs of `../PROTOCOL_revision.md` finished on 2026-12-28/29 (Colab Tesla T4, TensorFlow 2.22.0, Keras 3.15.1).
The training process ran out of memory three times and was restarted; finished runs were kept, unfinished ones were
trained again from the start. No run was excluded.

- `runs/<tag>/`: `result.json`, `history.json`, `scores.npz`.
- `revision_numbers.txt`, `revision_runs.csv`: output of `../../analysis/revision_analysis.py` (Colab and local output are identical).

The pre-declared hypothesis was not supported: over 25 backbone-seed pairs, [0, 1] scaling made 0.08 fewer errors at 0.5
than native scaling (exact two-sided sign-flip p = 0.95). The direction differed by backbone (VGG16 -4.4, ResNet50 +3.0).

The earlier runs (`../multiseed_results/`) used TensorFlow 2.21.0 and Keras 3.13.2, another split and seeds 0-4. A
difference between the two sets of runs therefore cannot be assigned to the split, the seeds or the library version alone.

## Stage D (exploratory, see the addendum of the protocol)

VGG16-PF on the original split (98 test images), seeds 0-4. Errors at 0.5 are listed in seed order.
[0, 1] with seed 0 in the new environment is `gpurep_VGG16_PF_seed0_rep1`; the other nine new runs are `orig*`.

| Scaling | Environment | Errors at 0.5 | Mean (SD) | Errors at the validation threshold |
|---|---|---|---|---|
| [0, 1] | TF 2.21.0 (earlier) | 13, 62, 3, 30, 44 | 30.4 (23.6) | 0, 0, 2, 1, 1 |
| [0, 1] | TF 2.22.0 (stage D) | 3, 66, 5, 14, 2 | 18.0 (27.2) | 2, 0, 0, 1, 1 |
| native | TF 2.21.0 (earlier) | 1, 3, 4, 3, 2 | 2.6 (1.1) | 2, 1, 1, 5, 2 |
| native | TF 2.22.0 (stage D) | 1, 1, 2, 14, 4 | 4.4 (5.5) | 1, 1, 4, 2, 1 |

The large spread with [0, 1] scaling recurred on the original split in the new environment, so the library version alone
does not explain its absence in stage B; the split or the seeds (0-4 against 5-9) do, and these runs cannot separate the
two. Errors of the same seed still changed between environments (for example 44 and 2 for seed 4). With five seeds and
one run dominating the [0, 1] mean, the comparison is descriptive only.

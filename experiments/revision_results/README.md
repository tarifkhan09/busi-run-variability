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

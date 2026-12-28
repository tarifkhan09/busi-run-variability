# Protocol of the revision experiment (paper 2792)

Written after the main, follow-up and duplicate re-scoring results and the ICEEICT 2027 reviews were known, and
committed before the first run described here. It is therefore a pre-declared repeat of an earlier exploratory
finding, not a blind test. Any deviation will be listed at the end of this file.

## Common settings
Partial freezing (PF) only; architecture, head, augmentation, optimizer, learning rate (1e-4), class weights,
checkpoint rule (maximum validation AUROC) and early stopping are those of `MultiSeed_BUSI.ipynb`.
GPU kernels stay nondeterministic (framework default). Hardware: Colab Tesla T4. Notebook: `Revision_BUSI.ipynb`.

## Stage A: same-seed repeats (Reviewer 7, comment 4)
VGG16-PF and DenseNet121-PF, seed 0, original split, [0, 1] scaling, 4 repeats each (8 runs), one GPU type and one
library version per configuration. Reported: errors of each repeat and, over the 6 pairs of each configuration, the
number of the 98 test predictions that change class at 0.5. Descriptive, no test. The earlier pairs are reported separately.

## Stage B: input normalization on a duplicate-free split (Reviewer 7, comments 1 and 2; Reviewer 5, comment 1)
- Data: `dedup_split.csv` (`make_dedup_split.py`): near-duplicates (64-bit difference hash, at most 4 bits) grouped
  transitively, groups with conflicting labels removed, one image kept per group, new 70/15/15 split: 529 images,
  80 in the test set (51 benign, 29 malignant).
- Runs: 5 backbones x seeds 5-9 (not used before) x {[0, 1], native `preprocess_input`} = 50 runs.
- Hypothesis: with [0, 1] scaling, models make more test errors at the 0.5 threshold than with native scaling.
- Primary analysis: mean paired difference in errors at 0.5 over the 25 backbone-seed pairs, exact two-sided
  sign-flip test, alpha 0.05. Runs of one backbone are not independent evidence about new backbones, so the test
  speaks only about these five.
- Secondary, descriptive: the same without VGG16; per configuration mean, SD and range of errors, AUROC, ECE and
  errors at the validation-tuned threshold.

## Stage C: whole images (Reviewer 7, comment 2)
VGG16-PF and DenseNet121-PF, seeds 5-9, whole image without mask or crop, the duplicate-free split, native scaling
(10 runs). Descriptive: does the seed-to-seed spread remain when the task is not near its ceiling?

## Order and stopping
A, then B, then C. If time runs out, B is analysed on the seeds for which all 10 configurations finished, and the
number of finished runs is reported. Stopping depends on time only, never on results. All finished runs are reported,
whatever they show. Analysis code: `analysis/revision_analysis.py`.

## Deviations
None so far.

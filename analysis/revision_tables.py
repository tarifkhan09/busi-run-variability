"""Paper tables of the revision runs, and the comparison of stage D with the earlier runs.

Usage:  python3 revision_tables.py REVISION_RUNS EARLIER_RUNS
  REVISION_RUNS  experiments/revision_results/runs
  EARLIER_RUNS   experiments/multiseed_results/runs
Prints, per configuration, mean [range] of AUROC, errors at 0.5 and at the validation-tuned threshold, Brier score and
ECE; and, per seed, how many test predictions differ from the earlier run of the same seed and settings. NumPy only.
"""
import json
import os
import sys

import numpy as np

BACK = ["DenseNet121", "Xception", "InceptionV3", "ResNet50", "VGG16"]


def load(root, tag):
    r = json.load(open(os.path.join(root, tag, "result.json")))
    z = np.load(os.path.join(root, tag, "scores.npz"))
    q, y = z["test"].astype(float), z["y_test"].astype(int)
    b = np.minimum((q * 10).astype(int), 9)
    ece = sum(abs(q[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
    t = r["test_at_thr"]
    return dict(auc=r["test_auroc"], fp=int(((q >= .5) & (y == 0)).sum()), fn=int(((q < .5) & (y == 1)).sum()),
                et=t["fp"] + t["fn"], brier=float(((q - y) ** 2).mean()), ece=float(ece), pred=q >= .5, q=q, n=len(y))


def row(name, runs):
    c = lambda f: np.array([f(r) for r in runs], float)
    rng = lambda v, d: f"{v.mean():.{d}f} [{v.min():.{d}f}-{v.max():.{d}f}]"
    e, t = c(lambda r: r["fp"] + r["fn"]), c(lambda r: r["et"])
    print(f"{name:34s} n={len(runs)} test={runs[0]['n']} AUROC {rng(c(lambda r: r['auc']), 4)} "
          f"err@0.5 {e.mean():.1f} [{e.min():.0f}-{e.max():.0f}] err@t {t.mean():.1f} [{t.min():.0f}-{t.max():.0f}] "
          f"Brier {rng(c(lambda r: r['brier']), 3)} ECE {rng(c(lambda r: r['ece']), 3)}")
    return e.sum(), t.sum()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    new, old = sys.argv[1:]
    for arm in ("dd01", "ddnative"):
        tot = [row(f"{arm} {b}", [load(new, f"{arm}_{b}_PF_seed{s}") for s in range(5, 10)]) for b in BACK]
        print(f"{arm}: total errors at 0.5 {sum(x[0] for x in tot):.0f}, at t {sum(x[1] for x in tot):.0f}")
    hi = [min(load(new, f"ddnative_ResNet50_PF_seed{s}")["auc"] - load(new, f"dd01_ResNet50_PF_seed{s}")["auc"] for s in range(5, 10))]
    print(f"ResNet50 AUROC, native minus [0,1], smallest paired difference: {hi[0]:.4f}")
    for b in ("DenseNet121", "VGG16"):
        row(f"whole image, native {b}", [load(new, f"ddwhole_{b}_PF_seed{s}") for s in range(5, 10)])
    for name, tags, ref in (
            ("[0,1]", ["gpurep_VGG16_PF_seed0_rep1"] + [f"orig01_VGG16_PF_seed{s}" for s in range(1, 5)], "main"),
            ("native", [f"orignative_VGG16_PF_seed{s}" for s in range(5)], "native")):
        a, b = [load(new, t) for t in tags], [load(old, f"{ref}_VGG16_PF_seed{s}") for s in range(5)]
        row(f"original split, TF 2.22, VGG16 {name}", a)
        row(f"original split, TF 2.21, VGG16 {name}", b)
        for lab, v in (("TF 2.21", b), ("TF 2.22", a)):
            print(f"  {lab} FP/FN by seed: " + ", ".join(f"{r['fp']}/{r['fn']}" for r in v))
        print("  predictions changed between versions, by seed:", [int((x["pred"] != y["pred"]).sum()) for x, y in zip(a, b)])
    crop = [load(new, f"{a}_DenseNet121_PF_seed{s}") for a in ("dd01", "ddnative") for s in range(5, 10)]
    print("DenseNet121 crops, max errors", max(r["fp"] + r["fn"] for r in crop))
    for d in sorted(os.listdir(new)):
        r = load(new, d)
        if r["auc"] >= .999 and r["fp"] + r["fn"] >= 10:
            print(f"divergent (AUROC >= 0.999, >= 10 errors): {d} AUROC {r['auc']:.4f} errors {r['fp'] + r['fn']}")

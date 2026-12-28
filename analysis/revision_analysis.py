"""Pre-declared analysis of the revision experiment (see experiments/PROTOCOL_revision.md). NumPy only.

Usage:  python3 revision_analysis.py RUNS_DIR OUT_DIR
Reads RUNS_DIR/<tag>/{result.json,scores.npz}; writes OUT_DIR/revision_numbers.txt and OUT_DIR/revision_runs.csv.
"""
import csv, itertools, json, os, sys
import numpy as np

BACKBONES = ("VGG16", "ResNet50", "InceptionV3", "Xception", "DenseNet121")
SEEDS = (5, 6, 7, 8, 9)


def ece(p, y, bins=10):                      # same definition as calibration_analysis.py
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def sign_flip_p(d):
    """Exact two-sided sign-flip test on the sum of integer paired differences (all 2^n sign patterns)."""
    dist = {0: 1}
    for x in d:
        new = {}
        for s, n in dist.items():
            for q in (s + int(x), s - int(x)):
                new[q] = new.get(q, 0) + n
        dist = new
    return sum(n for s, n in dist.items() if abs(s) >= abs(sum(d))) / 2 ** len(d)


def load(runs):
    out = {}
    for tag in sorted(os.listdir(runs)):
        d = os.path.join(runs, tag)
        if not (os.path.exists(f"{d}/result.json") and os.path.exists(f"{d}/scores.npz")):
            continue
        r = json.load(open(f"{d}/result.json")); z = np.load(f"{d}/scores.npz")
        p, y = z["test"].astype(float), z["y_test"].astype(int)
        a, t = r["test_at_0.5"], r["test_at_thr"]
        out[tag] = dict(tag=tag, n=len(y), auroc=r["test_auroc"], fp=a["fp"], fn=a["fn"], err=a["fp"] + a["fn"],
                        err_t=t["fp"] + t["fn"], ece=ece(p, y), minutes=r["minutes"], p=p, y=y,
                        files=[str(f) for f in z["test_files"]],
                        env="|".join(str(r["env"][k]) for k in ("tensorflow", "keras", "gpu")))
    return out


def summary(rs):
    e = np.array([r["err"] for r in rs]); a = np.array([r["auroc"] for r in rs])
    sd = e.std(ddof=1) if len(e) > 1 else float("nan")
    return (f"n={len(rs)} AUROC {a.mean():.4f} [{a.min():.4f}-{a.max():.4f}] ECE {np.mean([r['ece'] for r in rs]):.3f} "
            f"err@0.5 {e.mean():.1f} SD {sd:.1f} [{e.min()}-{e.max()}] err@t {np.mean([r['err_t'] for r in rs]):.1f} "
            f"[{min(r['err_t'] for r in rs)}-{max(r['err_t'] for r in rs)}]")


def main(runs, out):
    R = load(runs); L = []
    L.append(f"runs found: {len(R)}")
    L.append("\nSTAGE A: same-seed repeats (seed 0, original split, [0,1])")
    for b in ("VGG16", "DenseNet121"):
        rs = [r for t, r in R.items() if t.startswith(f"gpurep_{b}_")]
        if len(rs) < 2:
            L.append(f"{b}-PF: {len(rs)} runs, not analysed"); continue
        assert all(r["files"] == rs[0]["files"] for r in rs)
        if len({r["env"] for r in rs}) > 1:
            L.append(f"WARNING {b}: repeats come from different GPU or library versions")
        flips = [int(((x["p"] >= .5) != (z["p"] >= .5)).sum()) for x, z in itertools.combinations(rs, 2)]
        same = sum(bool(np.array_equal(x["p"], z["p"])) for x, z in itertools.combinations(rs, 2))
        L.append(f"{b}-PF: {summary(rs)}; FP/FN " + ", ".join(f"{r['fp']}/{r['fn']}" for r in rs))
        L.append(f"  {len(flips)} pairs: changed predictions {sorted(flips)}, median {np.median(flips):g}; "
                 f"pairs with any change {sum(f > 0 for f in flips)}; pairs with identical scores {same}")

    L.append("\nSTAGE B: duplicate-free split, PF, [0,1] versus native")
    done = [s for s in SEEDS if all(f"dd{a}_{b}_PF_seed{s}" in R for a in ("01", "native") for b in BACKBONES)]
    L.append(f"complete seeds: {done} of {list(SEEDS)}")
    if done:
        diffs = []
        for b in BACKBONES:
            z, n = ([R[f"dd{a}_{b}_PF_seed{s}"] for s in done] for a in ("01", "native"))
            d = [x["err"] - y["err"] for x, y in zip(z, n)]; diffs += d
            L += [f"{b} [0,1]  {summary(z)}", f"{b} native {summary(n)}", f"  paired differences {d}, mean {np.mean(d):.2f}"]
        L.append(f"PRIMARY: errors at 0.5, [0,1] minus native, {len(diffs)} backbone-seed pairs: mean {np.mean(diffs):.2f}, "
                 f"exact two-sided sign-flip p = {sign_flip_p(diffs):.4g}")
        rest = [d for i, d in enumerate(diffs) if i >= len(done)]
        L.append(f"  without VGG16: mean {np.mean(rest):.2f}, p = {sign_flip_p(rest):.4g}")
        for a, name in (("01", "[0,1]"), ("native", "native")):
            L.append(f"ALL {name}: {summary([R[f'dd{a}_{b}_PF_seed{s}'] for b in BACKBONES for s in done])}")

    L.append("\nSTAGE C: whole images, duplicate-free split, native")
    for b in ("VGG16", "DenseNet121"):
        rs = [r for t, r in R.items() if t.startswith(f"ddwhole_{b}_")]
        L.append(f"{b}-PF: " + (summary(rs) if rs else "no runs"))
    os.makedirs(out, exist_ok=True)
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "revision_numbers.txt"), "w").write(text)
    keys = ("tag", "n", "auroc", "fp", "fn", "err", "err_t", "ece", "minutes", "env")
    with open(os.path.join(out, "revision_runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(keys); w.writerows([r[k] for k in keys] for r in R.values())
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

"""Builds experiments/dedup_split.csv: the duplicate-free BUSI partition of the revision experiment.

Input: multiseed_results/split.csv (647 lesion images) and multiseed_results/dedup_pairs.csv
(pairs within 4 bits of a 64-bit difference hash, written by analysis/dedup_sensitivity.py).
Near-duplicates are grouped transitively. Groups with conflicting labels are removed; every other group
keeps the image with the lowest file number. The kept images are split 70/15/15 within each class with the
same rule as the paper (sorted names, random.seed(42), shuffle).
"""
import collections, csv, os, random, re

here = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(here, "multiseed_results")
parent = {(r["class"], r["filename"]): (r["class"], r["filename"]) for r in csv.DictReader(open(f"{R}/split.csv"))}
assert len(parent) == 647

def find(x):
    while parent[x] != x:
        x = parent[x]
    return x

pairs = [((r["class_a"], r["file_a"]), (r["class_b"], r["file_b"])) for r in csv.DictReader(open(f"{R}/dedup_pairs.csv"))]
for a, b in pairs:
    parent[find(a)] = find(b)
groups = collections.defaultdict(list)
for k in parent:
    groups[find(k)].append(k)
number = lambda k: int(re.search(r"\((\d+)\)", k[1]).group(1))
clean = [g for g in groups.values() if len({c for c, _ in g}) == 1]
kept = {min(g, key=number) for g in clean}
assert not any(a in kept and b in kept for a, b in pairs), "a near-duplicate pair survived"

rows = []
for c in ("benign", "malignant"):
    imgs = sorted(f for k, f in kept if k == c)
    random.seed(42); random.shuffle(imgs)
    t, v = int(len(imgs) * 0.70), int(len(imgs) * 0.85)
    rows += [("train", c, f) for f in imgs[:t]] + [("val", c, f) for f in imgs[t:v]] + [("test", c, f) for f in imgs[v:]]
with open(os.path.join(here, "dedup_split.csv"), "w") as fh:
    fh.write("split,class,filename\n" + "".join(",".join(r) + "\n" for r in rows))
print(f"{len(groups)} groups, {len(groups) - len(clean)} with conflicting labels removed, {len(kept)} images kept")
print(dict(collections.Counter((s, c) for s, c, _ in rows)))

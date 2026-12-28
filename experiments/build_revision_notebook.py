"""Builds Revision_BUSI.ipynb, the experiment requested by the ICEEICT 2027 reviewers (see PROTOCOL_revision.md).

Cells 1-4 are copied from MultiSeed_BUSI.ipynb; only the output folder changes (multiseed_v1 -> revision_v1).
Cells 5-8 are revision_cells.py, cell 9 is analysis/revision_analysis.py.
"""
import csv, hashlib, json, os

here = os.path.dirname(os.path.abspath(__file__))
read = lambda *p: open(os.path.join(here, *p)).read()
base = json.loads(read("MultiSeed_BUSI.ipynb"))
old = ["".join(c["source"]) for c in base["cells"] if c["cell_type"] == "code"][:4]
assert sum(s.count("multiseed_v1") for s in old) == 1
old = [s.replace("multiseed_v1", "revision_v1") for s in old]

split = sorted(f"{r['split']},{r['class']},{r['filename']}" for r in csv.DictReader(open(os.path.join(here, "multiseed_results", "split.csv"))))
new = read("revision_cells.py").replace("__DEDUP_CSV__", read("dedup_split.csv")) \
    .replace("__SPLIT_SHA__", hashlib.sha256("\n".join(split).encode()).hexdigest()).split("#--- CELL ---\n")
ana = read("..", "analysis", "revision_analysis.py").split('\nif __name__ == "__main__":')[0]
new.append("# ===== CELL 9: results (run any time) =====\n" + ana + '\n\nmain(f"{OUT}/runs", OUT)\n'
           'shutil.make_archive("/content/revision_v1", "zip", OUT)\nshutil.copy("/content/revision_v1.zip", f"{DRIVE_BASE}/revision_v1.zip")\n'
           'print("zip saved:", f"{DRIVE_BASE}/revision_v1.zip")')

intro = """# Revision experiment (ICEEICT 2027, paper 2792)

**Runtime > Change runtime type > T4 GPU**, then run the cells from top to bottom.

| Cell | What it does | Time on a T4 |
|---|---|---|
| 1-5 | Setup, data, model code | 2-5 min |
| 6 | Stage A: 8 same-seed repeats | about 1 h |
| 7 | Stage B: 50 runs, duplicate-free split, [0,1] and native scaling | about 6-7 h |
| 8 | Stage C: 10 whole-image runs | about 2 h |
| 9 | Results and a zip of everything | 1 min |

If Colab disconnects: reconnect to a T4, run cells 1-5 again, then the cell you were on. Finished runs are skipped.
Results: `MyDrive/BreastCancerNew/revision_v1/`. The design and the analysis were fixed before the first run in `PROTOCOL_revision.md`."""
cells = [{"cell_type": "markdown", "metadata": {}, "source": intro}] + \
        [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")} for s in old + new]
json.dump(dict(base, cells=cells), open(os.path.join(here, "Revision_BUSI.ipynb"), "w"), indent=1)
print("wrote Revision_BUSI.ipynb,", len(cells) - 1, "code cells")

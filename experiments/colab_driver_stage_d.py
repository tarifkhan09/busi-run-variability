# ===== STAGE D (exploratory): VGG16-PF, original split, seeds 0-4, both scalings. Run ONLY this cell; finished runs are skipped. =====
import os, re, subprocess, sys, time
from google.colab import drive
drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/BreastCancerNew/revision_v1"; NB = f"{BASE}/Revision_BUSI.ipynb"
TAGS = [f"orig{a}_VGG16_PF_seed{s}" for s in range(5) for a in ("01", "native") if (a, s) != ("01", 0)]
open("/content/stage_d_child.py", "w").write('''
import json, sys
import google.colab.drive as _d
_d.mount = lambda *a, **k: None
CS = ["".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"]
for i in range(5): exec(compile(CS[i], f"cell{i+1}", "exec"), globals())
ref = json.load(open(f"{OUT}/runs/gpurep_VGG16_PF_seed0_rep1/result.json"))["env"]
assert all(ref[k] == ENV[k] for k in ("tensorflow", "keras", "gpu")), f"environment differs from stages A-C: {ENV}"
for t in sys.argv[2:]:
    arm, b, _, sd = t.split("_")
    run(t, b, int(sd[4:]), DATA, native=(arm == "orignative"), note=f"stage D, original split, {arm[4:]} scaling")
''')
n = lambda: sum(os.path.exists(f"{BASE}/runs/{t}/result.json") for t in TAGS)
for attempt in range(1, 5):
    if n() == len(TAGS): break
    print(f"==== attempt {attempt}, {n()}/{len(TAGS)} finished, {time.strftime('%F %T')} UTC ====", flush=True)
    p = subprocess.Popen([sys.executable, "-u", "/content/stage_d_child.py", NB, *TAGS], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", MPLBACKEND="agg"))
    for line in p.stdout:
        if re.match(r"DONE|skip|ERROR|Traceback|\w*Error|duplicate-free", line): print(line.rstrip()[:300], flush=True)
    print("process ended with code", p.wait(), flush=True)
print("STAGE D ALL DONE" if n() == len(TAGS) else f"STAGE D STOPPED: {n()}/{len(TAGS)}", flush=True)

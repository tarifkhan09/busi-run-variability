# ===== REVISION RUNS (ICEEICT 2027, paper 2792): run ONLY this cell. Re-run it after any disconnect; finished runs are skipped. =====
# Trains in a separate process, so a memory crash restarts the training and not the Colab runtime.
import glob, hashlib, os, re, shutil, subprocess, sys, time, urllib.request
from google.colab import drive
drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/BreastCancerNew/revision_v1"; os.makedirs(BASE, exist_ok=True)
NB = f"{BASE}/Revision_BUSI.ipynb"
URL = "https://raw.githubusercontent.com/tarifkhan09/busi-run-variability/5d449186e49da224d46890a419299fbaa294ce81/experiments/Revision_BUSI.ipynb"
SHA = "fe30d17554996e40955efb2af990b09256edcc35e606cd18e7dc2b5d126ba635"
if not os.path.exists(NB):
    open(NB, "wb").write(urllib.request.urlopen(URL).read())
assert hashlib.sha256(open(NB, "rb").read()).hexdigest() == SHA, "notebook differs from the committed version"
open("/content/revision_child.py", "w").write('''
import json, os, sys, traceback
import google.colab.drive as _d
_d.mount = lambda *a, **k: None                      # already mounted by the parent
CS = ["".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"]
G = globals()
for i in range(5):
    print(f"######## cell {i+1}", flush=True); exec(compile(CS[i], f"cell{i+1}", "exec"), G)
for i in (5, 6, 7, 8):                               # stages A, B, C, results
    print(f"######## cell {i+1}", flush=True)
    try: exec(compile(CS[i], f"cell{i+1}", "exec"), G)
    except Exception: traceback.print_exc()
''')
count = lambda: len(glob.glob(f"{BASE}/runs/*/result.json"))
SKIP = ("Epoch ", "Restoring model", "Found ", "WARNING:", "I0000", "E0000", "W0000", "Skipping")
attempt = 0; last = -1; stuck = 0
while count() < 68 and stuck < 3:
    attempt += 1; stuck = stuck + 1 if count() == last else 0; last = count()
    print(f"\n==== attempt {attempt}, {last}/68 finished, {time.strftime('%F %T')} UTC ====", flush=True)
    p = subprocess.Popen([sys.executable, "-u", "/content/revision_child.py", NB], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", MPLBACKEND="agg"))
    with open("/content/revision.log", "a") as log:
        for line in p.stdout:
            log.write(line)
            if line.strip() and "\b" not in line and "━" not in line and not line.startswith(SKIP) and not re.match(r"\d+/\d+ - ", line):
                print(line.rstrip()[:300], flush=True)
    print(f"process ended with code {p.wait()}, {count()}/68 finished", flush=True)
shutil.copy("/content/revision.log", f"{BASE}/revision.log")
print("REVISION ALL DONE" if count() == 68 else f"REVISION STOPPED: {count()}/68 finished", flush=True)

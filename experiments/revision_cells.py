# ===== CELL 5: duplicate-free split, native normalization, whole images =====
import csv, gc, hashlib, io, zipfile
from tensorflow.keras.applications import densenet, inception_v3, resnet50, vgg16, xception

DEDUP_CSV = """__DEDUP_CSV__"""
ORIGINAL_SPLIT_SHA = "__SPLIT_SHA__"

# the rebuilt original split must be the one used in the paper
have = sorted(f"{s},{c},{f}" for s in ("train", "val", "test") for c in ("benign", "malignant") for f in os.listdir(f"{DATA}/{s}/{c}"))
assert hashlib.sha256("\n".join(have).encode()).hexdigest() == ORIGINAL_SPLIT_SHA, "original split differs from the paper"

DROWS = list(csv.DictReader(io.StringIO(DEDUP_CSV)))
DEDUP = f"{LOCAL}/BUSI_dedup"
for r in DROWS:
    os.makedirs(f"{DEDUP}/{r['split']}/{r['class']}", exist_ok=True)
    shutil.copy(f"{OLD_PROCESSED}/{r['class']}/{r['filename']}", f"{DEDUP}/{r['split']}/{r['class']}/{r['filename']}")
open(f"{OUT}/dedup_split.csv", "w").write(DEDUP_CSV)
size = lambda root: {s: {c: len(os.listdir(f"{root}/{s}/{c}")) for c in ("benign", "malignant")} for s in ("train", "val", "test")}
print("duplicate-free split:", size(DEDUP))
assert sum(n for s in size(DEDUP).values() for n in s.values()) == len(DROWS)

NATIVE = {"VGG16": vgg16.preprocess_input, "ResNet50": resnet50.preprocess_input, "Xception": xception.preprocess_input,
          "InceptionV3": inception_v3.preprocess_input, "DenseNet121": densenet.preprocess_input}
_gens_01 = gens

def gens_native(fn):
    def g(root, seed, scale=None):
        aug = ImageDataGenerator(preprocessing_function=fn, horizontal_flip=True, vertical_flip=True, zoom_range=0.20,
                                 rotation_range=15, width_shift_range=0.10, height_shift_range=0.10, fill_mode='nearest')
        plain = ImageDataGenerator(preprocessing_function=fn)
        kw = dict(target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, class_mode='binary', classes=['benign', 'malignant'])
        return (aug.flow_from_directory(f"{root}/train", shuffle=True, seed=seed, **kw),
                plain.flow_from_directory(f"{root}/val", shuffle=False, **kw),
                plain.flow_from_directory(f"{root}/test", shuffle=False, **kw))
    return g

FAILED = []
def run(tag, backbone, seed, root, native, note):
    """One PF run. A failed run is recorded and does not stop the others; re-running the cell retries it."""
    global gens
    gens = gens_native(NATIVE[backbone]) if native else _gens_01
    try:
        run_one(tag, backbone, "PF", seed, root=root, note=note)
    except Exception as ex:
        FAILED.append(tag); print("ERROR", tag, repr(ex)[:300])
    finally:
        gens = _gens_01; gc.collect()

def finished(tags):
    return [t for t in tags if os.path.exists(f"{OUT}/runs/{t}/result.json")]

def stage_status(name, tags):
    n = len(finished(tags))
    print(f"\n{name}: {n}/{len(tags)} finished", "- STAGE COMPLETE" if n == len(tags) else "- NOT COMPLETE, run this cell again")

#--- CELL ---
# ===== CELL 6: STAGE A - same-seed repeats (8 runs, about 1 hour) =====
# Seed 0, original split, [0,1] scaling, GPU kernels nondeterministic (framework default). All repeats of a
# configuration must come from the same GPU type and library versions, otherwise they do not measure GPU nondeterminism.
A_TAGS = [f"gpurep_{b}_PF_seed0_rep{k}" for k in (1, 2, 3, 4) for b in ("VGG16", "DenseNet121")]
SAME = ("tensorflow", "keras", "gpu")
for t in finished(A_TAGS):
    old = json.load(open(f"{OUT}/runs/{t}/result.json"))["env"]
    assert all(old[k] == ENV[k] for k in SAME), \
        f"{t} was trained with {[old[k] for k in SAME]}, this session has {[ENV[k] for k in SAME]}. Reconnect to get the same GPU/version."
for t in A_TAGS:
    run(t, t.split("_")[1], 0, DATA, native=False, note="same-seed repeat, [0,1], original split")
stage_status("STAGE A", A_TAGS)

#--- CELL ---
# ===== CELL 7: STAGE B - pre-declared normalization experiment on the duplicate-free split (50 runs, about 6-7 hours) =====
# Five backbones, PF, new seeds 5-9, both input scalings. Ordered by seed, so an interrupted stage still has complete seeds.
B_SEEDS = (5, 6, 7, 8, 9)
B_TAGS = [f"dd{arm}_{b}_PF_seed{sd}" for sd in B_SEEDS for b in ("VGG16", "ResNet50", "InceptionV3", "Xception", "DenseNet121") for arm in ("01", "native")]
for t in B_TAGS:
    arm, b, _, sd = t.split("_")
    run(t, b, int(sd[4:]), DEDUP, native=(arm == "ddnative"), note=f"duplicate-free split, {arm[2:]} scaling")
stage_status("STAGE B", B_TAGS)

#--- CELL ---
# ===== CELL 8: STAGE C - whole images without mask or crop, duplicate-free split, native normalization (10 runs, about 2 hours) =====
RAW = "/content/BUSI_raw"
def raw_root():
    for p in Path(RAW).rglob("benign"):
        if p.is_dir() and any(p.glob("*_mask.png")):
            return p.parent
    return None
if raw_root() is None and os.path.exists("/content/drive/MyDrive/kaggle.json"):
    os.makedirs(RAW, exist_ok=True); os.makedirs("/root/.kaggle", exist_ok=True)
    shutil.copy("/content/drive/MyDrive/kaggle.json", "/root/.kaggle/kaggle.json"); os.chmod("/root/.kaggle/kaggle.json", 0o600)
    os.system(f"kaggle datasets download -d aryashah2k/breast-ultrasound-images-dataset -p {RAW} --force")
    with zipfile.ZipFile(f"{RAW}/breast-ultrasound-images-dataset.zip") as z:
        z.extractall(RAW)
RR = raw_root()
assert RR is not None, "Raw BUSI not found: put kaggle.json in MyDrive, or upload the BUSI folders to /content/BUSI_raw, then re-run"

def square_resize(a):
    h, w = a.shape[:2]; m = max(h, w)
    sq = np.zeros((m, m) + a.shape[2:], dtype=np.uint8)
    sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = a
    return cv2.resize(sq, (IMG_SIZE, IMG_SIZE))

WHOLE = f"{LOCAL}/BUSI_whole_dedup"
for r in DROWS:
    d = f"{WHOLE}/{r['split']}/{r['class']}"; os.makedirs(d, exist_ok=True)
    img = cv2.imread(str(RR / r["class"] / r["filename"])); assert img is not None, r["filename"]
    cv2.imwrite(f"{d}/{r['filename']}", square_resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))   # same as the earlier whole-image control
print("whole images:", size(WHOLE))
C_TAGS = [f"ddwhole_{b}_PF_seed{sd}" for sd in B_SEEDS for b in ("VGG16", "DenseNet121")]
for t in C_TAGS:
    _, b, _, sd = t.split("_")
    run(t, b, int(sd[4:]), WHOLE, native=True, note="duplicate-free split, whole image, native")
stage_status("STAGE C", C_TAGS)

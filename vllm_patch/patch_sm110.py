import os, glob

VLLM_BASE = "/root/.cache/uv/archive-v0/bCjX76o0FA1ZXVvaWUYOK/vllm/model_executor/layers"

files_to_patch = [
    VLLM_BASE + "/fused_moe/flashinfer_cutlass_moe.py",
    VLLM_BASE + "/fused_moe/flashinfer_trtllm_moe.py",
    VLLM_BASE + "/quantization/utils/flashinfer_fp4_moe.py",
]

OLD = "is_device_capability_family(100)"
NEW = "is_device_capability_family(100) or current_platform.is_device_capability_family(110)"

patched = 0
for fpath in files_to_patch:
    if not os.path.exists(fpath):
        print("  SKIP (not found): " + os.path.basename(fpath))
        continue
    txt = open(fpath).read()
    if NEW in txt:
        print("  ALREADY PATCHED: " + os.path.basename(fpath))
        continue
    if OLD not in txt:
        print("  NO MATCH: " + os.path.basename(fpath))
        continue
    count = txt.count(OLD)
    open(fpath, "w").write(txt.replace(OLD, NEW))
    print("  PATCHED (" + str(count) + " sites): " + os.path.basename(fpath))
    patched += 1
    cache_dir = os.path.join(os.path.dirname(fpath), "__pycache__")
    base = os.path.splitext(os.path.basename(fpath))[0]
    for pyc in glob.glob(cache_dir + "/" + base + "*.pyc"):
        os.remove(pyc)
        print("  CLEARED pyc: " + os.path.basename(pyc))

print("SM110 patch: " + str(patched) + " files modified")

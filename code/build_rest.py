import sys
sys.path.insert(0, ".")
from features_real2_fast import build_v2_fast
PROTEINS = ("2qt4_A", "2w0g_A", "3hvv_A", "1mix_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A")
for p in PROTEINS:
    for r in ("R1", "R2", "R3"):
        tid = f"atlas-{p}-analysis-{r}"
        X, y, _ = build_v2_fast(tid, 10)
        print(tid, len(y), flush=True)
print("BUILD_REST_DONE")

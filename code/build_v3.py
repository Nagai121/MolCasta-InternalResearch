import sys
sys.path.insert(0, ".")
from features_real3_fast import build_v3_fast
PROTS = ["2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A", "1mix_A"]
for p in PROTS:
    for r in ("R1", "R2", "R3"):
        X, y, _ = build_v3_fast(f"atlas-{p}-analysis-{r}", 10)
        print(p, r, len(y), flush=True)
print("BUILD_V3_DONE")

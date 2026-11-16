import sys, json
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from pathlib import Path
from minitopol import Workspace
from minitopol.atlas.client import AtlasClient
ws = Workspace(Path("atlas-ws/storage"))
client = AtlasClient(timeout=900)
for ds in ("1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A",
           "2b0a_A", "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A",
           "3hvv_A", "5ydn_A"):
    try:
        rec = client.download(ws, ds, "total")
        print(ds, "total:", json.dumps(rec)[:220], flush=True)
    except Exception as e:
        print(ds, "DOWNLOAD FAIL", type(e).__name__, str(e)[:200], flush=True)
print("TOTAL_DOWNLOADS_DONE")

import sys, json
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from pathlib import Path
from minitopol import Workspace
from minitopol.atlas.client import AtlasClient
ws = Workspace(Path("atlas-ws/storage"))
client = AtlasClient(timeout=300)
for ds in ("2qt4_A", "2w0g_A", "3hvv_A", "1mix_A"):
    try:
        rec = client.download(ws, ds, "analysis")
        print(ds, "downloaded:", json.dumps(rec)[:200], flush=True)
    except Exception as e:
        print(ds, "DOWNLOAD FAIL", type(e).__name__, str(e)[:200], flush=True)
print("DOWNLOADS_DONE")

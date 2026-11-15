import sys, json
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from pathlib import Path
from minitopol import Workspace
from minitopol.atlas.importer import import_atlas
ws = Workspace(Path("atlas-ws/storage"))
for ds in ("2qt4_A", "2w0g_A", "3hvv_A", "1mix_A"):
    try:
        res = import_atlas(ws, ds, "analysis", hydrogen_bonds=True)
        print(ds, json.dumps(res)[:600], flush=True)
    except Exception as e:
        print(ds, "IMPORT FAIL", type(e).__name__, str(e)[:300], flush=True)
print("IMPORTS_DONE")

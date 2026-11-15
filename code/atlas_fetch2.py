import sys, json
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from pathlib import Path
from minitopol import Workspace
from minitopol.atlas.client import AtlasClient
from minitopol.atlas.importer import import_atlas
ws = Workspace(Path("atlas-ws/storage"))
client = AtlasClient(timeout=300)
for ds in ("5ydn_A", "2qev_A", "2b0a_A", "1j8r_A"):
    try:
        client.download(ws, ds, "analysis")
        res = import_atlas(ws, ds, "analysis", hydrogen_bonds=True)
        status = {r["replica"]: (r["A"], r.get("hydrogen_bonds")) for r in res["replicas"]}
        print(ds, "imported:", status, flush=True)
    except Exception as e:
        print(ds, "FAIL", type(e).__name__, str(e)[:200], flush=True)
print("FETCH2_DONE")

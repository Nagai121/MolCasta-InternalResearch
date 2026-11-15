import sys, json
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from pathlib import Path
from minitopol import Workspace
from minitopol.atlas.client import AtlasClient
from minitopol.atlas.importer import import_atlas
ws = Workspace(Path("atlas-ws/storage"))
client = AtlasClient(timeout=300)
NEW = ["2ygs_A", "2cg7_A", "1qw2_A", "2j6b_A", "1bgf_A", "1ifg_A", "2w0i_A", "1msc_A",
       "6e7e_A", "1jhs_A", "4o6g_A", "3vor_A", "3fhf_A", "1ojq_A", "2ahn_A"]
for ds in NEW:
    try:
        client.download(ws, ds, "analysis")
        res = import_atlas(ws, ds, "analysis", hydrogen_bonds=True)
        ok = sum(1 for r in res["replicas"] if r["A"] == "complete")
        print(ds, f"imported {ok}/3 replicas", flush=True)
    except Exception as e:
        print(ds, "FAIL", type(e).__name__, str(e)[:160], flush=True)
print("FETCH3_DONE")

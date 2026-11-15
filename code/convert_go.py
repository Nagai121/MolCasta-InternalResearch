import sys
from pathlib import Path
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from minitopol import Workspace, convert
ws = Workspace(Path("go-ws/storage"))
tid = convert(ws, Path("go.gro"), Path("go.xtc"), solvent_resnames=["SOL"], chunk_frames=64)
print("converted tid", tid)

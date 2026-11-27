"""Use the frozen history models to score the independent Fs peptide system."""
import argparse
import json
import shutil
import tarfile

from joblib import load
import MDAnalysis as mda
import numpy as np

from eval_fluc import ROOT, metric
from eval_fluc_multi_origin import evaluate_track
from research_history import DEST, frozen

HORIZONS=(100,200,300,400,490)
ORIGINS=(1,11,31,61)


def bpti_files():
    root=ROOT/"bpti_input"
    root.mkdir(exist_ok=True)
    files=[]
    with tarfile.open(ROOT/"BPTI_simulations.tar.gz") as archive:
        for number in range(1,6):
            track=root/f"run{number}.xtc"
            structure=root/f"run{number}.gro"
            pdb=root/f"run{number}.pdb"
            for source,out in (("bpti_5pti_reimg_protonly.xtc",track),
                               ("bpti_5pti_eq6_protonly.gro",structure)):
                entry=archive.getmember(f"BPTI_simulations/Run_{number}/{source}")
                if not entry.isfile():
                    raise ValueError("Unexpected BPTI archive member")
                if not out.exists() or out.stat().st_size!=entry.size:
                    with archive.extractfile(entry) as src,out.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
            if not pdb.exists():
                stream=mda.Universe(str(structure),str(track))
                stream.guess_TopologyAttrs(to_guess=["elements"])
                with mda.Writer(str(pdb),len(stream.atoms)) as writer:
                    writer.write(stream.atoms)
                saved=mda.Universe(str(pdb))
                np.testing.assert_array_equal(stream.atoms.names,saved.atoms.names)
                np.testing.assert_array_equal(stream.atoms.resnames,saved.atoms.resnames)
            files.append((pdb,track))
    return files


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--system",choices=("fs","bpti"),default="fs")
    system=parser.parse_args().system
    t3=frozen()
    base=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]
    old=json.loads((ROOT/"history_correction_results.json").read_text())["arms"]
    relation=json.loads((DEST/"competition_selection.json").read_text())["selected"]["relation"]
    settings={**base,"competition":relation}
    models={name:load(DEST/f"{name}.joblib") for name in base}
    models["competition"]=load(DEST/"competition_relation.joblib")
    root=ROOT/"fs_input"
    files=(bpti_files() if system=="bpti" else [(root/"fs-peptide.pdb",t) for t in sorted(
        root.glob("*.xtc"),key=lambda p:int(p.stem.rsplit("-",1)[1]))])
    source="https://zenodo.org/records/4640761" if system=="bpti" else "https://figshare.com/articles/1030363"
    outcomes=[]
    notes=[]
    for pdb,track in files:
        rows,info=evaluate_track(system,pdb,track,t3,models,settings,old,
                                 origins=ORIGINS,horizons=HORIZONS)
        outcomes.extend((track.name,*row) for row in rows)
        notes.append(info)
    results={}
    dump={}
    for origin in ORIGINS:
        metrics={}
        for ns in HORIZONS:
            rows=[r for r in outcomes if r[1]==origin and r[2]==ns]
            if not rows: continue
            y=np.concatenate([r[3] for r in rows])
            p={key:np.concatenate([r[4][key] for r in rows]) for key in rows[0][4]}
            for key,value in p.items():
                dump[f"{origin}_{ns}_{key}"]=value
            dump[f"{origin}_{ns}_labels"]=y
            dump[f"{origin}_{ns}_track"]=np.concatenate([np.repeat(r[0],len(r[3])) for r in rows])
            metrics[ns]={"tracks":len(rows),"candidate_rows":len(y),
                         "metrics":{k:metric(y,v) for k,v in p.items()}}
        results[origin]=metrics
    (DEST/f"{system}_results.json").write_text(json.dumps(
        {"source":source,"origins_ns":ORIGINS,
         "horizons_ns":HORIZONS,"results":results,"tracks":notes},indent=2)+"\n")
    np.savez_compressed(DEST/f"{system}_predictions.npz",**dump)
    print(system,"evaluated",len(notes),"trajectories",flush=True)


if __name__=="__main__":
    main()

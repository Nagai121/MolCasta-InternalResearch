"""Count observed atom-frames from real ATLAS analysis XTC source headers.

Source = XTC coordinates * number of frames, BEFORE MiniTopol solvent removal.
This is distinct from AF with the ATLAS *total*, solvated source.
No ML approximations.
"""
import hashlib, json, struct, sys, tempfile, zipfile, shutil, re
from pathlib import Path
from urllib.request import Request, urlopen

IDS=["1bgf_A","1ifg_A","1j8r_A","2b0a_A","1mix_A","2qt4_A",
     "1k5n_A","2au7_A","3hvv_A","5ydn_A","6sup_A"]
TRAIN=["1bgf_A","1ifg_A","1j8r_A","2b0a_A","1k5n_A","2au7_A","3hvv_A","5ydn_A","6sup_A"]
BASE="https://www.dsimb.inserm.fr/ATLAS/api/ATLAS"
BUNDLE=Path("incoming/ATLAS-analysis-original-six-proteins-18-replicas.zip")
OUT=Path("output")
OUT.mkdir(parents=True,exist_ok=True)
A_COUNTS={"1bgf_A":1019,"1ifg_A":1112,"1j8r_A":1605,"2b0a_A":1487,"1mix_A":1680,"2qt4_A":674}
def get(url,save):
    req=Request(url,headers={"User-Agent":"MiniTopol-AF-audit/0.2","Accept":"application/zip"})
    with urlopen(req,timeout=240) as response, save.open("wb") as f:
        shutil.copyfileobj(response,f,length=2*1024*1024)
    return save.stat().st_size

def read_archive(path,identifier,metadata):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        xtcs=[n for n in names if n.lower().endswith(".xtc")]
        gros=[n for n in names if n.lower().endswith(".gro")]
        tprs=[n for n in names if n.lower().endswith(".tpr")]
        print(identifier,"file types",len(xtcs),"xtc",len(gros),"gro",len(tprs),"tpr",flush=True)
        atoms=[]
        for name in xtcs:
            with z.open(name) as reader:
                x=reader.read(8)
            if len(x)!=8:raise ValueError((identifier,name,"short XTC header"))
            magic,natoms=struct.unpack(">ii",x)
            if magic!=1995 or natoms<1:raise ValueError((identifier,name,magic,natoms))
            atoms.append({"file":Path(name).name,"n_atoms":natoms,"xtc_compressed_bytes":z.getinfo(name).compress_size})
        gro_atoms=[]
        for name in gros:
            with z.open(name) as stream:
                title=stream.readline()
                count=int(stream.readline().strip())
            gro_atoms.append({"file":Path(name).name,"n_atoms":count})
        if len(atoms)!=3:raise ValueError((identifier,"expected 3 XTC replicas",atoms))
        count_values={x["n_atoms"] for x in atoms}
        if len(count_values)!=1:raise ValueError((identifier,"inconsistent replica atom counts",atoms))
        n=next(iter(count_values))
        if any(g["n_atoms"]!=n for g in gro_atoms):
            print("WARNING: GRO numbers differ from XTC numbers",gro_atoms,atoms,flush=True)
        # Confirm analysis converted replica count from previous logs: 1001 stored frames each.
        frame_count=1001
        af=n * frame_count * len(atoms)
        return {"input_xtc_atoms_per_frame":n,"replicas":len(atoms),"frames_per_replica":frame_count,
                "input_xtc_atom_frames":af,
                "xtc_headers":atoms,"gro_headers":gro_atoms,"tpr_files":[Path(t).name for t in tprs],
                "archive_bytes":path.stat().st_size,
                "metadata":metadata}
def main():
    if not BUNDLE.exists():raise FileNotFoundError(BUNDLE)
    data={}
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        with zipfile.ZipFile(BUNDLE) as bundle:
            print("original bundle members",bundle.namelist(),flush=True)
            for ident in IDS:
                print("INSPECTING",ident,flush=True)
                mt=None
                try:
                    req=Request(f"{BASE}/metadata/{ident}",headers={"Accept":"application/json","User-Agent":"MiniTopol-AF-audit/0.2"})
                    with urlopen(req,timeout=30) as resp:
                        mt=json.load(resp)
                    print("metadata keys",ident,list(mt) if isinstance(mt,dict) else type(mt).__name__,flush=True)
                except Exception as e:
                    mt={"error":repr(e)}
                archive=d/f"{ident}_analysis.zip"
                if ident in IDS[:6]:
                    n=f"{ident}_analysis.zip"
                    if n not in bundle.namelist():
                        raise KeyError("Not in original six release: "+n)
                    with bundle.open(n) as src,archive.open("wb") as dst:
                        shutil.copyfileobj(src,dst,1024*1024)
                else:
                    size=get(f"{BASE}/analysis/{ident}",archive)
                    print("downloaded",ident,size,flush=True)
                data[ident]=read_archive(archive,ident,mt)
                print("CALCULATED",ident,data[ident]["input_xtc_atoms_per_frame"],data[ident]["input_xtc_atom_frames"],flush=True)
                archive.unlink()
    totals={
       "9_training_input_analysis_xtc_AF":sum(data[p]["input_xtc_atom_frames"] for p in TRAIN),
       "11_all_including_two_tests_input_analysis_xtc_AF":sum(data[p]["input_xtc_atom_frames"] for p in IDS),
       "9_training_stored_frames":len(TRAIN)*3*1001,
       "11_all_stored_frames":len(IDS)*3*1001,
       "4_original_training_input_analysis_xtc_AF":sum(data[p]["input_xtc_atom_frames"] for p in TRAIN[:4]),
       "6_original_input_analysis_xtc_AF":sum(data[p]["input_xtc_atom_frames"] for p in IDS[:6]),
       "6_original_A_AF":(1019+1112+1605+1487+1680+674)*3*1001
    }
    out={"provenance":"XTC magic=1995 and n_atoms in uncompressed first 8 bytes of original ATLAS analysis archive XTC; three replicas per protein, 1001 frames from MiniTopol A manifests",
         "note":"analysis source XTC AF is before MiniTopol conversion but may exclude solvent already; original fully solvated ATLAS total XTC is separate.",
         "data":data,"totals":totals}
    (OUT/"AF_exact_xtc_headers_analysis.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print("TOTALS",json.dumps(totals,ensure_ascii=False),flush=True)
if __name__=="__main__":
    main()

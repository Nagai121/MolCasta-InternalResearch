"""Run the three-component MolCasta pilot on an indexed MiniTopol structure."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

OUT = Path("runs/t2i-components")
MODEL = Path("runs/rod-md-budget-extension/M09.pt")
RECIPE = Path("runs/hb_single_structure/selections/T1I2007/ap_recipe.json")
TIMES = (2,5,10,15,20)
FIELDS = (("amber", 4, 25, ("amber14-all.xml", "implicit/obc2.xml")),
          ("charmm", 2, 60, ("charmm36_2024.xml", "implicit/gbn2.xml")))


def save(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def structure(name, replica, origin):
    from . import rod_scratch50 as rod

    reg = rod.registry(rod.ROOT, name)
    tid = rod.trajectory(name, replica)
    atoms = reg.atoms(tid)
    _, _, context, types = rod.topology(atoms.to_pydict())
    block = next(reg.blocks(tid, start=origin, stop=origin+1))
    return block.positions[0], rod.cell(block.box[0]), context, types, atoms.to_pydict()


def dynamics(name, replica, origin, xyz, box, atoms):
    from . import ga_native240, ga_openmm_pilot

    config = dict(protein=name, replica=replica, origin=origin, times_ps=TIMES,
                  fields=FIELDS, branches=2, platform="OpenCL")
    digest = sha256(json.dumps([config, atoms], sort_keys=True, default=str).encode())
    for value in (xyz, box):
        digest.update(np.ascontiguousarray(value).tobytes())
    for module in (ga_native240, ga_openmm_pilot):
        digest.update(Path(module.__file__).read_bytes())
    key = digest.hexdigest()
    directory = OUT/"coordinates"/key
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory/"response.npz"
    if artifact.is_file():
        return artifact, True
    empty = np.empty((0, 8), np.float32)
    source = dict(protein=name, replica=replica, pair=empty, origin=np.array([origin]), ends=np.array([0]), y=np.empty(0))
    def source_rows(names):
        return [source], {"combined":np.empty((0,0))}, np.empty(0)
    generated = []
    for field, step, minimize, force_files in FIELDS:
        folder = directory/field
        folder.mkdir(exist_ok=True)
        ga_native240.simulate((name,),1,replica,destination=folder,samples=TIMES,branches=2,step_fs=step,
                             minimize_iterations=minimize,setup_fn=partial(ga_openmm_pilot.build,force_files=force_files),
                             parts_fn=source_rows,coordinate_cache=True)
        cache_name = name if replica==1 else f"{name}-R{replica}"
        with np.load(folder/f"{cache_name}-{origin}.npz") as data:
            np.testing.assert_allclose(xyz,data["origin_xyz"],atol=.002,rtol=0)
            generated.append(data["generated_xyz"])
    values=np.asarray(generated)
    if values.shape!=(len(FIELDS),2,len(TIMES),len(xyz),3) or not np.isfinite(values).all():
        raise ValueError("Generated coordinate array is invalid")
    save(artifact,xyz=values,atom_id=np.arange(len(xyz)),origin_xyz=xyz,origin_box=box,
         times_ps=TIMES,metadata=json.dumps(config))
    return artifact, False


def frozen(name, replica, origin, pair):
    from . import frontends

    parts=frontends.load((name,), frontends.STRIDE, geometry=True)
    for part in parts:
        frontends.prepare(part,frontends.STRIDE)
    _,prob=frontends.replay(parts,json.loads(RECIPE.read_bytes()))
    row,p=next((part,p) for part,p in zip(parts,prob) if part["replica"]==replica)
    mask=row["origin"]==origin
    np.testing.assert_array_equal(pair,row["pair"][mask])
    return p[mask]


def candidates(name, replica, origin, snapshot, cutoff):
    from . import rod_scratch50 as rod

    xyz,box,context,types,_=snapshot
    reference,_,_,_,full_counts=rod.expand(xyz,box,context,types,6.)
    base=frozen(name,replica,origin,reference)
    if cutoff==6.:
        return reference,base,full_counts
    pair,_,_,_,counts=rod.expand(xyz,box,context,types,cutoff)
    keep=reference[:,2]<=cutoff
    np.testing.assert_array_equal(pair,reference[keep])
    return pair,base[keep],counts


def probability(snapshot, response_path, candidate_data, cutoff):
    xyz,box,_,_,_=snapshot
    pair,base,counts=candidate_data
    with np.load(response_path) as response:
        np.testing.assert_array_equal(xyz,response["origin_xyz"])
        np.testing.assert_array_equal(box,response["origin_box"])
        np.testing.assert_array_equal(response["atom_id"],np.arange(len(xyz)))
        coords=response["xyz"]
    p=readout(pair,base,coords) if len(pair) else np.empty(0,np.float32)
    key=sha256(json.dumps([str(response_path),cutoff,sha256(MODEL.read_bytes()).hexdigest(),
                           sha256(RECIPE.read_bytes()).hexdigest(),sha256(Path(__file__).read_bytes()).hexdigest()]).encode()).hexdigest()
    path=OUT/"predictions"/f"{key}.npz"
    path.parent.mkdir(exist_ok=True)
    save(path,pair=pair,probability=p,frozen_probability=base,horizon_ps=1000,
         event="hb_formation_distance",cutoff_angstrom=cutoff,response=str(response_path),
         rod_counts=json.dumps(counts))
    return path


def readout(pair, base, coords):
    import torch

    from .rod_anchored60 import anchor, layer
    from .rod_md_budget import encode
    from .rod_scratch240 import tensor

    off=anchor(base)
    left,right=pair[:,:2].astype(np.intp).T
    # OpenMM's implicit-solvent trajectories have no periodic box.
    delta=np.linalg.norm(coords[...,right,:]-coords[...,left,:], axis=-1)-pair[:,2]
    design=np.c_[off,encode(pair,delta)]
    state=torch.load(MODEL,map_location="cpu",weights_only=False)
    net=layer(design.shape[1],2).eval()
    net.load_state_dict(state["state"])
    a=tensor(((design-state["center"])/state["scale"]).clip(-10,10))
    with torch.inference_mode():
        return (tensor(off)+1.5*net(a).flatten().tanh()).sigmoid().numpy()


def calibration(source, output, intercept=0., slope=1.):
    if not np.isfinite([intercept,slope]).all() or slope<=0:
        raise ValueError("Calibration requires a finite intercept and positive slope")
    if source.resolve()==output.resolve():
        raise ValueError("Calibration output must differ from its input")
    with np.load(source) as z:
        values={k:z[k] for k in z.files}
    p=values["probability"]
    if intercept==0 and slope==1:
        q=p.copy()
    else:
        clipped=p.clip(1e-6,1-1e-6)
        logit=np.log(clipped)-np.log1p(-clipped)
        q=np.exp(-np.logaddexp(0,-(intercept+slope*logit)))
    save(output,**values,calibrated_probability=q,calibration_intercept=intercept,calibration_slope=slope)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    run=modes.add_parser("run")
    run.add_argument("protein")
    run.add_argument("--replica",type=int,default=1)
    run.add_argument("--origin",type=int,default=49)
    run.add_argument("--cutoff",type=float,default=6.)
    calibrate=modes.add_parser("calibrate")
    calibrate.add_argument("input",type=Path)
    calibrate.add_argument("output",type=Path)
    calibrate.add_argument("--intercept",type=float,default=0.)
    calibrate.add_argument("--slope",type=float,default=1.)
    args=parser.parse_args()
    if args.mode=="calibrate":
        calibration(args.input,args.output,args.intercept,args.slope)
        return
    if not 3.5<args.cutoff<=6.:
        parser.error("The frozen pilot supports cutoffs greater than 3.5 and at most 6 Å")
    import torch

    torch.set_num_threads(3)
    start=perf_counter()
    s=structure(args.protein,args.replica,args.origin)
    with ThreadPoolExecutor(max_workers=1) as pool:
        candidate_job=pool.submit(candidates,args.protein,args.replica,args.origin,s,args.cutoff)
        response,hit=dynamics(args.protein,args.replica,args.origin,s[0],s[1],s[4])
        candidate_data=candidate_job.result()
    raw=probability(s,response,candidate_data,args.cutoff)
    calibrated=raw.with_name(f"{raw.stem}-calibrated.npz")
    calibration(raw,calibrated)
    print(json.dumps(dict(response=str(response),cache_hit=hit,raw=str(raw),calibrated=str(calibrated),
                          seconds=perf_counter()-start)),flush=True)


if __name__=="__main__":
    main()

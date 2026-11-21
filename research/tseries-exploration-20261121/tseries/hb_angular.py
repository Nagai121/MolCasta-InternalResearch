"""Test angular history and auxiliary distance targets for hydrogen bonds."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .compare_hb_review import summarize
from .data import REPLICAS, TEST, TRAIN, VALIDATION, cell, registry, topology, trajectory
from .features import _mic
from .hb_history import OUT, ROOT, predict, prepare, score
from .search_events import EXTRA_TRAINING, dump, fit


def angular_features(positions, boxes, origin, pairs, donor_anchor, acceptor_anchor):
    a, b = pairs[:, :2].astype(np.int64).T
    ac = []
    dc = []
    proximity = []
    for delta in (1, 3, 5, 10, 20, 49):
        frame = origin-delta
        x, box = positions[frame], boxes[frame]
        ab = _mic(x[b]-x[a], box)
        av = _mic(x[acceptor_anchor[b]]-x[b], box)
        dv = _mic(x[donor_anchor[a]]-x[a], box)
        dist = np.linalg.norm(ab, axis=1)
        ac.append(-np.einsum("ij,ij->i", av, ab)/np.maximum(1e-7, np.linalg.norm(av, axis=1)*dist))
        dc.append(np.einsum("ij,ij->i", dv, ab)/np.maximum(1e-7, np.linalg.norm(dv, axis=1)*dist))
        proximity.append(np.exp(-np.maximum(dist-3.5, 0)))
    ac, dc, proximity = map(np.asarray, (ac, dc, proximity))
    product = ac*dc
    return np.column_stack((ac.mean(0), dc.mean(0), ac.std(0), dc.std(0), product.mean(0),
                            (product*proximity).mean(0), ac[0], dc[0])).astype(np.float32)


def augmented(protein, replica, stride, training):
    original = prepare(protein, replica, stride)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = original.with_name(f"angles-{original.stem}-{version}-{training}.npz")
    if path.exists():
        return original, path
    reg = registry(ROOT, protein)
    tid = trajectory(protein, replica)
    context = topology(reg.atoms(tid).to_pydict())[2]
    blocks = list(reg.blocks(tid))
    positions = np.concatenate([b.positions for b in blocks])
    boxes = [cell(box) for block in blocks for box in block.box]
    times = np.concatenate([b.time for b in blocks])
    da = np.full(positions.shape[1], -1, dtype=np.int32)
    aa = da.copy()
    da[context[5]] = context[8]
    aa[context[9]] = context[12]
    with np.load(original) as source:
        pairs, ends, y = (source[k] for k in ("pair", "ends", "y"))
    assert len(ends) == len(range(49, len(times)-10, stride))
    angles, labels = [], []
    for i, end in enumerate(ends):
        t = 49+i*stride
        rows = slice(0 if i==0 else ends[i-1], end)
        subset = pairs[rows]
        angles.append(angular_features(positions, boxes, t, subset, da, aa))
        if training:
            a, b = subset[:, :2].astype(np.int64).T
            d = np.linalg.norm(_mic(positions[t+10,b]-positions[t+10,a], boxes[t+10]), axis=1)
            assert np.array_equal(d <= 3.5, y[rows])
            labels.append(d)
    columns = {"angles":np.concatenate(angles)}
    if training:
        columns["future_distance"] = np.concatenate(labels)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            np.savez(tmp, **columns)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return original, path


def load(proteins, stride, training=False):
    items = [(name, replica) for name in proteins for replica in REPLICAS]
    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(lambda item:augmented(*item, stride, training), items))
    rows = []
    for (protein,_), (original, path) in zip(items, paths):
        with np.load(original) as a, np.load(path) as b:
            rows.append(dict(**{k:a[k] for k in a.files}, **{k:b[k] for k in b.files},
                             protein=protein, threshold=3.5))
    return rows


def main():
    folder = OUT / "angular"
    folder.mkdir(parents=True, exist_ok=True)
    train = load(TRAIN, 25, True) + load(EXTRA_TRAINING, 50, True)
    valid = load(VALIDATION, 100)
    configurations = tuple((kind, width, rep, inherit, depth, 1.0)
       for kind, width, rep, inherit, depth in (
         ("xgb",118,"hb-dynamics",True,3), ("xgb",118,"hb-angular",True,3),
         ("xgb",118,"hb-angular",False,4), ("xgb",166,"hb-angular",True,5),
         ("xgb-soft-local",118,"hb-dynamics",True,3),
         ("xgb-soft-local",118,"hb-angular",True,3),
         ("xgb-soft-local",166,"hb-angular",True,5),
         ("xgb-soft-wide-local",118,"hb-angular",True,5),
         ("xgb-soft-tune-0.15-0.15-400-local",118,"hb-angular",False,4),
         ("xgb-soft-tune-0.25-0.4-400-local",118,"hb-angular",True,4),
       ))
    log = {}
    for i, config in enumerate(configurations, 501):
        name = f"T1I{i}"
        record = dict(config=config, fit=fit(name, folder, train, config))
        result = score(valid, predict(valid, folder, record))
        record["validation"] = result
        log[name] = record
        dump(folder/"validation.json", log)
        print(name,result["candidate"]["auprc"],result["screens"][0]["reduction"],
              result["passes_accuracy"],flush=True)
    winner = max(log, key=lambda k:(log[k]["validation"]["passes_accuracy"],
                                    log[k]["validation"]["screens"][0]["reduction"]))
    record = log[winner]
    dump(folder/"selection.json", dict(name=winner, **record))
    history = load(("1mix_A",),25)
    p = predict(history, folder, record)
    comparison = score([dict(q, old=q["trial38"]) for q in history],p)
    workload = summarize(np.concatenate([q["y"] for q in history]),
                         np.concatenate([q["trial38"] for q in history]),np.concatenate(p))
    dump(folder/"historical.json",dict(name=winner,metrics=comparison,trial38=workload))
    qualifies = record["validation"]["passes_accuracy"] and record["validation"]["screens"][0]["passes_work"]
    if qualifies and not any(OUT.glob("*/final.json")):
        test = load(TEST, 100)
        dump(folder/"final.json",score(test,predict(test,folder,record)))


if __name__ == "__main__":
    main()

"""Score T3M and the official ESMDynamic output on identical residue pairs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, log_loss, roc_auc_score

MEAN_NS = (3.1622776602, 31.622776602, 173.205080757, 600.)


def metrics(y, p):
    if len(y) == 0:
        return {"n": 0}
    classes = len(np.unique(y))
    ece = sum(abs(p[m].mean()-y[m].mean())*m.mean()
              for b in range(10) if (m := np.minimum((p*10).astype(int), 9)==b).any())
    return {"n":len(y),"positives":int(y.sum()),
            "auprc":float(average_precision_score(y,p)) if classes==2 else None,
            "auroc":float(roc_auc_score(y,p)) if classes==2 else None,
            "brier":float(np.mean((p-y)**2)),
            "log_loss":float(log_loss(y,p,labels=[0,1])),"ece_10":float(ece)}


def candidates(esm, pairs, times, is_form):
    i,j=pairs.T
    occupancy=np.asarray(esm["frequency_pred"][0], dtype=float)
    kinetics=np.stack([esm["kinetic_prob"][0][name] for name in ("on", "off")]).astype(float)
    if kinetics.shape != (2,*occupancy.shape,6):
        raise ValueError(f"Unexpected kinetics shape {kinetics.shape}")
    pi=(occupancy[i,j]+occupancy[j,i])/2
    if np.any((pi<0)|(pi>1)) or not np.isfinite(pi).all():
        raise ValueError("Invalid occupancy")
    rates=(kinetics[:,i,j]+kinetics[:,j,i])/2
    if not np.allclose(rates.sum(-1),1,atol=2e-3) or np.any(rates<0):
        raise ValueError("Kinetics must be a categorical distribution")
    dynamic=np.asarray(esm["dynamic_prob"][0], dtype=float)
    p_dynamic=(dynamic[i,j]+dynamic[j,i])/2
    result={
        "occupancy_only": np.broadcast_to((pi if is_form else 1-pi)[:,None],(len(pi),len(times))),
        "dynamic_head_time_agnostic": np.broadcast_to(p_dynamic[:,None],(len(pi),len(times))),
    }
    for tail in (300.,600.,1200.):
        durations=np.array([MEAN_NS[0],MEAN_NS[1],MEAN_NS[2],tail])
        # Finite classes use exponential dwell distributions. The endpoint
        # classes approximate always-in-state with zero exit hazard and
        # never-in-state with a 1/ns exit hazard. These are bridge assumptions.
        lam=rates[:,:,5] + rates[:,:,1:5] @ (1/durations)
        k_off,k_on=lam
        total=k_on+k_off
        decay=-np.expm1(-total[:,None]*times)
        with np.errstate(divide="ignore",invalid="ignore"):
            pi_kin=np.divide(k_on if is_form else k_off,total,out=np.zeros_like(total),where=total>0)
        result[f"kinetic_ctmc_tail{int(tail)}"]=pi_kin[:,None]*decay
        result[f"occupancy_ctmc_tail{int(tail)}"]=(pi if is_form else 1-pi)[:,None]*decay
        if tail == 600:
            # Integrate over independent categorical dwell-head posteriors.
            # This contrasts averaging transition rates before applying the
            # nonlinear Markov propagator with averaging probabilities after it.
            class_rates=np.r_[0.,1/durations,1.]
            off=class_rates[:,None]
            on=class_rates[None,:]
            summed=off+on
            weight=rates[0,:,:,None]*rates[1,:,None,:]
            decay_by_class=-np.expm1(-summed[None,:,:,None]*times)
            mean_decay=(weight[...,None]*decay_by_class).sum((1,2))
            result["occupancy_mixture_ctmc_tail600"]=(pi if is_form else 1-pi)[:,None]*mean_decay
    return result


def study(folder, esm):
    with np.load(folder/"truth.npz") as truth, np.load(folder/"molcasta.npz") as mol:
        lookup={tuple(p):k for k,p in enumerate(truth["pairs"])}
        times=truth["times_ns"]
        model_times=mol["horizons_ns"]
        m_index=np.searchsorted(model_times,np.minimum(times,90))
        np.testing.assert_array_equal(model_times[m_index],np.minimum(times,90))
        out, raw, coverage = {}, {}, {}
        for arm in ("ct_form","ct_diss"):
            form=arm=="ct_form"
            this_pairs=np.sort(mol[arm+"_pair"],axis=1)
            selected_idx=np.array([lookup[tuple(pair)] for pair in this_pairs])
            heavy=truth["heavy_distance"][selected_idx]<=4.5
            native=truth["ca_distance"][selected_idx]<8
            prob=mol[arm+"_probs"][:,m_index]
            heavy_origin=np.logical_not(heavy[:,0]) if form else heavy[:,0]
            native_origin=np.logical_not(native[:,0]) if form else native[:,0]
            joint=heavy_origin & native_origin
            if not heavy_origin.all():
                raise ValueError("Common origin disagrees with native T3M candidate eligibility")
            out[arm]={}
            coverage[arm]={"provided":len(this_pairs),"agreeing_origin":int(joint.sum())}
            if esm is not None:
                esm_native=candidates(esm,this_pairs,times,form)
            else:
                esm_native={}
            for definition,mask,contact in (("heavy_4.5_t3m_unilateral",heavy_origin,heavy),
                    ("heavy_4.5_common",joint,heavy),("ca_8_common",joint,native)):
                results={}
                for col,t in enumerate(times):
                    y=contact[mask,col+1] if form else ~contact[mask,col+1]
                    methods={"t3m":prob[mask,col]}
                    if not definition.endswith("unilateral"):
                        methods.update({key:value[mask,col] for key,value in esm_native.items()})
                    results[int(t)]={name:metrics(y,p) for name,p in methods.items()}
                    for name,p in methods.items():
                        prefix=f"{arm}/{definition}/{t}/{name}"
                        raw[prefix]=p
                    raw[f"{arm}/{definition}/{t}/truth"]=y
                out[arm][definition]=results
            # Approximate the event "a different observed state at least once"
            # using the union of six snapshot probabilities under independence.
            dynamic_t3m=1-np.prod(1-mol[arm+"_probs"],axis=1)
            dynamic_truth=truth["dynamic"][selected_idx]
            native_proxy={"t3m_independent_six_snapshot_surrogate": metrics(dynamic_truth[joint],dynamic_t3m[joint])}
            if joint.any() and len(np.unique(dynamic_truth[joint])) == 2:
                native_proxy["t3m_surrogate_balanced_accuracy_at_0_5"]=float(
                    balanced_accuracy_score(dynamic_truth[joint],dynamic_t3m[joint]>.5))
            if esm is not None:
                i,j=this_pairs.T
                dynamic_map=np.asarray(esm["dynamic_prob"][0])
                p_es=(dynamic_map[i,j]+dynamic_map[j,i])/2
                native_proxy["esmdynamic_native"]=metrics(dynamic_truth[joint],p_es[joint])
                if joint.any():
                    occ_map=np.asarray(esm["frequency_pred"][0])
                    occ=(occ_map[i,j]+occ_map[j,i])/2
                    native_proxy["esmdynamic_occupancy_rmse"]=float(
                        np.sqrt(np.mean((occ[joint]-truth["occupancy"][selected_idx][joint])**2)))
                if joint.any() and len(np.unique(dynamic_truth[joint])) == 2:
                    native_proxy["esmdynamic_balanced_accuracy_at_0_5"]=float(
                        balanced_accuracy_score(dynamic_truth[joint],p_es[joint]>.5))
            out[arm]["paper_dynamic_label_on_common_candidates"]=native_proxy
        return {"coverage":coverage,"scores":out},raw


def clustered_ap_delta(raw_by_sequence, seed=887):
    # One bootstrap unit per sequence. Replicas of a sequence are pooled.
    by_key=defaultdict(list)
    for entries in raw_by_sequence.values():
        records=defaultdict(list)
        for r in entries:
            keys=(name.removesuffix("/t3m") for name in r if name.endswith("/t3m"))
            for key in keys:
                es=key+"/occupancy_ctmc_tail600"
                if es in r:
                    records[key].append((r[key+"/truth"],r[key+"/t3m"],r[es]))
        for key, rows in records.items():
            by_key[key].append(tuple(np.concatenate(x) for x in zip(*rows)))
    result={}
    rng=np.random.default_rng(seed)
    for key,blocks in by_key.items():
        if len(blocks)<5:
            result[key]={"status":"too few distinct sequences","n_sequences":len(blocks)}
            continue
        def delta(ix):
            y,a,b=(np.concatenate(v) for v in zip(*(blocks[j] for j in ix)))
            if len(np.unique(y))!=2:
                return np.nan
            return average_precision_score(y,a)-average_precision_score(y,b)
        observed=delta(range(len(blocks)))
        draws=[delta(ix) for ix in rng.integers(len(blocks),size=(2000,len(blocks)))]
        result[key]={"n_sequences":len(blocks),"t3m_minus_esm_auprc":float(observed),
                     "percentile_95":np.nanquantile(draws,[.025,.975]).tolist()}
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("cases",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--esm",type=Path,help="Official ESMDynamic output directory")
    cli.add_argument("--include",nargs="+")
    cli.add_argument("--skip-pooled-bootstrap",action="store_true")
    args=cli.parse_args()
    summaries={}
    clustered=defaultdict(list)
    for folder in sorted(args.cases.iterdir()):
        if args.include is not None and folder.name not in args.include:
            continue
        if not (folder/"molcasta.npz").is_file():
            continue
        baseline=None
        if args.esm is not None:
            import torch
            baseline=torch.load(args.esm/folder.name/(folder.name+"_all_outputs.pt"),
                                map_location="cpu",weights_only=False)
        seq=json.loads((folder/"source.json").read_text())["sequence"]
        if baseline is not None and baseline["sequence"] != seq:
            raise ValueError(f"ESMDynamic sequence mismatch for {folder.name}")
        summaries[folder.name], raw=study(folder,baseline)
        clustered[seq].append(raw)
        np.savez_compressed(folder/"scored_rows.npz",**raw)
    if not summaries:
        raise ValueError("No real T3M inference artifacts")
    outcome={"status":"paired" if args.esm is not None else "T3M only",
             "cases":summaries,"sequence_clustered_ap":None if args.skip_pooled_bootstrap else clustered_ap_delta(clustered)}
    args.out.write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

"""Portable NumPy inference for the detached history and time-relationship prototype."""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent / "autonomous_30m" / "component_model.json"


def sigmoid(x):
    return np.exp(-np.logaddexp(0,-np.asarray(x)))


def columns(score, d0, history, time, lookback, mode):
    log_time = np.log(np.minimum(time, 90)) / np.log(90)
    log_time = np.broadcast_to(log_time, d0.shape)
    score = score.clip(1e-6,1-1e-6)
    lp = np.log(score)-np.log1p(-score)
    parts = [lp,d0,log_time,lp*log_time]
    if lookback:
        series = history[:, -1-lookback:]
        offset = series-d0[:,None]
        change = series[:,1:]-series[:,:-1]
        average = offset.mean(1)
        parts.extend((average, offset.std(1),(series<=3.5).mean(1),offset.min(1),
                      series[:,0]-d0, average*log_time))
        if mode == "extended":
            parts.extend((offset.max(1),np.abs(change).mean(1),(change>0).mean(1),
                          (series<=4.5).mean(1),np.minimum(0,change).mean(1),
                          average*lp))
    return np.column_stack(parts)


def marginal(score, distance, times, model, history=None):
    score=np.asarray(score,dtype=float)
    distance=np.asarray(distance,dtype=float)
    times=np.asarray(times,dtype=float)
    if score.ndim!=1 or score.shape!=distance.shape or not len(score):
        raise ValueError("Expected a probability and origin distance per candidate")
    if (not np.isfinite(score).all() or (score<0).any() or (score>1).any()
            or not np.isfinite(distance).all() or (distance<=0).any()):
        raise ValueError("Invalid probabilities or distances")
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(times<1):
        raise ValueError("Expected finite times in ns, each at least 1 ns")
    window=model["lookback_steps"]
    if window:
        history=np.asarray(history,dtype=float)
        if history.shape != (len(score),11) or not np.isfinite(history).all() or (history<=0).any():
            raise ValueError("Expected 11 distance samples at 100 ps spacing including the origin")
        if not np.allclose(history[:,-1],distance,atol=1e-4,rtol=0):
            raise ValueError("Last history distance does not match the origin")
    # Each time-dependent feature is affine in log(min(t, 90)).
    # Compute the pair descriptor once per endpoint of that scale.
    first = columns(score, distance, history, 1, window, model["summary"])
    last = columns(score, distance, history, 90, window, model["summary"])
    weights = np.asarray(model["coef"]) / np.asarray(model["scale"])
    initial = (first - np.asarray(model["mean"])) @ weights + model["intercept"]
    slope = (last - first) @ weights
    time = np.log(np.minimum(times, 90)) / np.log(90)
    return sigmoid(initial[:, None] + slope[:, None] * time)


def pair_states(earlier, later, gap_ns, coupling):
    a,b=np.broadcast_arrays(earlier,later)
    gap=np.asarray(gap_ns,dtype=float)
    w0,w1,tau=coupling
    if (np.any(gap<=0) or not np.isfinite(gap).all()
            or not (w0>=0 and w1>=0 and w0+w1<=1 and tau>0)):
        raise ValueError("Invalid time gap or coupling parameters")
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and np.all((a>=0)&(a<=1)) and np.all((b>=0)&(b<=1))):
        raise ValueError("Invalid marginal probability")
    independent=a*b
    strength=w0+w1*np.exp(-gap/tau)
    p11=independent+strength*(np.minimum(a,b)-independent)
    return np.stack((1-a-b+p11,b-p11,a-p11,p11),axis=-1).clip(0,1)


def sequence_probability(p, y, times, parameters):
    """Score an entire query sequence, integrating over possible latent resets."""
    p=np.asarray(p,dtype=float)
    y=np.asarray(y)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Expected binary observed states")
    y=y.astype(bool,copy=False)
    times=np.asarray(times,dtype=float)
    if p.ndim!=2 or p.shape!=y.shape or times.ndim!=1 or p.shape[1]!=len(times) or not len(times):
        raise ValueError("Expected aligned probability and state sequences")
    if (not np.isfinite(p).all() or (p<0).any() or (p>1).any()
            or not np.isfinite(times).all() or (np.diff(times)<=0).any()):
        raise ValueError("Invalid probability or times")
    fixed,reset,tau=parameters
    if not (fixed>=0 and reset>=0 and fixed+reset<=1 and tau>0):
        raise ValueError("Invalid latent-state mixture")

    def interval(start,end):
        up=np.where(y[:,start:end],p[:,start:end],1).min(axis=1)
        down=np.where(y[:,start:end],0,p[:,start:end]).max(axis=1)
        return np.maximum(0,up-down)

    independent=np.where(y,p,1-p).prod(axis=1)
    persistent=interval(0,len(times))
    total=(1-fixed-reset)*independent+fixed*persistent
    if reset:
        # Each reset partition starts a new, independent uniform variable.
        t=len(times)
        prefix=np.zeros((len(p),t+1))
        prefix[:,0]=1
        for end in range(1,t+1):
            for start in range(end):
                survival=np.exp(-(times[end-1]-times[start])/tau)
                restart=-np.expm1(-(times[start]-times[start-1])/tau) if start else 1
                prefix[:,end]+=prefix[:,start]*restart*survival*interval(start,end)
        total += reset*prefix[:,-1]
    return total


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("source",type=Path,help="NPZ with score, d0, and optionally history and states")
    cli.add_argument("output",type=Path)
    cli.add_argument("--times",type=float,nargs="+",required=True)
    cli.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    args=cli.parse_args()
    model=json.loads(args.model.read_text(encoding="utf-8"))
    times=np.asarray(args.times)
    if np.any(np.diff(times)<=0):
        raise ValueError("Requested times must be strictly increasing")
    with np.load(args.source) as z:
        arm="history" if "history" in z.files else "static"
        history=z["history"] if arm=="history" else None
        p=marginal(z["score"],z["d0"],times,model[arm],history)
        extra={k:z[k] for k in ("groups","pairs") if k in z.files}
        coupling=model["coupling"]["parameters"]
        if "states" in z.files:
            extra["p_sequence"]=sequence_probability(p,z["states"],times,coupling)
    j=pair_states(p[:,:-1],p[:,1:],np.diff(times),coupling)
    np.savez_compressed(args.output,p_formed=p,p_states=j,horizons=times,**extra)


if __name__=="__main__":
    main()

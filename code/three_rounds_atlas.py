"""Three actual train/evaluate/improve rounds on the existing ATLAS R8 cache pipeline.
R8 relational feature arm uses geometry/base14, NOT the R8 neural network.
"""
import json,os,time,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"GPT遊び場/ATLAS-実軌道-2026-11-19"))
import r8_gap_protein_diversity_ablation as dataset
OUT=Path("output");OUT.mkdir(exist_ok=True)
TRIAL38=dict(max_iter=1500,learning_rate=.02,max_leaf_nodes=127,min_samples_leaf=60,l2_regularization=0,random_state=0)
def evalm(y,p):
 p=np.clip(p,1e-12,1-1e-12)
 return dict(auc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])))
def train_predict(data,test,kind,seed=0):
 x=[];y=[]
 for protein,d in data.items():
  if protein==test:continue
  n=len(d["y"]);idx=np.arange(n) if n<=40000 else np.random.default_rng(seed).choice(n,40000,replace=False)
  x.append(dataset.matrix(d,kind)[idx]);y.append(d["y"][idx])
 model=HistGradientBoostingClassifier(**{**TRIAL38,"random_state":seed})
 model.fit(np.concatenate(x),np.concatenate(y))
 return model.predict_proba(dataset.matrix(data[test],kind))[:,1]
def main():
 data={p:dataset.load(p) for p in dataset.PROTEINS}
 records=[];choices=[]
 # Round 1: reproduce trial-38-style GBM with existing reconstructed ATLAS cache.
 # Round 2: add relation-only specialist and fixed-weight fusion.
 # Round 3: select fusion on held-out 2qt4_A and confirm on untouched 1mix_A.
 for round_id in (1,2,3):
  print("ROUND_START",round_id,flush=True)
  if round_id==1:arms=[("trial38", "base_plus_rich",0)]
  elif round_id==2:arms=[("trial38", "base_plus_rich",0),("relation", "base14",0)]
  else:arms=[("trial38", "base_plus_rich",1),("relation", "base14",1)]
  predictions={}
  for test in ("2qt4_A","1mix_A"):
   predictions[test]={name:train_predict(data,test,kind,seed) for name,kind,seed in arms}
  weights=[0.] if round_id==1 else ([0.,.25,.5,.75,1.] if round_id==2 else [0.,.1,.2,.35,.5,.75,1.])
  # Selection uses 2qt4_A only; 1mix_A is never used to pick a weight.
  scored=[]
  for w in weights:
   v=predictions["2qt4_A"]["trial38"]
   if "relation" in predictions["2qt4_A"]:v=(1-w)*v+w*predictions["2qt4_A"]["relation"]
   scored.append((evalm(data["2qt4_A"]["y"],v)["auc"],w))
  chosen=max(scored)[1]
  for test in ("2qt4_A","1mix_A"):
   p=predictions[test]["trial38"]
   if "relation" in predictions[test]:p=(1-chosen)*p+chosen*predictions[test]["relation"]
   records.append(dict(round=round_id,test=test,weight=chosen,**evalm(data[test]["y"],p)))
  (OUT/"three_rounds.json").write_text(json.dumps(dict(records=records,selection="2qt4_A only",test="1mix_A",warning="Relation arm is base14 GBM, not full R8 neural ROD; trial38 trained on reconstructed ATLAS subset, not original exact caches."),indent=2))
  print("ROUND_DONE",round_id,records[-2:],flush=True)
if __name__=="__main__":main()

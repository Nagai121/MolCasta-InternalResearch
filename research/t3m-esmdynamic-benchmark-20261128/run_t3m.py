"""Execute the released T3M predictor with independent stage-wall timers."""
import json
import os
import sys
import time
from pathlib import Path

TOP = Path(__file__).resolve().parent.parent
candidate = TOP/"T3M_v1_6phen"
if not candidate.is_dir():
    candidate = TOP/"t3m-series-20261127/T3M_v1_6phen"
source = Path(os.environ.get("T3M_SOURCE_DIR",str(candidate)))
sys.path.insert(0,str(source))
import predict_pdb as official


def main():
    elapsed={}
    if os.environ.get("T3M_BENCH_CPU") == "1":
        import openmm
        official.pick_openmm_platform=lambda: openmm.Platform.getPlatformByName("CPU")

    def monitor(function,label):
        def run(*args,**kwargs):
            if official.torch.cuda.is_available():
                official.torch.cuda.synchronize()
            start=time.perf_counter()
            result=function(*args,**kwargs)
            if official.torch.cuda.is_available():
                official.torch.cuda.synchronize()
            elapsed[label]=time.perf_counter()-start
            return result
        return run
    official.build_single_pdb_record=monitor(official.build_single_pdb_record,"structure_preprocessing_s")
    official.run_dual_probe_6phen_for_record=monitor(official.run_dual_probe_6phen_for_record,"dual_probe_s")
    official.MolCastaT3Mv1.forward_protein=monitor(official.MolCastaT3Mv1.forward_protein,"forward_s")
    if official.torch.cuda.is_available():
        official.torch.cuda.reset_peak_memory_stats()
    elapsed["openmm_platform"]=official.pick_openmm_platform().getName()
    begin=time.perf_counter()
    official.main()
    elapsed["whole_s"]=time.perf_counter()-begin
    elapsed["torch_peak_cuda_bytes"]=official.torch.cuda.max_memory_allocated() if official.torch.cuda.is_available() else None
    print(json.dumps(elapsed),flush=True)


if __name__=="__main__":
    main()

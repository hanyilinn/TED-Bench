#!/usr/bin/env python3
"""Common validation signal readout for the frozen sleep adaptation arms."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def per_window(clean: np.ndarray, inp: np.ndarray, out: np.ndarray) -> dict[str, np.ndarray]:
    eps = 1e-20
    c = clean[:, 0].astype(np.float64); i = inp[:, 0].astype(np.float64); o = out[:, 0].astype(np.float64)
    cc_num = np.sum((o-o.mean(1,keepdims=True))*(c-c.mean(1,keepdims=True)), axis=1)
    cc_den = np.sqrt(np.sum((o-o.mean(1,keepdims=True))**2,axis=1)*np.sum((c-c.mean(1,keepdims=True))**2,axis=1))+eps
    p = np.mean(c*c, axis=1)
    ein = np.mean((i-c)**2, axis=1); eout = np.mean((o-c)**2, axis=1)
    return {
        "cc": cc_num/cc_den,
        "rrmse": np.sqrt(eout)/np.sqrt(p+eps),
        "snr_in": 10*np.log10((p+eps)/(ein+eps)),
        "snr_out": 10*np.log10((p+eps)/(eout+eps)),
        "snr_improvement": 10*np.log10((ein+eps)/(eout+eps)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--analysis-plan", type=Path, required=True)
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    prov = a.out.with_suffix(a.out.suffix + ".provenance.json")
    if a.out.exists() or prov.exists():
        raise SystemExit("refusing overwrite")
    pbytes=a.protocol.read_bytes(); p=json.loads(pbytes)
    planbytes=a.analysis_plan.read_bytes(); plan=json.loads(planbytes)
    manifest=json.loads((a.corpus_dir/"manifest.json").read_text())
    if manifest["protocol_sha256"] != hashlib.sha256(pbytes).hexdigest():
        raise RuntimeError("protocol mismatch")
    sys.path.insert(0,str(a.project))
    import torch
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    with np.load(a.corpus_dir/"corpus.npz") as z:
        clean=np.asarray(z["X_val"],dtype=np.float32)
        labels=np.asarray(z["y_val"]); rec=np.asarray(z["rec_val"])
        epoch=np.asarray(z["epoch_val"]); offset=np.asarray(z["offset_val"])
    inj=NoiseInjectorV2(sfreq=256,seed=p["seed"]+77,artifact_partition="validation")
    injected=inj.inject_dB(clean,p["noise_type"],snr_db=[0.0],seed=p["seed"]+77)
    noisy=np.asarray(injected["noisy"],dtype=np.float32)
    arms={
        "generic": (False,""),
        "all_target": (True,"sleep_sleepedf78_fold01_shared_domainall_v1"),
        "quality_filtered": (True,"sleep_sleepedf78_fold01_shared_domainquality_v1"),
    }
    rows=[]
    for arm,(ft,task) in arms.items():
        for kind,source in (("identity",clean),("recovery",noisy)):
            out=denoise_overlap_add(source,p["model"],p["noise_type"],task,ft,a.device,
                                    trial_batch_size=128,window_batch=512 if ft else 0)
            metrics=per_window(clean,source,out)
            for j in range(len(clean)):
                rows.append({"arm":arm,"kind":kind,"recording":str(rec[j]),
                             "stage":int(labels[j]),"epoch":int(epoch[j]),"offset":int(offset[j]),
                             **{k:float(v[j]) for k,v in metrics.items()}})
            print(f"[sleep-eval] {arm} {kind} done",flush=True)
            del out
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prov.write_text(json.dumps({
        "protocol_sha256":hashlib.sha256(pbytes).hexdigest(),
        "analysis_plan_sha256":hashlib.sha256(planbytes).hexdigest(),
        "evaluator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "corpus_sha256":manifest["corpus_sha256"],"partition":plan["partition"],
        "artifact_partition":"validation","noise_seed":p["seed"]+77,
        "n_rows":len(rows),"csv_sha256":hashlib.sha256(a.out.read_bytes()).hexdigest()
    },indent=2)+"\n")
    return 0


if __name__ == "__main__": raise SystemExit(main())

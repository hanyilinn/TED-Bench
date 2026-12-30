"""DEAP Phase 2 worker (one subject): 5-denoiser symmetry (adds ResCNN & CT_DCENet), DA training for the two
new denoisers, classical/spatial baselines, and 11-SNR evaluation on the frozen matched-budget FC/NA decoders.

Everything under the legacy repository is read-only. New checkpoints/caches live under --work-dir.
The DA training recipe is copied from benchmark_v1.deap_extension.train (same seeds, optimiser, selection).
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
NEW_SNRS = (-7.0, -6.0, -4.0, -3.0, -2.0, -1.0, 1.0, 2.0)
ALL_SNRS = tuple(sorted(set(CORE_SNRS) | set(NEW_SNRS)))
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
SEEDS = (1104, 1105, 1106)
NEW_NEURAL = ("ResCNN", "CT_DCENet")
ICA_SNRS = CORE_SNRS


def snr_key(noise: str, snr: float) -> str:
    return f"{noise}_{float(snr):.1f}dB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--snrs", nargs="+", type=float, default=list(ALL_SNRS))
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    if is_shard_complete(args.output):
        print(f"skip complete {args.output}", flush=True)
        return

    root = args.legacy_root.resolve()
    exp = paths().cache_root / "deap"
    bv1 = runtime_root()
    for pth in (str(bv1), str(root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import assert_splits, digest_seed, metric, runtime

    from mtb_eeg import ASRDenoiser, BandpassNotchDenoiser, ICAICLabelDenoiser
    from mtb_eeg.metrics.signal import compute_all_signal_metrics

    sub = args.subject
    dr = deap_context()
    p = read(runtime_root() / "deap" / "deap_protocol_extension.json")
    sj = dr["subjects"][str(sub)]
    base, source, device = runtime(dr, args.gpu)  # chdirs into the legacy root
    torch.set_num_threads(2)

    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array
    import denoisers.inference_finetuned as ft

    ft._FINETUNED_DIR = root / "experiments" / "emotion_deap_rescnn_ct_exploratory_20260927" / "checkpoints"
    ft.clear_ft_cache()

    oldcache = exp / "cache" / f"sub{sub:02d}"
    cm = read(oldcache / "manifest.json")
    clean = np.load(oldcache / "clean.npy", allow_pickle=False)
    labels = {e: np.load(oldcache / f"labels_{e}.npy", allow_pickle=False) for e in ("V", "A")}
    previous = read(sj["controls"])
    if sha256_array(clean) != previous["input_hashes"]["clean"]:
        raise ValueError("DEAP clean historical parity failed")

    work = args.work_dir / f"sub{sub:02d}"
    cache = work / "cache"
    ckpt_root = work / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)

    def segments(x):
        return np.asarray(x).reshape(len(x), 28, 15, 512).transpose(0, 2, 1, 3)

    def save_npy(rel: str, arr: np.ndarray) -> None:
        dest = cache / (rel + ".npy")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, np.asarray(arr, dtype=np.float32), allow_pickle=False)
        tmp.replace(dest)

    def has_npy(rel: str) -> bool:
        return (cache / (rel + ".npy")).is_file()

    def load_npy(rel: str, mmap: bool = True):
        return np.load(cache / (rel + ".npy"), mmap_mode="r" if mmap else None, allow_pickle=False)

    if args.output.is_file():
        state = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        state = {
            "schema_version": "mtb-eeg-deap-5model-v1",
            "status": "running",
            "subject": sub,
            "epochs": args.epochs,
            "families": list(args.families),
            "seeds": list(args.seeds),
            "snrs": [float(s) for s in args.snrs],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "parity": {},
            "signal": {},
            "arms": {},
        }

    alphas = {f"{m}|{n}": 1.0 for m in NEW_NEURAL for n in ARTIFACTS}

    def restored(data: np.ndarray, den: str, noise: str) -> np.ndarray:
        wb = 16 if den == "CT_DCENet" else 128
        y = denoise_overlap_add(
            data, den, noise, task_name="final12", use_finetuned=True, device=str(device),
            window_size=512, hop_size=256, trial_batch_size=8, window_batch=wb,
        )
        return data + np.float32(alphas[f"{den}|{noise}"]) * (y - data)

    # ---- Stage A: DA training/validation inputs for the two new denoisers ---------------------
    for part in ("train", "validation"):
        mixed = np.load(oldcache / part / "NA.npy", allow_pickle=False)
        conditions = np.asarray(cm[f"{part}_assignment"]["conditions"])
        for den in NEW_NEURAL:
            rel = f"{part}/DA_{den}"
            if has_npy(rel):
                continue
            out = np.empty_like(mixed)
            for ni, noise in enumerate(ARTIFACTS):
                ids = np.flatnonzero(conditions // 3 == ni)
                out[ids] = restored(mixed[ids], den, noise)
            save_npy(rel, out)
            ft.clear_ft_cache()
            del out
        del mixed

    # ---- Stage B: test/clean arrays for every method -----------------------------------------
    channels = list(base.CHANNELS)
    asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
    first_train = cm["splits"]["V_TS"][0]["train_idx"][0]
    asr.fit_calibration(clean[[first_train]], sfreq=128.0, channel_names=channels)
    bp = BandpassNotchDenoiser()
    ica = ICAICLabelDenoiser(max_iter=200, max_fit_seconds=60.0)
    blind = [("BandpassNotch", bp), ("ASR", asr), ("ICA_ICLabel", ica)]

    if not has_npy("clean"):
        save_npy("clean", clean)
    for name, den in blind:
        rel = f"clean_processed/{name}/all"
        if not has_npy(rel):
            save_npy(rel, den(clean, sfreq=128.0, channel_names=channels, task="emotion"))
    for den in NEW_NEURAL:
        for noise in ARTIFACTS:
            rel = f"clean_processed/{den}/{noise}"
            if not has_npy(rel):
                save_npy(rel, restored(clean, den, noise))
        ft.clear_ft_cache()

    v_raw, lv = base.load_subject(source, "V", sub)
    if not np.array_equal(lv, labels["V"]):
        raise ValueError("DEAP labels changed")
    raw = base.segments_to_continuous(v_raw)
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=base.stable_seed(20260926, "v2_test_injector", sub),
        noise_dir=Path(dr["noise_root"]),
        artifact_partition="test",
        split_seed=1,
        channel_names=channels,
    )
    snrs = [float(s) for s in args.snrs]
    for noise in ARTIFACTS:
        noisy_by_snr: Dict[float, np.ndarray] = {}
        core = [s for s in CORE_SNRS if s in snrs]
        if core:
            inj = injector.inject_dB(raw, noise, snr_db=list(CORE_SNRS), seed=base.stable_seed(20260926, sub, noise))
            for si, s in enumerate(CORE_SNRS):
                if s in snrs:
                    noisy_by_snr[s] = inj["noisy"][si * 40:(si + 1) * 40]
            del inj
        for s in snrs:
            if s in CORE_SNRS:
                continue
            inj = injector.inject_dB(raw, noise, snr_db=[s], seed=base.stable_seed(20260926, sub, noise))
            noisy_by_snr[s] = inj["noisy"]
            del inj
        for s in snrs:
            ck = snr_key(noise, s)
            x = noisy_by_snr[s]
            if s in (-5.0, 0.0):
                if sha256_array(x) != previous["conditions"][ck]["noisy_sha256"]:
                    raise ValueError(f"DEAP noisy hash parity failed {ck}")
                state["parity"][f"noisy_{ck}"] = True
            if not has_npy(f"test/Identity/{ck}"):
                save_npy(f"test/Identity/{ck}", x)
            methods = [(n, d) for n, d in blind if n != "ICA_ICLabel" or s in ICA_SNRS]
            for name, den in methods:
                rel = f"test/{name}/{ck}"
                if not has_npy(rel):
                    z = den(np.asarray(x, dtype=np.float32), sfreq=128.0, channel_names=channels, task="emotion")
                    save_npy(rel, z)
                    state["signal"][f"{name}/{ck}"] = compute_all_signal_metrics(
                        x, z, clean, sfreq=128.0, measurement_domain="deap_continuous_128hz")
            for den in NEW_NEURAL:
                rel = f"test/{den}/{ck}"
                if not has_npy(rel):
                    z = restored(np.asarray(x, dtype=np.float32), den, noise)
                    save_npy(rel, z)
                    state["signal"][f"{den}/{ck}"] = compute_all_signal_metrics(
                        x, z, clean, sfreq=128.0, measurement_domain="deap_continuous_128hz")
            state["signal"].setdefault(f"Identity/{ck}", compute_all_signal_metrics(
                x, x, clean, sfreq=128.0, measurement_domain="deap_continuous_128hz"))
        ft.clear_ft_cache()
        atomic_write_json(args.output, state)
        print(f"[DEAP sub{sub:02d}] cached {noise}", flush=True)

    def all_keys(method_filter=None) -> List[str]:
        keys = ["clean"]
        for f in sorted((cache / "clean_processed").rglob("*.npy")):
            keys.append(str(f.relative_to(cache))[:-4])
        for f in sorted((cache / "test").rglob("*.npy")):
            keys.append(str(f.relative_to(cache))[:-4])
        if method_filter is not None:
            keys = [k for k in keys if k == "clean" or method_filter(k)]
        return keys

    # ---- Stage C: batched single-pass FC / NA evaluation & DA train+eval -------------------------
    def train_arm(family: str, seed_id: int, arm: str, out_dir: Path, tx: np.ndarray, vx: np.ndarray) -> None:
        ep, short = family.split("_")
        decoder = {"TS": "TSception", "DC": "DeepConvNet"}[short]
        folds = cm["splits"][family]
        assert_splits(folds)
        lab = labels[ep]
        out_dir.mkdir(parents=True, exist_ok=True)
        for fold, ids in enumerate(folds):
            cp = out_dir / f"fold{fold}.pt"
            if cp.exists():
                continue
            seed = digest_seed(p["version"], seed_id, sub, family, fold)
            base.seed_all(seed)
            model = base.make_model(source, decoder).to(device)
            initial = hashlib.sha256(
                b"".join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
            train_ids, val_ids = ids["train_idx"], ids["val_idx"]
            x = base.window_global_z(segments(tx[train_ids])).reshape(-1, 28, 512)
            y = np.repeat(lab[train_ids], 15).astype(np.int64)
            counts = np.bincount(lab[train_ids], minlength=2)
            weights = len(train_ids) / (2 * np.maximum(counts, 1))
            loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=p["learning_rates"][decoder], weight_decay=p["weight_decay"])
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x[:, None]), torch.from_numpy(y)),
                batch_size=p["batch_size"], shuffle=True,
                generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True)
            validation = segments(vx[val_ids])
            best, best_state, best_epoch, steps, history = -1.0, None, 0, 0, []
            for epoch in range(1, args.epochs + 1):
                model.train()
                loss_sum = 0.0
                for bx, by in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(bx.to(device)), by.to(device))
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item()
                    steps += 1
                score = metric(base.logits_for_trials(model, validation, device), lab[val_ids])["macro_f1"]
                history.append({"epoch": epoch, "loss": loss_sum / len(loader), "validation_macro_f1": score})
                if score > best + 1e-8:
                    best, best_epoch = score, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "fold": fold, "ids": ids, "paired_seed": seed, "initial_state_sha256": initial,
                "steps": steps, "epochs": args.epochs, "best_epoch": best_epoch,
                "best_validation_macro_f1": best, "state_dict": best_state, "history": history,
            }, cp.with_suffix(".tmp"))
            cp.with_suffix(".tmp").replace(cp)
            del model, optimizer
            torch.cuda.empty_cache()
            print(f"[DEAP sub{sub:02d}] trained {family} s{seed_id} {arm} fold{fold} best_ep={best_epoch}", flush=True)

    def eval_arms_single_pass(specs: List[tuple], keys: List[str]) -> Dict[str, Dict[str, dict]]:
        """Evaluate all (tag, family, seed_id, arm, ckpt_dir) in a single sequential pass over cached .npy files."""
        if not specs:
            return {}
        loaded: List[tuple] = []
        logits_by_tag: Dict[str, Dict[str, np.ndarray]] = {}
        for tag, family, seed_id, arm, ck_dir in specs:
            ep, short = family.split("_")
            decoder = {"TS": "TSception", "DC": "DeepConvNet"}[short]
            folds = cm["splits"][family]
            fold_entries = []
            for fold, ids in enumerate(folds):
                saved = torch.load(ck_dir / f"fold{fold}.pt", map_location="cpu", weights_only=False)
                model = base.make_model(source, decoder).to(device)
                model.load_state_dict(saved["state_dict"])
                model.eval()
                fold_entries.append((ids["test_idx"], model))
            loaded.append((tag, ep, family, seed_id, arm, ck_dir, fold_entries))
            logits_by_tag[tag] = {k: np.empty((40, 15, 2), np.float32) for k in keys}

        for k in keys:
            data = np.asarray(load_npy(k, mmap=False))
            seg = segments(data)
            del data
            for tag, _ep, _family, _seed_id, _arm, _ck_dir, fold_entries in loaded:
                buf = logits_by_tag[tag][k]
                for t_idx, model in fold_entries:
                    buf[t_idx] = base.logits_for_trials(model, seg[t_idx], device)
            del seg

        out_metrics: Dict[str, Dict[str, dict]] = {}
        for tag, ep, _family, seed_id, arm, ck_dir, fold_entries in loaded:
            lab = labels[ep]
            metrics = {k: metric(v, lab) for k, v in logits_by_tag[tag].items()}
            if arm in ("FC", "NA") and seed_id == 1104:
                old = read(ck_dir / "manifest.json")["metrics"]
                for k in ["clean"] + [f"test/Identity/{snr_key(n, s)}" for n in ARTIFACTS for s in (-5.0, 0.0, 5.0) if s in snrs]:
                    if k in old and abs(old[k]["macro_f1"] - metrics[k]["macro_f1"]) > 1e-6:
                        raise ValueError(f"DEAP historical metric parity failed {tag} {k}")
                state["parity"][f"metrics_{tag}"] = True
            out_metrics[tag] = metrics
            logits_by_tag.pop(tag, None)
            for _t_idx, model in fold_entries:
                del model
        loaded.clear()
        torch.cuda.empty_cache()
        return out_metrics

    def da_filter(den: str):
        def f(k: str) -> bool:
            if k.startswith("test/"):
                return k.split("/")[1] in ("Identity", den)
            if k.startswith("clean_processed/"):
                return k.split("/")[1] == den
            return False
        return f

    # Phase C1: single-pass batched FC / NA evaluation across all pending (family, seed)
    full_keys = all_keys()
    fc_na_specs = []
    for family in args.families:
        for seed_id in args.seeds:
            for arm in ("FC", "NA"):
                tag = f"{family}/seed{seed_id}/{arm}"
                if tag not in state["arms"]:
                    ck_dir = paths().weights_root / "deap" / f"sub{sub:02d}" / family / f"seed{seed_id}" / arm
                    fc_na_specs.append((tag, family, seed_id, arm, ck_dir))
    if fc_na_specs:
        t_c1 = time.time()
        batched_metrics = eval_arms_single_pass(fc_na_specs, full_keys)
        state["arms"].update(batched_metrics)
        atomic_write_json(args.output, state)
        print(
            f"[DEAP sub{sub:02d}] evaluated batched FC/NA ({len(fc_na_specs)} arms x {len(full_keys)} keys in {time.time() - t_c1:.1f}s)",
            flush=True,
        )

    # Phase C2: per-denoiser batched DA training + single-pass evaluation
    for arm in ("DA_ResCNN", "DA_CT_DCENet"):
        pending_da = [
            (f"{family}/seed{seed_id}/{arm}", family, seed_id, arm, ckpt_root / family / f"seed{seed_id}" / arm)
            for family in args.families
            for seed_id in args.seeds
            if f"{family}/seed{seed_id}/{arm}" not in state["arms"]
        ]
        if not pending_da:
            continue
        t_c2 = time.time()
        tx = np.asarray(load_npy(f"train/{arm}", mmap=False))
        vx = np.asarray(load_npy(f"validation/{arm}", mmap=False))
        for _tag, family, seed_id, _arm, ck_dir in pending_da:
            train_arm(family, seed_id, arm, ck_dir, tx=tx, vx=vx)
        del tx, vx

        da_keys = all_keys(da_filter(arm[3:]))
        da_metrics = eval_arms_single_pass(pending_da, da_keys)
        state["arms"].update(da_metrics)
        atomic_write_json(args.output, state)
        print(
            f"[DEAP sub{sub:02d}] evaluated batched {arm} ({len(pending_da)} arms x {len(da_keys)} keys in {time.time() - t_c2:.1f}s)",
            flush=True,
        )

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)
    if not args.keep_cache:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()

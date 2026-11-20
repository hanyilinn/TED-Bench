"""Real Emotion Recognition (DEAP matched-budget 20-subject) frozen-decoder task adapter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from mtb_eeg.config import MTBConfig, ensure_runtime_on_path
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter

DEAP_SUBJECTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 18, 19, 20, 22, 23, 24, 26, 27, 28, 31)
DEAP_FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DEAP_SEEDS = (1104, 1105, 1106)


class EmotionDEAPTaskAdapter(TaskAdapter):
    """Adapter for DEAP 20-subject matched-budget emotion recognition (Valence & Arousal).

    Evaluates 5-fold subject-dependent TSception and DeepConvNet frozen P1 (FC) and P2 (NA)
    decoder bundles across paired training seeds (1104, 1105, 1106) on continuous 128 Hz trials
    (40 trials x 28 channels x 7680 samples = 60 s per trial).
    """

    task_name = "emotion"

    def __init__(
        self,
        config: Optional[MTBConfig] = None,
        endpoint: str = "V",
        seeds: Sequence[int] = DEAP_SEEDS,
    ) -> None:
        if endpoint not in ("V", "A"):
            raise ValueError(f"DEAP endpoint must be 'V' or 'A', got {endpoint}")
        self.config = config or MTBConfig.from_env()
        self.endpoint = endpoint
        self.seeds = tuple(int(s) for s in seeds)

    def _deap_exp_root(self) -> Path:
        return self.config.resolve_subdir("experiments/benchmark_deap_matched_20261104", "deap")

    def _full_root(self) -> Path:
        exp_root = self._deap_exp_root()
        cand = exp_root / "run_r1" / "full"
        return cand if cand.is_dir() else exp_root

    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        del dataset, paradigm
        full_root = self._full_root()
        if not full_root.is_dir():
            return []
        items = [
            {"dataset": "deap", "paradigm": "subject_dependent_trial_cv", "split_id": f"sub{s:02d}"}
            for s in DEAP_SUBJECTS
            if (full_root / f"sub{s:02d}").is_dir()
        ]
        return items[:limit] if limit is not None else items

    def load_split(
        self,
        dataset: str,
        paradigm: str,
        split_id: str,
        protocols: Sequence[str] = ("frozen_clean", "noise_augmented"),
        device: str = "cuda:0",
    ) -> SplitBundle:
        ensure_runtime_on_path(self.config)
        import torch
        from benchmark_v1.deap_extension import assert_splits, metric as deap_metric, runtime as deap_runtime
        from utils.noise_injector_v2 import NoiseInjectorV2

        exp_root = self._deap_exp_root()
        full_root = self._full_root()
        reg_path = exp_root / "asset_registry.json"
        if not reg_path.is_file():
            raise FileNotFoundError(f"DEAP asset_registry.json not found under {exp_root}")
        dr = json.loads(reg_path.read_text(encoding="utf-8"))
        gpu_idx = device.split(":")[-1] if device.startswith("cuda:") else "cpu"
        base, source, torch_dev = deap_runtime(dr, "0" if gpu_idx == "cpu" else gpu_idx)
        if device == "cpu":
            torch_dev = torch.device("cpu")

        subject = int(split_id.replace("sub", ""))
        cache_dir = exp_root / "run_r1" / "cache" / f"sub{subject:02d}"
        cm = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        clean = np.asarray(np.load(cache_dir / "clean.npy", allow_pickle=False), dtype=np.float32)
        labels = np.asarray(np.load(cache_dir / f"labels_{self.endpoint}.npy", allow_pickle=False))
        v_raw, _ = base.load_subject(source, "V", subject)
        raw = base.segments_to_continuous(v_raw)

        def _to_segments(arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr, dtype=np.float32).reshape(len(arr), 28, 15, 512).transpose(0, 2, 1, 3)

        evaluators: Dict[tuple, Callable[[np.ndarray], float]] = {}
        allowed = set(protocols)
        prot_to_arm = {"frozen_clean": "FC", "noise_augmented": "NA"}
        short_to_dec = {"TS": "TSception", "DC": "DeepConvNet"}

        for short, dec_name in short_to_dec.items():
            family = f"{self.endpoint}_{short}"
            folds = cm["splits"][family]
            assert_splits(folds)
            for prot, arm in prot_to_arm.items():
                if prot not in allowed:
                    continue
                seed_dirs = [
                    full_root / f"sub{subject:02d}" / family / f"seed{s}" / arm
                    for s in self.seeds
                ]
                seed_dirs = [d for d in seed_dirs if (d / "manifest.json").is_file()]
                if not seed_dirs:
                    continue

                def _eval(
                    arr: np.ndarray,
                    _dec=dec_name,
                    _folds=folds,
                    _seed_dirs=seed_dirs,
                ) -> float:
                    segs = _to_segments(arr)
                    seed_scores = []
                    for sdir in _seed_dirs:
                        logits = np.empty((40, 15, 2), dtype=np.float32)
                        for fold, fids in enumerate(_folds):
                            saved = torch.load(sdir / f"fold{fold}.pt", map_location="cpu", weights_only=False)
                            model = base.make_model(source, _dec).to(torch_dev)
                            model.load_state_dict(saved["state_dict"])
                            model.eval()
                            test_idx = fids["test_idx"]
                            logits[test_idx] = base.logits_for_trials(model, segs[test_idx], torch_dev)
                            del model, saved
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        seed_scores.append(float(deap_metric(logits, labels)["macro_f1"]))
                    return float(np.mean(seed_scores))

                evaluators[(dec_name, prot)] = _eval

        reg_noise = Path(dr["noise_root"])
        noise_dir = reg_noise if reg_noise.is_dir() else self.config.resolve_noise_dir()
        injector = NoiseInjectorV2(
            sfreq=128.0,
            seed=base.stable_seed(20260926, "v2_test_injector", subject),
            noise_dir=noise_dir,
            artifact_partition="test",
            split_seed=1,
            channel_names=list(base.CHANNELS),
        )

        hist_cache: Dict[str, Dict[float, np.ndarray]] = {}

        def _corrupt(artifact: str, snr_db: float) -> np.ndarray:
            snr_f = float(snr_db)
            if snr_f in (-5.0, 0.0, 5.0):
                if artifact not in hist_cache:
                    inj = injector.inject_dB(
                        raw,
                        artifact,
                        snr_db=[-5.0, 0.0, 5.0],
                        seed=base.stable_seed(20260926, subject, artifact),
                    )
                    n_tr = len(raw)
                    hist_cache[artifact] = {
                        -5.0: inj["noisy"][0:n_tr],
                        0.0: inj["noisy"][n_tr : 2 * n_tr],
                        5.0: inj["noisy"][2 * n_tr : 3 * n_tr],
                    }
                return hist_cache[artifact][snr_f]
            inj = injector.inject_dB(
                raw,
                artifact,
                snr_db=[snr_f],
                seed=base.stable_seed(20260926, subject, artifact),
            )
            return inj["noisy"]

        return SplitBundle(
            task="emotion",
            dataset=dataset,
            paradigm=paradigm,
            split_id=split_id,
            unit_id=split_id,
            sfreq=128.0,
            metric="macro_f1_fixed2",
            measurement_domain="deap_continuous_128hz",
            X_clean=clean,
            y_test=labels,
            channel_names=list(base.CHANNELS),
            X_calibration=clean[:1],
            classes=[0, 1],
            endpoint=self.endpoint,
            interface="native",
            evaluators=evaluators,
            corrupt_fn=_corrupt,
            metadata={"synthetic": False, "subject": subject, "seeds": list(self.seeds)},
        )

"""Real Sleep Staging (Sleep-EDF-78 & MASS-SS3) frozen-decoder task adapter."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score

from mtb_eeg.config import MTBConfig
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SleepTaskAdapter(TaskAdapter):
    """Adapter for Sleep-EDF-78 (subject_wise / cross_night) and MASS-SS3 (subject_wise).

    Preserves the exact 100->256->100 Hz contamination roundtrip and recording-bounded
    evaluation semantics of AttnSleep and DeepSleepNet.
    """

    task_name = "sleep"

    def __init__(self, config: Optional[MTBConfig] = None, decoder: Optional[str] = None) -> None:
        self.config = config or MTBConfig.from_env()
        self.decoder_filter = decoder  # Optional: "AttnSleep" or "DeepSleepNet"

    def _legacy_root(self) -> Path:
        if self.config.legacy_root is None:
            raise FileNotFoundError(
                "SleepTaskAdapter currently requires MTB_EEG_LEGACY_ROOT (or downloaded HF decoder bundle)."
            )
        return self.config.legacy_root

    def _results_root(self) -> Path:
        return self._legacy_root() / "results_sleep_artifact_eval_v1"

    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        root = self._results_root()
        if not root.is_dir():
            return []
        datasets = [dataset] if dataset else ["mass_ss3", "sleepedf78"]
        paradigms = [paradigm] if paradigm else ["subject_wise", "cross_night"]
        out: List[Dict[str, str]] = []
        for ds in datasets:
            for para in paradigms:
                base = root / ds / para
                if not base.is_dir():
                    continue
                for child in sorted(base.iterdir()):
                    if (child / "manifest.json").is_file():
                        out.append({"dataset": ds, "paradigm": para, "split_id": child.name})
        return out[:limit] if limit is not None else out

    def load_split(
        self,
        dataset: str,
        paradigm: str,
        split_id: str,
        protocols: Sequence[str] = ("frozen_clean", "noise_augmented"),
        device: str = "cuda:0",
    ) -> SplitBundle:
        root = self._legacy_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        import torch
        import run_sleep_artifact_eval as R
        from tasks.sleep import loader_npz as sleep_loader
        from utils.noise_injector_v2 import NoiseInjectorV2

        helpers = _load_module("mtb_sleep_helpers", root / "run_sleep_attnsleep_residual_grid_v1.py")
        split_dir = self._results_root() / dataset / paradigm / split_id
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Sleep manifest not found: {manifest_path}")
        src = json.loads(manifest_path.read_text(encoding="utf-8"))

        ns = SimpleNamespace(
            dataset=dataset,
            cache_dir=root / "prepared_cache_sleep_v1",
            verify_cache_hashes=True,
        )
        x_raw, y_test, rec_ids = helpers.load_test_only(ns, R._resolve_split(dataset, paradigm, split_id))
        clean256 = R._to256(x_raw)[:, None, :]  # [N, 1, 7680]
        clean100 = R._to100(clean256[:, 0, :])[:, None, :]  # [N, 1, 3000]

        evaluators: Dict[tuple, Callable[[np.ndarray], float]] = {}
        allowed = set(protocols)
        decoders_to_load = [self.decoder_filter] if self.decoder_filter else ["AttnSleep", "DeepSleepNet"]

        ckpt_base = split_dir / "classifier_checkpoints"
        for prot in ("frozen_clean", "noise_augmented"):
            if prot not in allowed:
                continue
            for dec in decoders_to_load:
                ckpt_path = ckpt_base / prot / "none" / dec / "classifier.pkl"
                if not ckpt_path.is_file():
                    continue
                clf = R._pickle_load_cpu(ckpt_path)

                def _eval(arr_3d: np.ndarray, _clf=clf, _dec=dec) -> float:
                    arr_2d = np.asarray(arr_3d[:, 0, :], dtype=np.float32)
                    R._to_device(_clf, device)
                    try:
                        proba = R._predict_proba(_clf, _dec, arr_2d, rec_ids)
                    finally:
                        R._to_device(_clf, "cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    pred = proba.argmax(axis=1)
                    f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                    return float(f1s.mean())

                evaluators[(dec, prot)] = _eval

        ch_name = sleep_loader.DECODE_CHANNEL[dataset]["name"]
        seed = R._stable_seed(R.BASE_SPLIT_SEED, dataset, paradigm, split_id)
        injector = NoiseInjectorV2(
            sfreq=256.0,
            seed=43,
            artifact_partition="test",
            channel_names=[ch_name],
        )
        zero_db_cache: Dict[str, np.ndarray] = {}

        def _corrupt(artifact: str, snr_db: float) -> np.ndarray:
            if artifact not in zero_db_cache:
                inj = injector.inject_dB(
                    clean256,
                    artifact,
                    snr_db=[0.0],
                    seed=R._stable_seed(seed, "test", artifact),
                )
                zero_db_cache[artifact] = inj["noise"]
            x256 = clean256 + zero_db_cache[artifact] * (10.0 ** (-0.05 * float(snr_db)))
            return R._to100(x256[:, 0, :])[:, None, :]

        unit_id = split_id.split("_to_")[0] if paradigm == "cross_night" and "_to_" in split_id else split_id
        return SplitBundle(
            task="sleep",
            dataset=dataset,
            paradigm=paradigm,
            split_id=split_id,
            unit_id=unit_id,
            sfreq=100.0,
            metric="macro_f1_fixed5",
            measurement_domain="sleep_decoder_100hz",
            X_clean=clean100,
            y_test=np.asarray(y_test),
            channel_names=[ch_name],
            X_calibration=None,
            classes=[0, 1, 2, 3, 4],
            endpoint="sleep5",
            interface="generic",
            evaluators=evaluators,
            corrupt_fn=_corrupt,
            metadata={"synthetic": False, "source_manifest": str(manifest_path)},
        )

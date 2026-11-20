"""Real SSVEP (Tsinghua Benchmark-40 & BETA-40) frozen-decoder task adapter."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from mtb_eeg.config import MTBConfig
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter


class SSVEPTaskAdapter(TaskAdapter):
    """Adapter for SSVEP Benchmark-40 (35 subjects) and BETA-40 (70 subjects) at 1.0 s window.

    Integrates all three SSVEP decoders behind one uniform interface:
      - ``FBCCA`` (analytic, zero-training, P1)
      - ``CNNFormer`` (subject-specific cross-block, P1 / P2 / P3)
      - ``SSVEPformer`` (inter-subject LOSO, P1)
    """

    task_name = "ssvep"

    def __init__(self, config: Optional[MTBConfig] = None, window_s: float = 1.0) -> None:
        self.config = config or MTBConfig.from_env()
        self.window_s = float(window_s)

    def _legacy_root(self) -> Path:
        if self.config.legacy_root is None:
            raise FileNotFoundError(
                "SSVEPTaskAdapter currently requires MTB_EEG_LEGACY_ROOT (or downloaded HF decoder bundle)."
            )
        return self.config.legacy_root

    def _win_root(self) -> Path:
        label = {0.5: "0p5", 1.0: "1p0", 1.5: "1p5"}[self.window_s]
        return self._legacy_root() / f"results_ssvep_artifact_eval_win{label}"

    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        root = self._win_root()
        if not root.is_dir():
            return []
        datasets = [dataset] if dataset else ["ssvep_bench", "ssvep_beta"]
        para = paradigm or "cross_block"
        out: List[Dict[str, str]] = []
        for ds in datasets:
            base = root / ds / para
            if not base.is_dir():
                continue
            for child in sorted(base.iterdir()):
                if (child / "manifest.json").is_file():
                    out.append({"dataset": ds, "paradigm": para, "split_id": child.name})
        return out[:limit] if limit is not None else out

    @staticmethod
    def _load_ckpt_from_dir(manifest_dir: Path, tr_key: str, tr_entry: Dict[str, object]):
        ckpt_meta = tr_entry.get("checkpoint")
        if not isinstance(ckpt_meta, dict) or "path" not in ckpt_meta:
            return None
        fname = str(ckpt_meta["path"])
        candidates = [
            manifest_dir / "classifier_checkpoints" / tr_key / fname,
            manifest_dir / "classifier_checkpoints" / fname,
            manifest_dir / fname,
        ]
        p = next((c for c in candidates if c.is_file()), candidates[0])
        with p.open("rb") as handle:
            return pickle.load(handle)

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

        import run_ssvep_artifact_eval as R
        from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier

        win_dir = self._win_root() / dataset / paradigm / split_id
        manifest_path = win_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"SSVEP manifest not found: {manifest_path}")
        src = json.loads(manifest_path.read_text(encoding="utf-8"))
        meta = src["split_meta"]

        ns = SimpleNamespace(
            task=dataset,
            subject=split_id,
            cache_dir=root / "prepared_cache_ssvep_v1",
            verify_cache_hashes=True,
        )
        data, _ = R._load_split(ns)
        X_test = np.asarray(data["X_test"], dtype=np.float32)
        y_test = np.asarray(data["y_test"])
        X_cal = np.asarray(data["X_train"], dtype=np.float32) if "X_train" in data else None

        evaluators: Dict[tuple, Callable[[np.ndarray], float]] = {}
        allowed = set(protocols)

        # 1. Analytic FBCCA (P1)
        if "frozen_clean" in allowed:
            fbcca = FBCCAClassifier(
                freqs=meta["freqs"],
                window_s=self.window_s,
                sfreq=float(meta["sfreq"]),
                device="cpu",
            )
            fbcca.fit(X_test[:1], y_test[:1])
            evaluators[("FBCCA", "frozen_clean")] = lambda arr, _c=fbcca: float(
                R._predict_metrics(_c, arr, y_test, "cpu")["balanced_accuracy"]
            )

        # 2. Subject-specific CNNFormer P1 from win1p0
        if "frozen_clean" in allowed and "training" in src:
            for key, tr in src["training"].items():
                if "CNNFormer" in key and tr.get("protocol", "frozen_clean") == "frozen_clean":
                    clf = self._load_ckpt_from_dir(win_dir, key, tr)
                    if clf is not None:
                        evaluators[("CNNFormer", "frozen_clean")] = lambda arr, _c=clf: float(
                            R._predict_metrics(_c, arr, y_test, device)["balanced_accuracy"]
                        )

        # 3. Inter-subject LOSO SSVEPformer P1 from win1p0_loso
        loso_dir = root / "results_ssvep_artifact_eval_win1p0_loso" / dataset / paradigm / split_id
        if "frozen_clean" in allowed and self.window_s == 1.0 and (loso_dir / "manifest.json").is_file():
            loso_src = json.loads((loso_dir / "manifest.json").read_text(encoding="utf-8"))
            for key, tr in loso_src.get("training", {}).items():
                clf = self._load_ckpt_from_dir(loso_dir, key, tr)
                if clf is not None:
                    evaluators[("SSVEPformer", "frozen_clean")] = lambda arr, _c=clf: float(
                        R._predict_metrics(_c, arr, y_test, device)["balanced_accuracy"]
                    )

        # 4. Route-B CNNFormer P2 (noise_augmented) and optional P3 (denoiser_aware)
        prot_dir = root / "results_ssvep_artifact_eval_win1p0_protocols" / dataset / paradigm / split_id
        if self.window_s == 1.0 and (prot_dir / "manifest.json").is_file():
            prot_src = json.loads((prot_dir / "manifest.json").read_text(encoding="utf-8"))
            for key, tr in prot_src.get("training", {}).items():
                prot = tr.get("protocol", key.split("/")[0])
                if prot not in allowed:
                    continue
                den_tag = tr.get("denoiser", "none")
                if prot == "noise_augmented" and den_tag != "none":
                    continue
                clf = self._load_ckpt_from_dir(prot_dir, key, tr)
                if clf is None:
                    continue
                dec_label = "CNNFormer" if prot != "denoiser_aware" else f"CNNFormer[DA:{den_tag}]"
                evaluators[(dec_label, prot)] = lambda arr, _c=clf: float(
                    R._predict_metrics(_c, arr, y_test, device)["balanced_accuracy"]
                )

        # Exact contamination arithmetic matching run_ssvep_artifact_eval.py
        injector = R.NoiseInjectorV2(
            sfreq=256.0,
            seed=43,
            artifact_partition="test",
            channel_names=meta.get("channels"),
        )
        zero_db_cache: Dict[str, np.ndarray] = {}

        def _corrupt(artifact: str, snr_db: float) -> np.ndarray:
            if artifact not in zero_db_cache:
                inj = injector.inject_dB(
                    X_test,
                    artifact,
                    snr_db=[0.0],
                    seed=R._stable_seed(int(meta["fold_seed"]), "test", artifact),
                )
                zero_db_cache[artifact] = inj["noise"]
            noise_0db = zero_db_cache[artifact]
            return X_test + noise_0db * (10.0 ** (-0.05 * float(snr_db)))

        return SplitBundle(
            task="ssvep",
            dataset=dataset,
            paradigm=paradigm,
            split_id=split_id,
            unit_id=split_id,
            sfreq=float(meta["sfreq"]),
            metric="balanced_accuracy",
            measurement_domain="ssvep_native_256hz",
            X_clean=X_test,
            y_test=y_test,
            channel_names=list(meta.get("channels") or []) or None,
            X_calibration=X_cal,
            classes=sorted(np.unique(y_test).tolist()),
            endpoint="SSVEP40",
            interface="native",
            evaluators=evaluators,
            corrupt_fn=_corrupt,
            metadata={"synthetic": False, "source_manifest": str(manifest_path), "window_s": self.window_s},
        )

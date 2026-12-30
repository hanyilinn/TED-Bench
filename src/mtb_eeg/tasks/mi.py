"""Real Motor Imagery (BCIC-IV-2a & OpenBMI MI) frozen-decoder task adapter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from mtb_eeg.config import MTBConfig, ensure_runtime_on_path
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter


class MITaskAdapter(TaskAdapter):
    """Adapter for BCIC-IV-2a and OpenBMI MI using frozen P1/P2 (and optional P3) decoders.

    Preserves exact contamination arithmetic, held-out artifact partition, and
    decoder inference parity with the MTB-EEG v1 benchmark contract. Runs cleanly
    with either ``MTB_EEG_LEGACY_ROOT`` or standalone ``MTB_EEG_DATA_ROOT`` /
    ``MTB_EEG_WEIGHTS_ROOT`` (HF Hub bundles + bundled ``_runtime``).
    """

    task_name = "mi"

    def __init__(self, config: Optional[MTBConfig] = None) -> None:
        self.config = config or MTBConfig.from_env()

    def _results_root(self) -> Path:
        return self.config.resolve_subdir("results_mi_v2_artifact_eval", "mi")

    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        root = self._results_root()
        if not root.is_dir():
            return []
        datasets = [dataset] if dataset else ["mi_bci", "openbmi_mi"]
        paradigms = [paradigm] if paradigm else ["cross_session", "zero_cal"]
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
        ensure_runtime_on_path(self.config)
        import run_mi_v2_artifact_eval as R

        manifest_path = self._results_root() / dataset / paradigm / split_id / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"MI manifest not found: {manifest_path}")

        src = json.loads(manifest_path.read_text(encoding="utf-8"))
        meta = src["split_meta"]
        cache_rel = str(meta["cache_root"])
        folder_name = ("prepared_cache_clean_cross_session_sm20" if dataset == "openbmi_mi"
                       else "prepared_cache_clean_cross_session_v1")
        portable = f"{folder_name}/{dataset}"
        cache = self.config.resolve_subdir(portable, cache_rel, Path(cache_rel).name)
        folder = cache / "folds" / src["split"] if src["paradigm"] == "zero_cal" else cache / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

        if src["paradigm"] == "zero_cal":
            test_x_key, test_y_key = "test_clean", "test_labels"
            cal_x_key = "fit_clean" if "fit_clean" in cm["arrays"] else "train_clean"
        else:
            test_x_key, test_y_key = "session2_clean", "session2_labels"
            cal_x_key = "session1_clean"

        X_test = np.asarray(R.load_array(folder, cm["arrays"][test_x_key], verify_hash=True), dtype=np.float32)
        y_test = np.asarray(R.load_array(folder, cm["arrays"][test_y_key], verify_hash=True))
        X_cal = None
        if cal_x_key in cm["arrays"]:
            X_cal = np.asarray(R.load_array(folder, cm["arrays"][cal_x_key], verify_hash=False), dtype=np.float32)

        window = R._Window(*src["window"])
        evaluators: Dict[tuple, Callable[[np.ndarray], float]] = {}
        allowed = set(protocols)

        for key, tr in src["training"].items():
            parts = key.split("/")
            if len(parts) != 3:
                continue
            prot, den_tag, clf_name = parts
            if prot not in allowed:
                continue
            if prot in ("frozen_clean", "noise_augmented") and den_tag != "none":
                continue
            clf = R._load_pickle(manifest_path.parent / "classifier_checkpoints" / key, tr["checkpoint"])
            dec_label = clf_name if prot != "denoiser_aware" else f"{clf_name}[DA:{den_tag}]"

            def _eval(data: np.ndarray, _clf=clf) -> float:
                return float(R._predict_metrics(_clf, data, y_test, device, window)["balanced_accuracy"])

            evaluators[(dec_label, prot)] = _eval

        injector = R.NoiseInjectorV2(
            sfreq=256.0,
            seed=43,
            noise_dir=self.config.resolve_noise_dir(),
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
                    seed=R._stable_seed(meta["fold_seed"], "test", artifact),
                )
                zero_db_cache[artifact] = inj["noise"]
            noise_0db = zero_db_cache[artifact]
            return X_test + noise_0db * (10.0 ** (-0.05 * float(snr_db)))

        return SplitBundle(
            task="mi",
            dataset=dataset,
            paradigm=paradigm,
            split_id=split_id,
            unit_id=split_id,
            sfreq=256.0,
            metric="balanced_accuracy",
            measurement_domain="mi_native_256hz",
            X_clean=X_test,
            y_test=y_test,
            channel_names=list(meta.get("channels") or []) or None,
            X_calibration=X_cal,
            classes=sorted(np.unique(y_test).tolist()),
            endpoint="MI",
            interface="native",
            evaluators=evaluators,
            corrupt_fn=_corrupt,
            metadata={"synthetic": False, "source_manifest": str(manifest_path)},
        )

#!/usr/bin/env python3
"""Exploratory DEAP-native adaptation of ResCNN and CT_DCENet.

Reuses the frozen v3 train/validation split and training loop, but initializes
from each model's original 256-Hz checkpoint. The 512-sample network receptive
field is then adapted to DEAP's 128-Hz, four-second windows using train-only
subjects. No v3 confirmation checkpoint or manifest is changed.
"""
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[3]
TRAIN_CODE = (PROJECT / "experiments" /
              "emotion_deap_v3_confirmation_20260926" / "code" /
              "train_emotion_deap_crossfit_denoiser.py")
sys.path.insert(0, str(TRAIN_CODE.parent))
sys.path.insert(0, str(PROJECT))
import train_emotion_deap_crossfit_denoiser as train  # noqa: E402


def load_original(project_root, task_name, model_name, noise, device):
    if model_name not in {"ResCNN", "CT_DCENet"}:
        raise ValueError(f"extension model not allowed: {model_name}")
    from denoisers.finetune import _load_pretrained
    model = _load_pretrained(model_name, noise, device)
    model.train()
    print(f"[init] original 256-Hz {model_name}/{noise}; "
          "adapting on DEAP 128-Hz windows", flush=True)
    return model


train.load_initial_model = load_original

if __name__ == "__main__":
    raise SystemExit(train.main())

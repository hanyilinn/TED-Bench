"""Run a short SEED clean-decoding and held-out artifact sensitivity gate."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn

SFREQ = 256.0
WINDOW = 1024
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 2.0)
PROTOCOLS = ("cross_session", "clip_disjoint")
CHANNEL_NAMES = (
    "FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 "
    "T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 "
    "P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2"
).split()


def parse_subjects(value):
    subjects = []
    for item in value.split(","):
        match = re.fullmatch(r"S(\d{2})(?:(?:-|\.\.)S(\d{2}))?", item.strip())
        if not match:
            raise ValueError(f"Invalid SEED subject range {item}")
        start, end = match.groups()
        lo, hi = int(start), int(end or start)
        if not 1 <= lo <= hi <= 15:
            raise ValueError(f"Expected ascending subjects S01..S15, got {item}")
        subjects.extend(f"S{i:02d}" for i in range(lo, hi + 1))
    return list(dict.fromkeys(subjects))


def legacy_loader(args):
    path = args.legacy_root / "tasks/seed_emotion/loader.py"
    sys.path.insert(0, str(args.legacy_root))
    spec = importlib.util.spec_from_file_location("tasks.seed_emotion.loader", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SeedEmotionLoader(args.seed_dir)


def make_injector(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/mtb_eeg/_runtime"))
    from utils.noise_injector_v2 import NoiseInjectorV2

    return NoiseInjectorV2(artifact_partition="test", sfreq=SFREQ, seed=42, split_seed=1,
                           channel_names=CHANNEL_NAMES, noise_dir=root / "denoisers/noise_source")


def trial_key(uid):
    matches = re.findall(r"session(\d+):trial(\d+)", str(uid))
    if len(matches) == 1:
        session, clip = map(int, matches[0])
        if 1 <= session <= 3 and 1 <= clip <= 15:
            return session, clip
    raise ValueError(f"Expected a unique SEED session/trial in {uid!r}")


def load_windows(loader, subject, limit):
    """Accept pre-windowed rows or full trials. Cap by session and clip before filtering."""
    if hasattr(loader, "load_subject_256hz_windows"):
        x, y, uids, _ = loader.load_subject_256hz_windows(subject, max_windows_per_trial=limit)
    else:
        x, y, uids, _ = loader.load_subject(subject)
    if not len(x) == len(y) == len(uids):
        raise ValueError("Inconsistent SEED rows")
    counts = {}
    windows, labels, keys = [], [], []
    for row, label, uid in zip(x, y, uids):
        key = trial_key(uid)
        row = np.asarray(row)
        if row.ndim != 2 or row.shape[0] != 62 or row.shape[1] < WINDOW or label not in (0, 1, 2):
            raise ValueError(f"Invalid 62-channel SEED trial or label for {uid}")
        used = counts.get(key, 0)
        take = min(limit - used, row.shape[-1] // WINDOW)
        counts[key] = used + take
        for i in range(take):
            windows.append(row[:, i * WINDOW:(i + 1) * WINDOW])
            keys.append(key)
            labels.append(int(label))
    if len(counts) != 45:
        raise ValueError(f"{subject} requires all 3 sessions and 15 trials per session")
    sos = butter(4, (1., 45.), btype="bandpass", fs=SFREQ, output="sos")
    x = np.asarray(windows, dtype=np.float32)
    for i in range(0, len(x), 16):
        x[i:i + 16] = sosfiltfilt(sos, x[i:i + 16], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite SEED samples for {subject}")
    sessions, clips = np.asarray(keys).T
    return x, np.asarray(labels, dtype=np.int64), sessions, clips


def make_splits(protocol, y, sessions, clips, seed=42):
    """Return window indices. Film identity is shared across all three sessions."""
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    groups = [[], [], []]
    for clip in range(1, 16):
        rows = clips == clip
        if set(sessions[rows]) != {1, 2, 3} or len(set(y[rows])) != 1:
            raise ValueError(f"Missing sessions or inconsistent emotion for clip {clip}")
        groups[int(y[rows][0])].append(clip)
    if any(len(g) != 5 for g in groups):
        raise ValueError("Expected five clips per emotion")
    rng = np.random.RandomState(seed)
    folds = np.stack([rng.permutation(group) for group in groups], axis=1)
    cross = protocol == "cross_session"
    for f in range(1 if cross else 5):
        test = sessions == 3 if cross else np.isin(clips, folds[f])
        val = ~test & np.isin(clips, folds[0 if cross else (f + 1) % 5])
        train = ~(test | val)
        assert set(clips[train]).isdisjoint(clips[val])
        if cross:
            assert set(sessions[test]) == {3}
            assert set(sessions[train | val]) == {1, 2}
        else:
            assert set(clips[train]).isdisjoint(clips[test])
            assert set(clips[val]).isdisjoint(clips[test])
        yield tuple(np.flatnonzero(mask) for mask in (train, val, test))


class DeepConvNet(nn.Module):
    """Four temporal blocks with a full-montage spatial convolution in block one."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 25, (1, 10)), nn.Conv2d(25, 25, (62, 1), bias=False)]
        for width in (25, 50, 100, 200):
            if width != 25:
                layers.append(nn.Conv2d(width // 2, width, (1, 10), bias=False))
            layers.extend([nn.BatchNorm2d(width), nn.ELU(), nn.MaxPool2d((1, 3)), nn.Dropout(.5)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(200 * 8, 3)

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)).flatten(1))


class TSception(nn.Module):
    """Multi-scale temporal filters, full and lateral spatial filters, then fusion."""

    def __init__(self):
        super().__init__()
        self.temporal = nn.ModuleList(
            nn.Sequential(nn.Conv2d(1, 15, (1, k)), nn.LeakyReLU(), nn.AvgPool2d((1, 8)))
            for k in (128, 64, 32))
        self.norm = nn.BatchNorm2d(15)
        # Pair odd/even electrodes anatomically. Midline electrodes enter the global branch.
        left = [i for i, ch in enumerate(CHANNEL_NAMES) if ch[-1] in "1357"]
        right = [CHANNEL_NAMES.index(CHANNEL_NAMES[i][:-1] + str(int(CHANNEL_NAMES[i][-1]) + 1))
                 for i in left]
        self.register_buffer("lateral", torch.tensor(left + right))
        self.global_conv = nn.Conv2d(15, 15, (62, 1))
        self.hemi = nn.Conv2d(15, 15, (len(left), 1), stride=(len(left), 1))
        self.fusion = nn.Sequential(
            nn.LeakyReLU(), nn.AvgPool2d((1, 2)), nn.BatchNorm2d(15),
            nn.Conv2d(15, 15, (3, 1)), nn.LeakyReLU(), nn.BatchNorm2d(15),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(15, 32), nn.ReLU(),
            nn.Dropout(.5), nn.Linear(32, 3))

    def forward(self, x):
        t = self.norm(torch.cat([branch(x.unsqueeze(1)) for branch in self.temporal], dim=-1))
        return self.fusion(torch.cat([self.global_conv(t), self.hemi(t.index_select(2, self.lateral))], dim=2))


DECODERS = {"DeepConvNet": DeepConvNet, "TSception": TSception}


def standardizer(x_train):
    mean = x_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype("f")
    std = x_train.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype("f")
    return mean, np.maximum(std, 1e-8)


@torch.no_grad()
def logits(net, x, batch_size):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(batch_size)])


def fit_decoder(name, x, y, train, val, args, seed):
    torch.manual_seed(seed)
    net = DECODERS[name]().to(x.device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best_loss = float("inf")
    best = None
    for _ in range(args.epochs):
        net.train()
        for ids in train[torch.randperm(len(train), device=x.device)].split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
        validation = logits(net, x[val], args.batch_size)
        loss_val = nn.functional.cross_entropy(validation, y[val]).item()
        if loss_val < best_loss:
            best_loss = loss_val
            best = copy.deepcopy(net.state_dict())
    if best is None:
        raise FloatingPointError(f"No finite validation loss for {name}")
    net.load_state_dict(best)
    return net.eval()


def score(net, x, y, batch_size):
    values = logits(net, x, batch_size)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite SEED logits")
    pred = values.argmax(1).cpu().numpy()
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    f1 = 2. * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return dict(accuracy=float(np.mean(y == pred)), macro_f1=float(f1.mean()))


def evaluate_fold(args, injector, data, split, device, seed):
    x, y, _, clips = data
    train, val, test = split
    mean, std = standardizer(x[train])

    def transform(arr):
        return torch.as_tensor((arr - mean) / std, device=device)

    inputs = transform(x)
    labels = torch.as_tensor(y, device=device)
    train_ids, val_ids = (torch.as_tensor(ids, device=device) for ids in (train, val))
    models = {}
    records = {}
    for name in args.decoders:
        net = fit_decoder(name, inputs, labels, train_ids, val_ids, args, seed)
        models[name] = net
        records[name] = dict(clean=score(net, inputs[test], y[test], args.batch_size), conditions={},
                             train_clips=np.unique(clips[train]).tolist(),
                             val_clips=np.unique(clips[val]).tolist(),
                             test_clips=np.unique(clips[test]).tolist(),
                             counts=[len(ids) for ids in split])
    # Share the injector's per-trial spatial realization across SNRs and both decoders.
    # Add only its noise component so the reference does not get filtered twice.
    clean = x[test]
    for i, art in enumerate(ARTIFACTS):
        noise = injector.inject_dB(clean, art, snr_db=list(SNRS), seed=seed + i)["noise"]
        for snr, component in zip(SNRS, np.split(noise, len(SNRS))):
            noisy = transform(clean + component)
            for name, net in models.items():
                row = records[name]
                metrics = score(net, noisy, y[test], args.batch_size)
                row["conditions"][f"{art}_{snr:.1f}dB"] = dict(
                    noisy=metrics, drop={k: row["clean"][k] - v for k, v in metrics.items()})
    return records


def gate_decision(acc, collapsed, drops):
    notes = []
    if acc < .55:
        return "NO_GO", ["Mean clean accuracy below 0.55."]
    if acc < .60:
        return "REVIEW", ["Mean clean accuracy in the 0.55 to 0.60 review interval."]
    if collapsed:
        notes.append(f"{collapsed} collapsed subject(s).")
    for artifact, drop in drops.items():
        if drop < .03:
            notes.append(f"{artifact} accuracy drop below 0.03 at -5 dB.")
    return ("CONDITIONAL_GO" if notes else "GO"), notes


def average(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def aggregate(subjects):
    """Average folds within subjects first so that each subject has equal weight."""
    clean = {s: average([f["clean"] for f in folds]) for s, folds in subjects.items()}
    collapsed = [s for s, m in clean.items() if m["accuracy"] < .40 or m["macro_f1"] < .35]
    stats = {}
    for metric in ("accuracy", "macro_f1"):
        values = [m[metric] for m in clean.values()]
        stats[metric] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
    conditions = {}
    for art in ARTIFACTS:
        for snr in SNRS:
            key = f"{art}_{snr:.1f}dB"
            conditions[key] = {
                kind: average([average([f["conditions"][key][kind] for f in folds])
                               for folds in subjects.values()])
                for kind in ("noisy", "drop")}
    drops = {a: conditions[f"{a}_-5.0dB"]["drop"]["accuracy"] for a in ARTIFACTS}
    decision, notes = gate_decision(stats["accuracy"]["mean"], len(collapsed), drops)
    return dict(clean=stats, n_subjects=len(clean), collapsed_count=len(collapsed),
                collapsed_subjects=collapsed, conditions=conditions, min_art_drop_minus5=min(drops.values()),
                decision=decision, notes=notes, subject_clean=clean)


def markdown(report):
    lines = ["# SEED emotion preflight", "",
             "Each subject contributes one mean across folds. Clean scores show mean ± population SD. "
             "Drops are clean minus noisy scores. All scores use a 0–1 scale.", "",
             "The 1–45 Hz filter runs separately on each four-second window at 256 Hz. "
             "Only training windows determine channel means and standard deviations.", "",
             "GO requires accuracy ≥ 0.60, no collapsed subjects and ≥ 0.03 accuracy loss for every "
             "artifact at −5 dB. Other results at or above 0.60 are conditional. Scores from 0.55 "
             "to below 0.60 require review. Scores below 0.55 are NO_GO.", ""]
    for protocol, decoders in report["summary"].items():
        for name, group in decoders.items():
            lines.extend([f"## {protocol} / {name}", "", f"**{group['decision']}**", ""])
            for metric, stats in group["clean"].items():
                lines.append(f"- Clean {metric} {stats['mean']:.4f} ± {stats['std']:.4f}")
            lines.append(f"- Collapsed subjects {group['collapsed_count']}/{group['n_subjects']}")
            lines.extend("- " + note for note in group["notes"])
            lines.extend(["", "| Artifact and SNR | Noisy accuracy | Accuracy drop | Noisy macro-F1 | Macro-F1 drop |",
                          "|---|---:|---:|---:|---:|"])
            for key, result in group["conditions"].items():
                noisy, drop = result["noisy"], result["drop"]
                lines.append(f"| {key} | {noisy['accuracy']:.4f} | {drop['accuracy']:.4f} "
                             f"| {noisy['macro_f1']:.4f} | {drop['macro_f1']:.4f} |")
            lines.append("")
    return "\n".join(lines)


def run(args, loader=None, injector=None):
    if loader is None:
        loader = legacy_loader(args)
    if injector is None:
        injector = make_injector(args.legacy_root)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    results = {p: {name: {} for name in args.decoders} for p in args.protocols}
    for subject in args.subjects:
        data = load_windows(loader, subject, args.max_windows_per_trial)
        for protocol in args.protocols:
            splits = make_splits(protocol, *data[1:], seed=args.seed)
            for fold, split in enumerate(splits):
                seed = args.seed + 100 * int(subject[1:]) + 10 * fold + 5 * PROTOCOLS.index(protocol)
                rows = evaluate_fold(args, injector, data, split, device, seed)
                for name, row in rows.items():
                    results[protocol][name].setdefault(subject, []).append(row)
            print(f"Completed {subject}/{protocol}", flush=True)
    summary = {p: {name: aggregate(rows) for name, rows in decoders.items()}
               for p, decoders in results.items()}
    report = dict(summary=summary, folds=results, seed=args.seed, band_hz=[1., 45.], sfreq=SFREQ,
                  epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  max_windows_per_trial=args.max_windows_per_trial)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "seed_preflight_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.out_dir / "seed_preflight_report.md").write_text(markdown(report), encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    parser.add_argument("--seed-dir", type=Path, default=paths().data_root / "emotion/data/SEED_EEG/Preprocessed_EEG")
    parser.add_argument("--out-dir", type=Path,
                        default=package_root() / "leaderboard/phase10_reviewer/seed_preflight")
    parser.add_argument("--subjects", type=parse_subjects, default="S01-S15")
    parser.add_argument("--protocols", default=",".join(PROTOCOLS))
    parser.add_argument("--decoders", default=",".join(DECODERS))
    parser.add_argument("--max-windows-per-trial", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for key, choices in (("protocols", PROTOCOLS), ("decoders", DECODERS)):
        selected = tuple(dict.fromkeys(v.strip() for v in getattr(args, key).split(",")))
        if not set(selected).issubset(choices):
            parser.error(f"Invalid {key}, expected a subset of {tuple(choices)}")
        setattr(args, key, selected)
    if min(args.max_windows_per_trial, args.epochs, args.batch_size) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Window limit, epochs, batch size and learning rate must be positive")
    return args


def main(argv=None, loader=None, injector=None):
    return run(parse_args(argv), loader, injector)


if __name__ == "__main__":
    main()

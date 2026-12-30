"""Rebuild the TED-Bench v3 paper tables. Read-only inputs, CPU only."""
from __future__ import annotations

from mtb_eeg.config import paths, decoder_root
import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
if hasattr(os, "nice") and os.nice(0) < 19:
    os.nice(19)

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.stats import friedmanchisquare, kendalltau, rankdata, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
RUN = paths().output_root / "phase9_snr10_v21"
OUT = ROOT / "leaderboard/v30_paper"
META = decoder_root(paths().cache_root, "results_ssvep_artifact_eval_win1p0")
sys.path.insert(0, str(ROOT / "scripts/phase9_snr10_v21"))
from aggregate_v21_benchmark import ARTIFACTS, COMP_SNRS, MODEL_FAMILY, SNR_10, bootstrap_ci
from compute_v21_stats import holm_adjust
from sleep_v2 import ODD_FOLDS, stage_f1

DEEP = (
    "SimpleCNN ResCNN EEGDnet DuoCL EEGIFNet EEGDiR GCTNet CT_DCENet EEGDfus "
    "STAND_Net BandRouteNet Diff_ADN MTGNet EORNet MSTPNet EDGeNet BGMSCA ASNet DenoiseMamba"
).split()
CLASS = ["BandpassNotch", "WaveletBayes", "ASR"]
T2, ZS, BL, CL = "track2_ft", "track1_zs", "track1b_blind", "classical"
TAGS = {
    T2: "track2_ft_snr10_cleanreg",
    ZS: "track1_zs_snr10",
    CL: "classical_snr10",
    BL: "track1b_blind_snr10",
}
DIRS = dict(
    mi="mi_bci",
    openbmi="openbmi_mi",
    emotion="emotion_deap",
    sleep="sleep_sleepedf2mass",
    ssvep_bench="ssvep_ssvep_bench",
    ssvep_beta="ssvep_ssvep_beta",
)
TASKS = ["mi", "openbmi", "emotion", "sleep", "ssvep_bench_deep", "ssvep_beta_deep"]
DEAP = [2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 18, 19, 20, 22, 23, 24, 26, 27, 28, 31]
UNITS = {
    ds: [f"S{i:02d}" for i in range(1, n + 1)]
    for ds, n in (("openbmi", 54), ("ssvep_bench", 35), ("ssvep_beta", 70))
}
UNITS.update(
    mi=[f"A{i:02d}" for i in range(1, 10)],
    emotion=[f"sub{i:02d}" for i in DEAP],
    sleep=list(ODD_FOLDS),
    sleep_v1=[f"fold_{i:02d}" for i in range(1, 6)],
)
SINGLES = [f"{a}_{s:.1f}dB" for a in ARTIFACTS for s in SNR_10]
COMP = [f"EOG+EMG_{s:.1f}dB" for s in COMP_SNRS]
SIGNALS = ("cc", "rrmse", "delta_snr_db")
ERRORS = (KeyError, TypeError, ValueError, OSError, IndexError, AttributeError)
MATCH = "P1_CNNFormer"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def panels(ds, clean_only):
    """Decoder keys are explicit. No fallback to an unrelated reviewer panel."""
    ss = ds.startswith("ssvep")
    tasks = [ds + "_deep", ds + "_all"] if ss else [ds]
    for task in tasks:
        for prot in ["P1"] if clean_only else ["P1", "P2"]:
            prefix = "frozen_clean/none/" if prot == "P1" else "noise_augmented/none/"
            if ss:
                names = ["CNNFormer"]
                if prot == "P1":
                    names += ["SSVEPformer"] + (["FBCCA"] if task.endswith("_all") else [])
            elif ds == "emotion":
                prefix = "FC/" if prot == "P1" else "NA/"
                names = ["A_DC", "A_TS", "V_DC", "V_TS"]
            elif ds.startswith("sleep"):
                names = ["AttnSleep", "DeepSleepNet"]
            else:
                names = ["EEGNetRef", "IFNet"]
            yield (task, prot), [prefix + x for x in names]
    if ss and not clean_only:
        yield (tasks[0], MATCH), ["frozen_clean/none/CNNFormer"]


def check_sleep(scores, ids):
    # Verify the stored pooled fold macro F1, without treating persons as replicates.
    keys = [k for _, ks in panels("sleep", False) for k in ks]
    entries = [s[k] for s in scores for k in keys]
    banks = [v["cm_by_person"] for v in entries]
    persons = list(map(str, ids))
    require(all(set(b) == set(persons) for b in banks), "sleep person IDs")
    cm = np.asarray([[b[i] for i in persons] for b in banks])
    require(
        cm.shape == (len(entries), 2, 5, 5)
        and cm.dtype.kind in "iu"
        and np.all(cm >= 0)
        and cm.sum(axis=(-1, -2)).all(),
        "sleep counts",
    )
    f1 = stage_f1(cm.sum(axis=1)).mean(axis=1)
    require(np.all(abs(f1 - [v["macro_f1"] for v in entries]) < 1e-6), "sleep pooled F1")


def extract(d, ds, ckpt, candidate, cohort):
    ss = ds.startswith("ssvep")
    p = d["paradigms"]["cross_session"] if ds in ("mi", "openbmi") else d
    if ss:
        require(
            d["snr_calibration"] == "inband_8_80_only" and d["eval_dataset"] == ds,
            "SSVEP calibration/dataset",
        )
    if ds == "sleep_v1":
        require(d.get("snr_calibration", "nominal256") == "nominal256", "v1 calibration")
    if ckpt:
        require(d["checkpoint_artifact"] == ckpt and d["clean_only"], "clean checkpoint")
    pres = p["clean_preservation"]
    scores = [p["clean"], pres["metrics"] if ss else pres]
    sig = None
    if not ckpt:
        require(list(d["snr_grid"]) == list(SNR_10), "SNR grid")
        grid = p["inband_8_80" if ss else "conditions"]
        comp = p["composite_inband_8_80" if ss else "composite"]
        require(set(grid) == set(SINGLES) and set(comp) == set(COMP), "condition grid")
        scores += [
            source[k][side]
            for source, keys in ((grid, SINGLES), (comp, COMP))
            for k in keys
            for side in ("noisy", "denoised")
        ]
        if candidate:
            expected = {k for _, ks in panels(ds, False) for k in ks}
            if not all(expected.issubset(s) for s in scores):
                raise ValueError("incompatible decoder keys " + ",".join(sorted(scores[0])))
        if ds == "sleep":
            require(d["snr_calibration"] == "decoder100_v2", "sleep calibration")
            fold, ids = d["fold"], d["test_persons"]
            require(len(ids) == 2 and ids == sorted(set(ids)), "sleep persons")
            require(
                cohort.get(fold, ids) == ids
                and not any(set(ids) & set(v) for k, v in cohort.items() if k != fold),
                "sleep cohort",
            )
            check_sleep(scores, ids)
            cohort[fold] = ids
        field = "sig_inband" if ss else "sig"
        sig = np.array([[grid[k][field][q] for q in SIGNALS] for k in SINGLES], float)
        require(np.isfinite(sig).all(), "nonfinite signal")
        sig = sig.mean(axis=0)
    metric = "macro_f1" if ds.startswith("sleep") or ds == "emotion" else "balanced_accuracy"
    values = {}
    for key, keys in panels(ds, bool(ckpt)):
        # Preserve v21 JSON decoder order even for the three-way SSVEP mean.
        # Reordering sums can perturb absolute ties in the signed-rank test.
        required = set(keys)
        x = np.array([[s[k][metric] for k in s if k in required] for s in scores], float)
        require(x.shape == (len(scores), len(keys)), f"missing decoder for {key}")
        require(np.all((0 <= x) & (x <= 1)), "invalid score")
        # Pair 0 is clean, pairs 1..40 are singles, pairs 41..44 are composite.
        values[key] = (x.mean(axis=1) * 100).reshape(-1, 2)
    lat = float(p["latency_ms_per_epoch" if ds.startswith("sleep") else "latency_ms_per_trial"])
    require(np.isfinite(lat) and lat >= 0, "latency")
    return values, sig, lat, d["num_parameters"]


def windows():
    result = {}
    for ds in ("ssvep_bench", "ssvep_beta"):
        for uid in UNITS[ds]:
            f = META / ds / "cross_block" / uid / "manifest.json"
            meta = json.loads(f.read_bytes())
            split = meta["split_meta"]
            ident = split["cache_identity"]
            require(ident["subject"] == uid and ident["dataset"] == ds, "SSVEP split identity")
            result[ds, uid] = (float(meta["window_s"]), ident["n_time"] / split["sfreq"])
    return result


def sources():
    for tr, tag in list(TAGS.items()) + [(ZS, TAGS[ZS] + "_clean_" + a) for a in ARTIFACTS]:
        ckpt = tag.split("_clean_")[-1] if "_clean_" in tag else ""
        # Scan the active DEAP job last.
        for ds, folder in DIRS.items():
            v1 = ds == "sleep" and (tr == BL or bool(ckpt))
            candidate = tr == CL and ds == "ssvep_beta"
            path = RUN / (tag + ("_sleepcal100_v2" if ds == "sleep" and not v1 else "")) / folder
            if candidate:
                path = RUN.parent / "phase10_reviewer/classical_snr10_ssvep_p2full" / folder
            for m in CLASS if tr == CL else DEEP:
                if ds == "sleep" and m == "ASR":
                    continue
                yield tr, ("sleep_v1" if v1 else ds), m, path, ckpt, candidate


def collect():
    manifest, groups, cohort, blind = [], {}, {}, {}
    incompatible = False
    last = None
    for tr, ds, m, path, ckpt, candidate in sorted(sources(), key=lambda x: x[:2] == (BL, "emotion")):
        if last != path:
            print(datetime.now().isoformat(timespec="seconds"), path.parent.name, ds, flush=True)
            last = path
        files = sorted((path / m).glob("*.json"))
        ids = UNITS[ds]
        accepted, problems, complete = {}, defaultdict(list), 0
        for f in files:
            uid = f.stem
            try:
                require(uid in ids, "unexpected unit")
                d = json.loads(f.read_bytes())
                require(d.get("status") == "complete", "status=" + str(d.get("status")))
                complete += 1
                require(
                    d["model"] == m
                    and d["run_tag"] == path.parent.name
                    and d["fold" if ds.startswith("sleep") else "subject"] == uid,
                    "identity/run_tag",
                )
                if tr == BL:
                    a = d["checkpoint_artifact"]
                    require(a in ARTIFACTS and blind.setdefault(m, a) == a, "blind checkpoint varies")
                accepted[uid] = extract(d, ds, ckpt, candidate, cohort)
            except ERRORS as exc:
                problems[str(exc)].append(uid)
                if candidate and str(exc).startswith(("incompatible", "SSVEP", "SNR", "condition")):
                    incompatible = True
        missing = [u for u in ids if u not in accepted]
        calibration = {"sleep": "decoder100_v2", "sleep_v1": "v1 calibration"}.get(
            ds, "inband_8_80_only" if ds.startswith("ssvep") else ""
        )
        scope = "standard"
        if (
            not accepted
            and not files
            and (
                (ds == "ssvep_beta" and tr in (ZS, BL) and m in DEEP[:13])
                or (ds == "sleep_v1" and m in DEEP[13:])
                or (tr == BL and m == "EEGDfus" and ds != "emotion")
            )
        ):
            scope = "outside legacy panel"
        manifest.append(
            dict(
                run_dir=str(path.relative_to(RUN.parent)),
                model=m,
                track=tr,
                dataset=ds,
                calibration=calibration,
                ckpt=ckpt or (blind.get(m, "") if tr == BL else ""),
                actual_shards=len(files),
                expected_shards=len(ids),
                complete_shards=complete,
                n_units=len(accepted),
                missing_units=" ".join(missing),
                missing_files=" ".join(sorted(set(ids) - {f.stem for f in files})),
                scope=scope,
                issues=" | ".join(f"{msg} ({len(v)})" for msg, v in problems.items()),
            )
        )
        if accepted:
            groups[tr, ds, m, ckpt] = accepted
        if accepted and len({v[3] for v in accepted.values()}) != 1:
            manifest[-1]["issues"] += " inconsistent num_parameters"
    if incompatible:
        for m in CLASS:
            groups.pop((CL, "ssvep_beta", m, ""), None)
        for row in manifest:
            if row["track"] == CL and row["dataset"] == "ssvep_beta":
                row.update(
                    n_units=0, missing_units=" ".join(UNITS["ssvep_beta"]), scope="incompatible panel"
                )
    return manifest, groups


def inference(gains):
    lo, hi = bootstrap_ci(gains, n_boot=5000, seed=42)
    nz = gains[np.abs(gains) > 1e-12]
    p = float(wilcoxon(nz, alternative="two-sided")[1]) if len(nz) >= 5 else 1.0
    return dict(
        ci_lo_pp=round(lo, 2),
        ci_hi_pp=round(hi, 2),
        n_pos_units=int(sum(gains > 0)),
        wilcoxon_p=p,
        q_holm=None,
        holm_n=None,
    )


def adjust(rows):
    families = defaultdict(list)
    for row in rows:
        tr = row["track"]
        families[T2 if tr == CL else tr, row["task"], row["protocol"]].append(row)
    for family in families.values():
        for row, q in zip(family, holm_adjust([r["wilcoxon_p"] for r in family])):
            row.update(q_holm=q, holm_n=len(family))


def paired_cells(x, gains=None, curve=False):
    before, after = (x[:, i].copy().mean() for i in (0, 1))
    if gains is None:
        gains = x[:, 1] - x[:, 0]
    return dict(
        noisy_pct=round(float(before), 2),
        denoised_pct=round(float(after), 2),
        gain_pp=round(float(after - before if curve else gains.mean()), 2),
    )


def efficiency(tr, ds, m, ids, lat, params, win):
    if ds.startswith("ssvep"):
        score, full = np.array([win[ds, u] for u in ids]).T
    else:
        score = full = np.full(len(ids), dict(mi=4, openbmi=4, emotion=60, sleep=30)[ds])
    return dict(
        track=tr,
        dataset=ds,
        model=m,
        n_units=len(ids),
        num_parameters=params,
        latency_ms_per_trial=lat.mean(),
        duration_s=score.mean(),
        ms_per_eeg_s=(lat / score).mean(),
        denoise_duration_mean_s=full.mean(),
        denoise_duration_min_s=full.min(),
        denoise_duration_max_s=full.max(),
        ms_per_denoised_eeg_s=(lat / full).mean(),
    )


def aggregate(groups, win):
    summary, arts, curves, clean, eff, matched = [], [], [], [], [], []
    for (tr, ds, m, ckpt), by_id in groups.items():
        units, signals, lat, params = zip(*by_id.values())
        lat = np.array(lat)
        if len(set(params)) != 1:
            params = (None,)
        if tr in (T2, CL):
            eff.append(efficiency(tr, ds, m, by_id, lat, params[0], win))
        for task, prot in units[0]:
            x = np.stack([u[task, prot] for u in units])
            base = dict(
                track=tr,
                task=task,
                protocol=prot,
                model=m,
                family=MODEL_FAMILY.get(m, "Other"),
                n_units=len(x),
                target_units=len(UNITS[ds]),
            )
            cp = round(float((x[:, 0, 1] - x[:, 0, 0]).mean()), 2)
            if ckpt:
                clean.append(dict(**base, ckpt=ckpt, clean_pres_pp=cp))
                continue
            singles = x[:, 1:41].reshape(len(x), 4, 10, 2)
            pair = np.stack([x[:, 1:41, i].copy().mean(axis=1) for i in (0, 1)], axis=1)
            gains = pair[:, 1] - pair[:, 0]
            comp = x[:, 41:].mean(axis=1)
            # v21 averages within-cell differences for composite and artifact
            # gains. Subtracting two means instead can change half-cent ties.
            comp_gains = (x[:, 41:, 1] - x[:, 41:, 0]).mean(axis=1)
            art_gains = (singles[..., 1] - singles[..., 0]).mean(axis=2)
            cc, rr, delta = np.mean(signals, axis=0)
            row = dict(
                **base,
                clean_pct=round(float(x[:, 0, 0].mean()), 2),
                **paired_cells(pair),
                **inference(gains),
                clean_pres_pp=cp,
                comp_gain_pp=round(float(comp_gains.mean()), 2),
                comp_noisy_pct=round(float(comp[:, 0].mean()), 2),
                cc=round(float(cc), 4),
                rrmse=round(float(rr), 4),
                delta_snr_db=round(float(delta), 2),
                lat_ms=round(float(lat.mean()), 2),
                num_parameters=params[0],
            )
            if prot == MATCH:
                matched.append(row)
                continue
            summary.append(row)
            for a, cells, diffs in zip(
                (*ARTIFACTS, "clean", "EOG+EMG"),
                [*singles.transpose(1, 0, 3, 2).copy().mean(axis=3), x[:, 0], comp],
                [*art_gains.T, None, comp_gains],
            ):
                arts.append(dict(**base, artifact=a, **paired_cells(cells, diffs)))
            for s, cells in zip(SNR_10, singles.mean(axis=1).transpose(1, 0, 2)):
                curves.append(dict(**base, snr_db=s, **paired_cells(cells, curve=True)))
    adjust(summary)
    adjust(matched)
    idx = {(r["track"], r["task"], r["model"]): r for r in matched}
    for r in summary:
        ref = idx.get((r["track"], r["task"].replace("_all", "_deep"), r["model"]))
        r["matched_p1_cnnformer_gain_pp"] = ref["gain_pp"] if ref else None
    for r in matched:
        r["matched_p1_cnnformer_gain_pp"] = r["gain_pp"]
    matched += [r for r in summary if r["protocol"] == "P2" and r["task"].endswith("_deep")]
    return summary, arts, curves, clean, eff, matched


def ranks(summary):
    rows, stats = [], {}
    for size in (6, 5):
        tasks = TASKS[:size]
        for prot in ("P1", "P2"):
            table = {}
            for ds in tasks:
                sub = [
                    r
                    for r in summary
                    if r["track"] in (T2, CL) and r["task"] == ds and r["protocol"] == prot
                ]
                require(sub, f"missing leaderboard {ds} {prot}")
                for r, rank in zip(sub, rankdata([-t["gain_pp"] for t in sub], method="average")):
                    m = r["model"]
                    entry = table.setdefault(
                        m,
                        dict(
                            track="track2_ft+classical",
                            protocol=prot,
                            dataset_set=f"main{size}",
                            model=m,
                        ),
                    )
                    gap = r["clean_pct"] - r["noisy_pct"]
                    require(abs(gap) > 1e-6, "undefined CGR")
                    entry["gain_" + ds] = r["gain_pp"]
                    entry["rank_" + ds] = rank
                    entry["cgr_" + ds] = 100 * r["gain_pp"] / gap
            complete = []
            for row in table.values():
                have = [ds for ds in tasks if "gain_" + ds in row]
                row.update(
                    n_datasets=len(have), missing_datasets=",".join(t for t in tasks if t not in have)
                )
                for prefix, key in (
                    ("rank_", "avg_rank"),
                    ("gain_", "mean_gain_pp"),
                    ("cgr_", "mean_cgr_pct"),
                ):
                    row[key] = round(float(np.mean([row[prefix + t] for t in have])), 10)
                if have == tasks:
                    complete.append(row)
            ranked = sorted(table.values(), key=lambda r: (r["avg_rank"], r["model"]))
            rows.extend(ranked)
            chi, p = friedmanchisquare(*[[r["gain_" + ds] for ds in tasks] for r in complete])
            tau = {}
            for a, b in combinations(("avg_rank", "mean_cgr_pct", "mean_gain_pp"), 2):

                def best(key):
                    return [(-1 if key == "avg_rank" else 1) * r[key] for r in ranked]

                t, prob = kendalltau(best(a), best(b), variant="b")
                tau[a + "_vs_" + b] = dict(tau_b=float(t), p_value=float(prob))
            stats[f"main{size}_{prot}"] = dict(
                tasks=tasks,
                track="track2_ft+classical",
                friedman=dict(
                    n_models=len(complete),
                    models=[r["model"] for r in complete],
                    chi2=float(chi),
                    df=len(complete) - 1,
                    p_value=float(p),
                ),
                kendall_n_models=len(ranked),
                kendall_tau_b=tau,
            )
    return rows, stats


def secondary(summary):
    groups = defaultdict(list)
    idx = {}
    for r in summary:
        if r["protocol"] == "P1" and r["model"] in DEEP:
            groups[r["track"], r["task"]].append(r)
            idx[r["track"], r["task"], r["model"]] = r
    corr, compare = [], []
    for (tr, task), sub in groups.items():
        for metric in SIGNALS:
            rho, p = (None, None)
            if len(sub) >= 3:
                rho, p = spearmanr([r[metric] for r in sub], [r["gain_pp"] for r in sub])
            corr.append(
                dict(
                    track=tr,
                    protocol="P1",
                    task=task,
                    metric=metric,
                    n_models=len(sub),
                    spearman_rho=rho,
                    p_value=p,
                )
            )
        if tr != BL:
            continue
        for b in sub:
            m = b["model"]
            if not all((t, task, m) in idx for t in (BL, ZS, T2)):
                continue
            row = dict(model=m, task=task, protocol="P1")
            for t in (BL, ZS, T2):
                for k in ("n_units", "gain_pp", "clean_pres_pp"):
                    row[t + "_" + k] = idx[t, task, m][k]
            compare.append(row)
    return corr, compare


def coverage(summary):
    lines = ["|任务|T2|Oracle|Blind|Classical|", "|---|---:|---:|---:|---:|"]
    for task in UNITS:
        for key in [task + "_deep", task + "_all"] if task.startswith("ssvep") else [task]:
            cells = []
            for tr in (T2, ZS, BL, CL):
                n = [
                    r["n_units"]
                    for r in summary
                    if r["protocol"] == "P1" and r["task"] == key and r["track"] == tr
                ]
                cells.append(
                    f"{len(n)} × {min(n)}" + (f"–{max(n)}" if min(n) != max(n) else "") if n else "—"
                )
            lines.append("|" + "|".join([key, *cells]) + "|")
    return "\n".join(lines)


def report(summary, man, started):
    deap = [r for r in man if r["track"] == BL and r["dataset"] == "emotion"]
    total = sum(r["n_units"] for r in deap)
    done = sum(r["n_units"] == 20 for r in deap)
    details = ", ".join(f"{r['model']} {r['n_units']}/20" for r in deap if r["n_units"])
    problems = Counter(r["issues"] for r in man if r["issues"])
    notes = [f"- {n} 个目录 × 方法组合，{msg}" for msg, n in problems.items()]
    issues = [
        r
        for r in man
        if r["missing_units"]
        and r["scope"] == "standard"
        and not (r["track"] == BL and r["dataset"] == "emotion")
    ]
    for r in issues:
        notes.append(f"- {r['run_dir']}/{r['model']} 可用 {r['n_units']}/{r['expected_shards']}")
    beta = [r for r in man if r["dataset"] == "ssvep_beta" and r["track"] == CL]
    beta_n = sum(r["n_units"] for r in beta)
    return f"""# TED-Bench v3 论文聚合

扫描区间（UTC） {started} 至 {datetime.now(timezone.utc).isoformat(timespec='seconds')}。
在项目根目录运行 `nice -n 19 python3 scripts/phase10_reviewer/aggregate_v30_paper.py`。
单进程、数值库单线程、GPU 不可见，只读原始 JSON 和 SSVEP split 元数据。每次重新扫描并覆盖同名表，进行中的分片以本轮枚举且成功校验的文件为准。NumPy {np.__version__}，SciPy {scipy.__version__}。

## 覆盖（方法数 × 每方法实际单元数，P1/P2 共用单元）

{coverage(summary)}

DEAP blind {'已完成' if done==19 else '尚未覆盖全部 DEEP19'}，按 19 个候选方法计 {total}/380，{done} 个满 20 人。{details}。
19 是候选上限，18 个方法对应 360 个单元。旧版 blind_grid 的方法列表不含 EEGDfus，分母不代表已排队的任务数。
缺失方法不补零。manifest 中 expected_shards 是该数据集每方法的完整单元数，actual_shards 是 JSON 文件数，complete_shards 仅查状态，n_units 为最终采用数。missing_units 包含未通过校验的单元，missing_files 只列磁盘缺失。outside legacy panel 表示原实验面板未包含的组合。

## 输入与边界

- 以 v21 基准和配对统计为准。沿用 13 个深度方法，增加 {', '.join(DEEP[13:])}。新方法没有 v21 family 映射，沿用 Other。仅按白名单访问，排除 DenoFlow_1D、DenoFlow_MC、E4D 和 TaskEEGDiT。ASR 无单通道 Sleep。T2 为 clean-reg FT，T1 为分伪影 oracle，blind 使用每模型固定的源域所选 ckpt。
- Sleep 主结果用 decoder100_v2 的 100 Hz 校准，奇数折 01–29。核对每折两人的混淆矩阵及折间互斥，先合并计数再算五类 macro-F1，15 折等权。blind 的 12 个旧模型和四个 clean 运行的 13 个旧模型均为 nominal256 的 01–05 折，分别标为 sleep_v1 和 v1 calibration。另列 v30_sleep_v1_blind.csv，跨轨比较不混用两个版本。
- SSVEP 新增 Benchmark-40→BETA。BETA 的 oracle、blind 和 clean 仅有新增六种。classical 候选来自 phase10_reviewer/classical_snr10_ssvep_p2full，要求 inband_8_80_only、完整 10 SNR 及 v21 同名解码器。{sum(r['actual_shards'] for r in beta)} 份中采用 {beta_n} 份。{'面板键不兼容，缺 P1 和指定 P2，不用双解码器 P2 替代，留空。' if any(r['scope']=='incompatible panel' for r in beta) else '按 manifest 记录采用。'}
- MI/OpenBMI 使用 cross_session 的 EEGNetRef、IFNet balanced_accuracy，Sleep 用 AttnSleep、DeepSleepNet macro_f1。P1/P2 分别读 frozen_clean/none 和 noise_augmented/none。DEAP 读 FC/NA 各 A_DC、A_TS、V_DC、V_TS 四个 macro_f1，按人等权。
- SSVEP 用 inband_8_80 和 sig_inband。Deep 的 P1 平均 CNNFormer 和 SSVEPformer 的 balanced_accuracy，All 再加入 FBCCA。P2 只取 noise_augmented/none/CNNFormer，两个 task 的 P2 相同。v30_ssvep_matched.csv 将 frozen_clean/none/CNNFormer 单独和 P2 配对展示，每方向只列一次，匹配 P1 单独校正。
- 每个单元先平均解码器，再平均 EOG、EMG、ECG、motion × −7 到 +2 dB 共 40 格，再对人或折等权平均。gain_pp 为去噪减带噪，clean_pres_pp 为处理后干净输入减原干净输入。EOG+EMG 仅用 −5、−2、0、+2 dB。per_artifact 的 clean 行 noisy_pct 指原干净分数。曲线每个 SNR 先在单元内平均四种伪影。信号指标沿用 v21 单伪影均值。空值为无数据或不适用。
- clean_ckpt_sensitivity 只读四个 clean-only 运行的 P1。blind_vs_oracle 仅取三轨都有的同版本模型和任务，各列保留本轨实际样本数，部分覆盖的 DEAP 不是同人配对比较。
- 效率取 T2 或对应 classical 的原始耗时，Sleep 按 epoch，参数空白表示原分片无参数计数。MI/OpenBMI 4 s，DEAP 60 s，Sleep 30 s。SSVEP JSON 未存时长，按 v21 load_ssvep_subject_bundle 的同一 results_ssvep_artifact_eval_win1p0/<dataset>/cross_block/<subject>/manifest.json 核对。ms_per_eeg_s 沿用 1 s 打分窗。计时实际覆盖整个 X_test，ms_per_denoised_eeg_s 另按每人 n_time/sfreq 归一后平均（Benchmark 35×6 s，BETA 15×3 s、55×4 s）。

## 推断与排名

- 配对单元增益使用 compute_v21_stats 的 5,000 次 percentile bootstrap，RandomState(42)，95% CI。旧 aggregate_v21_benchmark 默认 2,000 次，区间可能不同。正增益严格大于零。双侧 Wilcoxon 排除绝对值 ≤1e−12，少于 5 个非零差值时 p=1。Holm 按任务、协议及轨道校正，T2 与 classical 合并，holm_n 为实际方法数。p、q 保留精度。
- 复用 compute_rank_cgr 口径，按已发表精度（分数和增益两位、CC/RRMSE 四位）计算排名、CGR 与相关。main6 包括 MI、OpenBMI、DEAP、Sleep v2、两方向 SSVEP Deep，main5 去掉 BETA。每数据集增益降序并列取中秩，CGR 为 100 × gain_pp / (clean_pct − noisy_pct)。按可用数据集等权，缺项列入 missing_datasets。Friedman 只含覆盖全部数据集的方法。Kendall τb 对所有可用方法比较，平均秩取负使三项均越高越优。Spearman 仅用深度方法，各轨 P1 分开，n_models 标识实际覆盖。
- 在有效分片中要求全网格、指定键和有限分数，不以残缺格子凑均值。以下按目录和方法汇总校验问题，逐项见 manifest_completeness.csv。

{chr(10).join(notes) or '未发现额外异常。'}
"""


def main():
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    win = windows()
    man, groups = collect()
    print("Validated", sum(len(v) for v in groups.values()), "shards", flush=True)
    summary, arts, curves, clean, eff, matched = aggregate(groups, win)
    rank, stats = ranks(summary)
    corr, compare = secondary(summary)
    files = dict(
        v30_summary_all=summary,
        v30_per_artifact=arts,
        v30_snr10_curves=curves,
        v30_rank_cgr=rank,
        v30_signal_task_spearman=corr,
        v30_clean_ckpt_sensitivity=clean,
        v30_blind_vs_oracle=compare,
        v30_efficiency=eff,
        manifest_completeness=man,
        v30_ssvep_matched=matched,
        v30_sleep_v1_blind=[r for r in summary if r["task"] == "sleep_v1"],
    )
    require(len(summary) * 10 == len(curves) and len(summary) * 6 == len(arts), "derived table size")
    require(
        len({(r["track"], r["task"], r["protocol"], r["model"]) for r in summary}) == len(summary),
        "duplicate summary",
    )
    md = report(summary, man, started)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent, prefix=".v30-") as tmp:
        work = Path(tmp)
        for name, rows in files.items():
            require(rows, f"no data in {name}")
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with (work / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in rows:
                    w.writerow(
                        {
                            k: None if isinstance(v, float) and not np.isfinite(v) else v
                            for k, v in r.items()
                        }
                    )
        (work / "v30_stats.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (work / "README_v30.md").write_text(md, encoding="utf-8")
        for f in work.iterdir():
            f.replace(OUT / f.name)
    print(OUT)
    print(coverage(summary))
    print(next(line for line in md.splitlines() if line.startswith("DEAP blind")))
    print(md.split("manifest_completeness.csv。")[-1].strip())


if __name__ == "__main__":
    main()

"""Compare one homogeneous v3 plugin run with the frozen paper table."""

import csv
import json
from pathlib import Path
from statistics import fmean

from scipy.stats import rankdata

from ..evaluation.v3 import SCHEMA, DEFAULT_GRID, gain
from ..evaluation.v3_data import SPEC, COHORTS, units, ART

TASKS = dict(zip(COHORTS, ("mi", "openbmi", "emotion", "sleep", "ssvep_bench_deep", "ssvep_beta_deep")))
METRICS = ("tug_pp", "cgr_pct", "delta_clean_pp", "cc", "rrmse", "delta_snr_db", "composite_tug_pp")


def reference():
    file = Path(__file__).with_name("v30_summary_all.csv")
    with file.open(encoding="utf8", newline="") as f:
        return {
            (r["task"], r["track"], r["protocol"].lower(), r["model"]): r for r in csv.DictReader(f)
        }


def read_units(root):
    groups = {}
    signature = None
    for p in sorted(root.glob("*/*.json")):
        row = json.loads(p.read_text(encoding="utf8"))
        if not isinstance(row, dict) or row.get("schema") != SCHEMA:
            continue
        c, u = row["cohort"], row["unit"]
        key = [
            row[k]
            for k in (
                "protocol_version",
                "model",
                "evaluation_mode",
                "track",
                "synthetic",
                "snr_grid",
                "decoders",
            )
        ]
        key.append(row.get("plugin_sha256"))
        if signature is not None and signature != key:
            raise ValueError("Mixed models, modes, grids or protocols. Report each run separately.")
        signature = key
        if (
            key[0] != SPEC["version"]
            or c not in COHORTS
            or u not in units(c)
            or u in groups.setdefault(c, {})
            or set(row["metrics"]) != set(row["decoders"])
        ):
            raise ValueError(f"Invalid or duplicate shard {p.name}")
        expected = {(a, s) for a in ART for s in row["snr_grid"]}
        expected.update(("EOG+EMG", s) for s in SPEC["snr_grids"]["EOG+EMG"])
        if (
            len(row["conditions"]) != len(expected)
            or {(r["artifact"], r["snr_db"]) for r in row["conditions"]} != expected
        ):
            raise ValueError("Incomplete condition grid")
        groups[c][u] = row
    if not groups:
        raise ValueError("No cohort/unit shards found")
    return signature, groups


def summarize(records, arm):
    def avg(k):
        return fmean(r["metrics"][arm][k] for r in records)

    scores = gain(avg("clean_pct"), avg("noisy_pct"), avg("denoised_pct"))
    scores.update({k: avg(k) for k in ("delta_clean_pp", "composite_tug_pp")})
    scores.update({k: fmean(r["signal"][k] for r in records) for k in ("cc", "rrmse", "delta_snr_db")})
    return scores


def paper_scores(r):
    if not r:
        return dict.fromkeys(METRICS)
    gap = float(r["clean_pct"]) - float(r["noisy_pct"])
    tug = float(r["gain_pp"])
    return dict(
        tug_pp=tug,
        cgr_pct=100 * tug / gap if abs(gap) > 1e-6 else None,
        delta_clean_pp=float(r["clean_pres_pp"]),
        composite_tug_pp=float(r["comp_gain_pp"]),
        **{k: float(r[k]) for k in ("cc", "rrmse", "delta_snr_db")},
    )


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def report(root, out):
    (version, model, mode, track, fake, grid, arms, plugin_hash), groups = read_units(Path(root))
    ref = reference()
    tr = (
        "track2_ft"
        if mode == "track2_finetune"
        else ("track1b_blind" if track == "blind" else "track1_zs")
    )
    note = (
        "Synthetic probes. No paper rank."
        if fake
        else "Custom training on Track 2 splits. The optimizer and budget are plugin-specific. Reference ranks only."
        if tr == "track2_ft"
        else "Zero-shot reference comparison. The plugin is evaluated without fitting."
    )
    labels = {
        "track1b_blind": "Zero-shot · Blind",
        "track1_zs": "Zero-shot · Oracle",
        "track2_ft": "Track 2",
        "classical": "Classical",
        "custom": "Custom",
    }
    setting = f"Track 2 fine-tuning · {track.title()}" if tr == "track2_ft" else labels[tr]
    lines = [
        "# TED-Bench comparison",
        "",
        f"**{model}** · {setting}",
        "",
        note,
        "",
        "TUG and Δclean use percentage points. CGR is a percentage. Ranks use single-artifact TUG. "
        "A dash denotes an unavailable value. Partial runs and modified grids receive no custom rank. "
        "Classical methods are shared references. The SSVEP panel uses learned decoders.",
        "",
    ]
    rows, summary = [], []
    for c, by_unit in groups.items():
        records = list(by_unit.values())
        for arm in arms:
            eligible = not fake and grid == DEFAULT_GRID and len(records) == len(units(c))
            common = dict(
                cohort=c,
                decoder=arm,
                protocol_version=version,
                run_synthetic=fake,
                comparison="reference_only",
                target_units=len(units(c)),
            )
            custom = dict(
                **common,
                model=model,
                source="custom",
                row_source="custom_run",
                evaluation_mode=mode,
                track=track,
                synthetic=fake,
                plugin_sha256=plugin_hash,
                n_units=len(records),
                rank=None,
                **summarize(records, arm),
            )
            table = [custom]
            for family, names in SPEC["methods"].items():
                origin = "classical" if family == "classical" else tr
                for name in names:
                    r = ref.get((TASKS[c], origin, arm, name))
                    table.append(
                        dict(
                            **common,
                            model=name,
                            source=origin,
                            row_source="paper_reference",
                            evaluation_mode="classical" if origin == "classical" else mode,
                            track=track if origin in ("track1b_blind", "track1_zs") else origin,
                            synthetic=False,
                            plugin_sha256=None,
                            n_units=int(r["n_units"]) if r else 0,
                            rank=None,
                            **paper_scores(r),
                        )
                    )
            ranked = [
                r
                for r in table
                if r["tug_pp"] is not None
                and r["n_units"] == len(units(c))
                and (r is not custom or eligible)
            ]
            if eligible and not any(r["source"] == tr for r in ranked):
                ranked.remove(custom)
            for r, rank in zip(ranked, rankdata([-round(r["tug_pp"], 2) for r in ranked])):
                r["rank"] = float(rank)
            lines += [
                f"## {c} · {arm.upper()} · {len(records)}/{len(units(c))} units",
                "",
                "| Model | Source | Units | Rank | TUG | CGR | Δclean | CC | RRMSE | ΔSNR (dB) | Composite TUG |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in table:
                lines.append(
                    f"| {r['model']} | {labels[r['source']]} | {r['n_units']} | "
                    + " | ".join(fmt(r[k]) for k in ("rank", *METRICS))
                    + " |"
                )
            lines.append("")
            rows.extend(table)
            summary.append(
                dict(
                    **custom,
                    rank_pool=len(ranked),
                    latency_ms_per_trial=fmean(r["latency_ms_per_trial"] for r in records),
                    num_parameters=records[0]["num_parameters"],
                )
            )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = out / "custom_leaderboard_comparison"
    base.with_suffix(".md").write_text("\n".join(lines), encoding="utf8")
    with base.with_suffix(".csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    base.with_suffix(".json").write_text(json.dumps(rows, allow_nan=False, indent=2), encoding="utf8")
    (out / "custom_leaderboard_summary.json").write_text(
        json.dumps(dict(note=note, panels=summary), allow_nan=False, indent=2), encoding="utf8"
    )
    print(f"{len(summary)} panels, {len(rows)} comparison rows. {note}")
    return 0

"""Dataset-wise rankings and clean-gap recovery for the published v2.1 summary."""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau

TASKS = ("mi", "openbmi", "emotion", "sleep", "ssvep_deep")
MAIN = ("track2_ft_snr10_cleanreg", "classical_snr10")
ZS = ("track1_zs_snr10",)
FINAL = Path(__file__).resolve().parents[2] / "leaderboard/v21_snr10_final"


def leaderboard(summary, tracks, protocol, gain):
    rows = summary.loc[summary.track.isin(tracks) & summary.task.isin(TASKS)
                       & (summary.protocol == protocol)].copy()
    gaps = rows.clean_pct - rows.noisy_pct
    if gaps.eq(0).any():
        raise ValueError("Undefined CGR for a zero clean-to-noisy gap")
    rows["cgr"] = 100 * rows[gain] / gaps
    gains = rows.pivot(index="model", columns="task", values=gain).reindex(columns=TASKS)
    ranks = gains.rank(method="average", ascending=False)
    cgr = rows.pivot(index="model", columns="task", values="cgr").reindex(columns=TASKS)
    result = pd.concat([gains.add_prefix("gain_"), ranks.add_prefix("rank_"),
                        cgr.add_prefix("cgr_")], axis=1)
    result["n_datasets"] = gains.count(axis=1)
    result["missing_datasets"] = gains.isna().apply(lambda r: ",".join(r.index[r]), axis=1)
    result["avg_rank"] = ranks.mean(axis=1)
    result["mean_cgr_pct"] = cgr.mean(axis=1)
    # Input gains are published to 0.01 pp. Remove floating-point pseudo-ties.
    result["mean_gain_pp"] = gains.mean(axis=1).round(10)
    result["mean_clean_pp"] = rows.groupby("model").clean_pres_pp.mean()
    result = result.sort_values(["avg_rank", "model"])
    return result, gains.dropna()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=FINAL / "v21_summary_all.csv")
    p.add_argument("--out-dir", type=Path, default=FINAL)
    args = p.parse_args()
    summary = pd.read_csv(args.summary)
    frames = []
    lines = ["# Dataset-level leaderboard agreement", "",
             "Each dataset has equal weight. Rank 1 is best, with average ranks for ties. "
             "ASR lacks sleep and its means span four datasets. Friedman uses only methods "
             "present on all five datasets and reports the asymptotic chi-square p-value. Kendall τ-b compares best-first orderings of "
             "all available methods, including ASR where applicable.", "",
             "CGR uses the published dataset means, 100 × gain / (clean_pct − noisy_pct). "
             "The composite sensitivity substitutes comp_gain_pp in the numerator and uses "
             "the same single-artifact reference gap from the summary CSV.", ""]
    for track, keys, prot, gain in [
        ("main", MAIN, "P1", "gain_pp"), ("main", MAIN, "P2", "gain_pp"),
        ("track1_zs_snr10", ZS, "P1", "gain_pp"), ("main", MAIN, "P1", "comp_gain_pp"),
    ]:
        table, complete = leaderboard(summary, keys, prot, gain)
        frames.append(table.assign(track=track, protocol=prot, gain_column=gain))
        chi, pval = friedmanchisquare(*complete.to_numpy())
        lines.extend([f"## {track} · {prot} · {gain}", "",
                      f"Friedman χ²({len(complete)-1}) = {chi:.5f}, p = {pval:.5g} "
                      f"({len(complete)} methods, {len(TASKS)} datasets).", ""])
        order = table[["avg_rank", "mean_cgr_pct", "mean_gain_pp"]].copy()
        order.avg_rank *= -1
        for a, b in combinations(order, 2):
            tau, prob = kendalltau(order[a], order[b])
            lines.append(f"- {a} vs {b}, τ-b = {tau:.5f}, p = {prob:.5g}")
        lines.append("")
        if (track, prot, gain) == ("main", "P1", "gain_pp"):
            print(table[["n_datasets", "avg_rank", "mean_cgr_pct", "mean_gain_pp"]].to_string(
                float_format=lambda x: f"{x:.3f}"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(args.out_dir / "v21_rank_cgr.csv", float_format="%.10g")
    (args.out_dir / "v21_rank_cgr_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

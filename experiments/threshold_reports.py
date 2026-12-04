"""Reports for the NFR threshold-tightening ablation.

The question: how does each algorithm perform as the NFR thresholds are tightened, with
everything else held fixed? A tightening factor f moves every threshold towards "harder to
satisfy" in its NFR's own direction - MON1 (active links, maximised) to base/f, MON2
(bandwidth) and MON3 (time to write), both minimised, to base*f. See run_ablation.py.

The study is whatever (scenario, arm) combinations were run at some f != 1; their f = 1
rows come from the main grid, which is the same cell. Called from analyse.py, which writes:

  threshold_response.txt  every metric against f, per arm, mean (sd) over seeds: each
                          NFR's time average with its verdict against that f's threshold,
                          the analytic always-MST / always-RT means, and the RT shares
                          that meet all three on average at each f
  threshold_mixture.txt   the mixture-line residual of the time averages at every f. The
                          check that each run used its factor's thresholds is the recorded
                          thr_* columns (run_ablation.check_recorded_thresholds)
  threshold_paired.txt    CRN-paired differences at each f (learning vs static, smile vs
                          Bayes, lambda=2 vs lambda=0), 95% t-intervals, and whether the
                          gap changes between f = 1 and the tightest level

Every NFR is judged on the run's time average (mean over all timesteps) against the
threshold, never on a per-step pass/fail tally.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Importable from charts/ too, where experiments/ is not on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import truth  # noqa: E402

# Time averages, in NFR order: (column, op, digits).
MEAN_METRICS = {"mean_links": (0, ">=", 1), "mean_bw": (1, "<=", 0), "mean_ttw": (2, "<=", 0)}
THRESHOLD_COLUMNS = ["thr_links", "thr_bw", "thr_ttw"]
PAIRED_METRICS = list(MEAN_METRICS) + ["rt_share"]
# joint_avg_met averages to the fraction of runs whose time averages meet all three NFRs.
RESPONSE_METRICS = list(MEAN_METRICS) + ["joint_avg_met", "rt_share", "mean_abs_qgap"]

# Two-sided 95% t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 12: 2.179, 14: 2.145, 19: 2.093, 24: 2.064, 29: 2.045}


def t95(df: int) -> float:
    if df in _T95:
        return _T95[df]
    smaller = [k for k in _T95 if k <= df]
    return _T95[max(smaller)] if smaller else math.nan


def study_rows(all_rows: list[dict]) -> list[dict]:
    """Rows of every (scenario, arm) that was run at some tightened factor, at every factor."""
    combos = {(r["scenario"], r["arm"]) for r in all_rows if abs(r["threshold_factor"] - 1.0) > 1e-9}
    return [r for r in all_rows if (r["scenario"], r["arm"]) in combos]


def _factors(rows: list[dict]) -> list[float]:
    return sorted({r["threshold_factor"] for r in rows}, reverse=True)


def _mean_sd(values) -> tuple[float | None, float | None]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None, None
    return statistics.fmean(clean), (statistics.stdev(clean) if len(clean) > 1 else 0.0)


def _ci(differences: list[float]) -> tuple[float | None, float | None, int]:
    """Mean and 95% t half-width of paired differences."""
    n = len(differences)
    if n == 0:
        return None, None, 0
    mean = statistics.fmean(differences)
    if n == 1:
        return mean, math.nan, 1
    return mean, t95(n - 1) * statistics.stdev(differences) / math.sqrt(n), n


def _digits(metric: str) -> int:
    return MEAN_METRICS[metric][2] if metric in MEAN_METRICS else 3


def _ci_text(mean: float | None, half: float | None, width: int = 15, digits: int = 3) -> str:
    if mean is None:
        return "-".rjust(width)
    star = "*" if half is not None and math.isfinite(half) and abs(mean) > half else " "
    return f"{mean:+.{digits}f}±{half:.{digits}f}{star}".rjust(width)


def _threshold(group_rows: list[dict], factor: float, index: int) -> float:
    """The threshold these runs were scored against: recorded, else derived from f."""
    recorded = {r.get(THRESHOLD_COLUMNS[index]) for r in group_rows} - {None}
    if len(recorded) == 1:
        return float(recorded.pop())
    return truth.thresholds_for_factor(factor)[index]


def _meets(value: float, threshold: float, op: str) -> bool:
    return value >= threshold if op == ">=" else value <= threshold


def _threshold_header(factors: list[float]) -> list[str]:
    from run_ablation import threshold_percentages
    lines = ["Thresholds at each factor (percent of capacity -> absolute):"]
    for factor in factors:
        link, bw, ttw = threshold_percentages(factor)
        a1, a2, a3 = truth.absolute_thresholds((link, bw, ttw))
        lines.append(f"  f={factor:<6g} links >= {link:6.2f}% ({a1:6.1f})   "
                     f"bandwidth <= {bw:5.2f}% ({a2:6.0f})   time to write <= {ttw:5.2f}% ({a3:6.0f} ms)")
    return lines


def _band_lines(scenario: int, factors: list[float]) -> list[str]:
    lines = [f"RT shares whose expected time averages meet all three NFRs (scenario {scenario}):"]
    for factor in factors:
        band = truth.feasible_band(scenario, factor)
        lines.append(f"  f={factor:<6g} " + (f"{band[0]:.3f} to {band[1]:.3f}" if band
                                                else "none: no policy can meet all three on average"))
    return lines


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

def response_report(rows: list[dict]) -> str:
    from analyse import arm_sort_key
    factors = _factors(rows)
    lines = ["NFR threshold tightening: response per arm, mean (sd) over seeds", "",
             "NFR columns are each run's time average; Y/n = whether the mean meets that f's",
             "threshold. joint_avg_met = share of runs whose time averages meet all three.", ""]
    lines += _threshold_header(factors)
    lines.append("")

    by_scenario: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)

    for scenario in sorted(by_scenario):
        subset = by_scenario[scenario]
        arms = sorted({r["arm"] for r in subset}, key=arm_sort_key)
        lines += _band_lines(scenario, factors)
        lines.append("")
        for metric in RESPONSE_METRICS:
            lines.append(f"-- scenario {scenario}: {metric} --")
            lines.append(f"{'arm':22s} " + " ".join(f"{'f=' + format(f, 'g'):>15s}" for f in factors))
            digits = _digits(metric)
            for arm in arms:
                parts = []
                for factor in factors:
                    group_rows = [r for r in subset
                                  if r["arm"] == arm and abs(r["threshold_factor"] - factor) < 1e-9]
                    mean, sd = _mean_sd([r[metric] for r in group_rows])
                    if mean is None:
                        parts.append("-".rjust(15))
                        continue
                    text = f"{mean:.{digits}f} ({sd:.{digits}f})"
                    if metric in MEAN_METRICS:
                        index, op, _ = MEAN_METRICS[metric]
                        threshold = _threshold(group_rows, factor, index)
                        text += " Y" if _meets(mean, threshold, op) else " n"
                    parts.append(text.rjust(15))
                lines.append(f"{arm:22s} " + " ".join(parts))
            if metric in MEAN_METRICS:
                index, _, _ = MEAN_METRICS[metric]
                lines.append(f"{'threshold':22s} " + " ".join(
                    f"{truth.thresholds_for_factor(f)[index]:.{digits}f}".rjust(15) for f in factors))
                for action in ("mst", "rt"):
                    ref = truth.means(scenario)[action][index]
                    lines.append(f"{'analytic always-' + action:22s} "
                                 + " ".join(f"{ref:.{digits}f}".rjust(15) for _ in factors))
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mixture line at every factor
# ---------------------------------------------------------------------------

def mixture_report(rows: list[dict]) -> str:
    from analyse import arm_sort_key
    lines = [
        "Mixture-line check at every threshold factor (time averages)",
        "",
        "Residual = observed time average / (RT share x always-RT mean + (1 - RT share) x",
        "always-MST mean) - 1. The monitorables do not depend on the thresholds, so this",
        "checks the environment side at every f; tightening only moves the verdicts.",
        "",
        f"{'f':>6s} {'scen':>4s} {'arm':22s} {'RT share':>8s} "
        f"{'links obs/pred':>15s} {'bandwidth obs/pred':>19s} {'write obs/pred':>15s} {'worst':>7s}",
    ]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["threshold_factor"], row["scenario"], row["arm"])].append(row)

    worst_all, worst_where = 0.0, ""
    for key in sorted(groups, key=lambda k: (-k[0], k[1], arm_sort_key(k[2]))):
        factor, scenario, arm = key
        group = groups[key]
        means = truth.means(scenario)
        share, _ = _mean_sd([r["rt_share"] for r in group])
        if share is None:
            continue
        parts = [f"{factor:>6g}", f"{scenario:>4d}", f"{arm:22s}", f"{share:8.3f}"]
        worst = 0.0
        for metric, (index, _, _) in MEAN_METRICS.items():
            observed, _ = _mean_sd([r[metric] for r in group])
            predicted = share * means["rt"][index] + (1 - share) * means["mst"][index]
            width = 19 if index == 1 else 15
            if observed is None:
                parts.append("-".rjust(width))
                continue
            parts.append(f"{observed:.0f}/{predicted:.0f}".rjust(width))
            worst = max(worst, abs(observed / predicted - 1))
        parts.append(f"{100 * worst:6.2f}%")
        lines.append(" ".join(parts))
        if worst > worst_all:
            worst_all, worst_where = worst, f"f={factor:g}, scenario {scenario}, {arm}"

    lines.append("")
    lines.append(f"Largest residual: {100 * worst_all:.2f}% ({worst_where})")
    lines.append("A 1000-step time average has a standard error of about 1% of the mean, so")
    lines.append("residuals up to ~2-3% are seed noise. Much larger means the pipeline is wrong.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------

def _comparisons(rows: list[dict]) -> list[tuple[str, str, str]]:
    """(label, arm, reference arm) pairs that exist in the study."""
    arms = {r["arm"] for r in rows}
    out: list[tuple[str, str, str]] = []
    lambdas = sorted({r["lambda"] for r in rows if not r.get("baseline")}, key=float)
    learnings = [l for l in ["bayes", "smile-CC", "smile-BF", "smile-MIP"]
                 if any(r["learning"] == l for r in rows)]
    for lam in lambdas:
        for learning in learnings:
            arm, ref = f"{learning} lam={lam}", f"static lam={lam}"
            if arm in arms and ref in arms:
                out.append((f"{learning} - static, lam={lam}", arm, ref))
    for lam in lambdas:
        for learning in learnings:
            if learning == "bayes":
                continue
            arm, ref = f"{learning} lam={lam}", f"bayes lam={lam}"
            if arm in arms and ref in arms:
                out.append((f"{learning} - bayes, lam={lam}", arm, ref))
    if len(lambdas) >= 2:
        low, high = lambdas[0], lambdas[-1]
        for learning in ["static"] + learnings:
            arm, ref = f"{learning} lam={high}", f"{learning} lam={low}"
            if arm in arms and ref in arms:
                out.append((f"{learning}: lam={high} - lam={low}", arm, ref))
    return out


def paired_report(rows: list[dict]) -> str:
    factors = _factors(rows)
    lines = [
        "CRN-paired differences under threshold tightening",
        "",
        "Each cell is mean difference (arm - reference) +/- 95% t half-width over seeds, paired",
        "on (factor, scenario, seed): both runs saw the identical environment, so the",
        "difference isolates the algorithm. '*' marks an interval that excludes 0. The last",
        f"column is the change in that difference from f=1 to the tightest level (f={factors[-1]:g}),",
        "paired by seed: '*' there means the gap between the two arms genuinely moves as",
        "the constraints tighten, which is the question this ablation asks.",
        "",
    ]
    unpaired = [r for r in rows if str(r.get("crn", "")).lower() != "true"]
    if unpaired:
        lines += [f"WARNING: {len(unpaired)} row(s) ran without CRN; these intervals assume pairing.", ""]

    index = {(r["threshold_factor"], r["scenario"], r["seed"], r["arm"]): r for r in rows}
    scenarios = sorted({r["scenario"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    comparisons = _comparisons(rows)
    loosest, tightest = factors[0], factors[-1]

    def differences(factor, arm, ref, metric) -> dict[tuple[int, int], float]:
        out = {}
        for s in scenarios:
            for seed in seeds:
                a = index.get((factor, s, seed, arm))
                b = index.get((factor, s, seed, ref))
                if a and b and a[metric] is not None and b[metric] is not None:
                    out[(s, seed)] = a[metric] - b[metric]
        return out

    for metric in PAIRED_METRICS:
        digits = _digits(metric)
        lines.append(f"-- {metric} --")
        header = f"{'comparison':34s} " + " ".join(f"{'f=' + format(f, 'g'):>15s}" for f in factors)
        lines.append(header + f" {'change 1->' + format(tightest, 'g'):>17s}")
        for label, arm, ref in comparisons:
            parts = []
            per_factor = {}
            for factor in factors:
                diffs = differences(factor, arm, ref, metric)
                per_factor[factor] = diffs
                mean, half, _ = _ci(list(diffs.values()))
                parts.append(_ci_text(mean, half, digits=digits))
            first, last = per_factor[loosest], per_factor[tightest]
            change = [last[k] - first[k] for k in first if k in last]
            mean, half, _ = _ci(change)
            lines.append(f"{label:34s} " + " ".join(parts) + " " + _ci_text(mean, half, 17, digits))
        lines.append("")
    return "\n".join(lines)


def build(all_rows: list[dict]) -> list[tuple[str, str]]:
    """(name, text) sections, or [] when no tightened cells have been run."""
    rows = study_rows(all_rows)
    if not rows:
        return []
    return [("threshold_response", response_report(rows)),
            ("threshold_mixture", mixture_report(rows)),
            ("threshold_paired", paired_report(rows))]

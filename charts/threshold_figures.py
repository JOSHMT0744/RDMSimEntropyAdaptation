"""Figures for the NFR threshold-tightening ablation.

threshold_violins/s<k>/f<f>   one figure per factor: raw MON1/MON2/MON3 per arm as violins
                                (rows = lambda) against that factor's red threshold line,
                                tick labels carrying each arm's time-average verdict

Plus two families with the tightening factor f on x (loosest at the left, so "further
right = tighter constraints"):

  threshold_response/<metric>   metric vs f, one line per (learning config, lambda), mean
                                +/- 1 SD across seeds. For MON1-3 the metric is each run's
                                time average in its own units, against the red threshold
                                (which moves with f) and the analytic always-MST /
                                always-RT means; "joint" is the share of runs whose time
                                averages meet all three
  threshold_paired/<cmp>_<metric>  CRN-paired difference vs f, 95% t-interval: does the
                                gap between two algorithms move as constraints tighten?

Encoding follows the rest of the paper figures: learning config by hue + marker symbol
(the project's validated categorical palette), lambda by line dash (solid lambda=0,
dashed otherwise), references in greys. Panels are the scenarios the study ran.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import style
from .data import PROJECT_ROOT, analyse
from .stats import mean_sd, paired_ci, summarise

import sys
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
import threshold_reports  # noqa: E402
import truth  # noqa: E402

# metric -> (title, NFR index or None, file stem). The NFRs are judged on each run's time
# average (mean over all timesteps), never on a per-step pass/fail rate.
METRICS = {
    "mean_links": ("MON1 (active links) time average", 0, "MON1"),
    "mean_bw": ("MON2 (bandwidth) time average", 1, "MON2"),
    "mean_ttw": ("MON3 (time to write) time average", 2, "MON3"),
    "joint_avg_met": ("share of runs whose time averages meet all three NFRs", None, "joint"),
    "rt_share": ("RT share (fraction of steps choosing RT)", None, "rt_share"),
    "mean_abs_qgap": ("mean |Q(MST) - Q(RT)|", None, "mean_abs_qgap"),
}
PAIRED_METRICS = ["mean_links", "mean_bw", "mean_ttw", "rt_share"]
LAMBDA_DASH = ["solid", "dash", "dot", "dashdot", "longdash"]
X_TITLE = "threshold factor f  (tighter →)"
SUBTITLE = ("f scales each NFR threshold towards harder: links ≥ base/f, "
            "bandwidth ≤ base·f, time to write ≤ base·f; base = 35% / 40% / 45%")


def load_study(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Every (scenario, arm) run at some f != 1, at every f, as a DataFrame."""
    rows = analyse.load_rows(Path(csv_path) if csv_path else PROJECT_ROOT / "experiments" / "results.csv",
                             threshold_factor=None)
    study = pd.DataFrame(threshold_reports.study_rows(rows))
    if study.empty:
        return study
    study["lam"] = pd.to_numeric(study["lambda"], errors="coerce")
    study["baseline"] = study["baseline"].fillna("")
    study["learning"] = study["learning"].fillna("")
    return study


def _labels(factors: list[float]) -> list[str]:
    return [f"{f:g}" for f in factors]


def _panels(title: str, scenarios: list[int], descriptions: dict[int, str], y_title: str,
            cols: list[str] | None = None) -> go.Figure:
    """One row of scenario panels (or scenarios x column labels)."""
    cols = cols or [""]
    titles = [f"<b>S{s}</b> · {descriptions.get(s, '')}" + (f" · {c}" if c else "")
              for s in scenarios for c in cols]
    fig = make_subplots(rows=len(scenarios), cols=len(cols), subplot_titles=titles,
                        shared_yaxes=True, horizontal_spacing=0.06, vertical_spacing=0.14)
    width = max(760, 520 * len(cols) + 260)
    # At least 760 tall: one (config, lambda) legend entry per line plus the threshold and
    # reference keys otherwise run past the bottom of a single-scenario figure.
    height = max(760, 160 + 380 * len(scenarios))
    style.base_layout(fig, title, width, height)
    for annotation in fig.layout.annotations:
        annotation.font = dict(size=12, color=style.INK)
    for r in range(1, len(scenarios) + 1):
        fig.update_yaxes(title_text=y_title, row=r, col=1)
        for c in range(1, len(cols) + 1):
            fig.update_xaxes(title_text=X_TITLE if r == len(scenarios) else None, row=r, col=c)
    fig.update_layout(legend=dict(x=1.01, y=1, xanchor="left", yanchor="top", font=dict(size=11),
                                  tracegroupgap=2),
                      margin=dict(r=230, t=150))
    return fig


def response(study: pd.DataFrame, metric: str, descriptions: dict[int, str]) -> go.Figure:
    label, nfr_index, _ = METRICS[metric]
    factors = sorted(study["threshold_factor"].unique(), reverse=True)
    labels = _labels(factors)
    x = factors
    scenarios = sorted(study["scenario"].unique())
    lambdas = sorted(study.loc[study["baseline"] == "", "lam"].dropna().unique())
    fig = _panels(style.with_subtitle(f"{label} as NFR thresholds tighten (mean ± 1 SD across seeds)",
                                      SUBTITLE), scenarios, descriptions, label.split(" (")[0])
    solver = study[study["baseline"] == ""]
    stats = summarise(solver, ["scenario", "learning", "lam", "threshold_factor"], metric)

    for i, s in enumerate(scenarios, start=1):
        for config in style.LEARNING_ORDER:
            for k, lam in enumerate(lambdas):
                sub = stats[(stats["scenario"] == s) & (stats["learning"] == config) & (stats["lam"] == lam)]
                if sub.empty:
                    continue
                sub = sub.set_index("threshold_factor").reindex(factors)
                name = f"{style.CONFIG_LABELS[config]}, {style.lam_label(lam)}"
                style.add_line_band(fig, x, sub["mean"].to_numpy(), sub["sd"].to_numpy(),
                                    style.CONFIG_COLOURS[config], name, i, 1,
                                    showlegend=(i == 1), legendgroup=f"{config}{lam:g}",
                                    symbol=style.CONFIG_SYMBOLS[config], marker=True,
                                    dash=LAMBDA_DASH[k % len(LAMBDA_DASH)])
        if nfr_index is not None:
            nfr = style.NFRS[nfr_index]
            # The threshold moves with f, so it is a line across f rather than an hline.
            fig.add_trace(go.Scatter(
                x=x, y=[truth.thresholds_for_factor(f)[nfr_index] for f in factors],
                mode="lines+markers", name=f"NFR threshold ({style.OP_SYMBOL[nfr['op']]})",
                line=dict(color=style.THRESHOLD_COLOUR, width=1.6),
                marker=dict(color=style.THRESHOLD_COLOUR, size=5),
                hovertemplate="threshold at f=%{x}: %{y:.1f}<extra></extra>",
                showlegend=(i == 1), legendgroup="threshold"), row=i, col=1)
            for action, dash in (("mst", "dash"), ("rt", "dot")):
                ref = truth.means(int(s))[action][nfr_index]
                fig.add_trace(go.Scatter(
                    x=x, y=[ref] * len(x), mode="lines", name=f"always-{action.upper()} (analytic)",
                    line=dict(color=style.REFERENCE_COLOUR, width=1.2, dash=dash),
                    hovertemplate=f"always-{action.upper()}: %{{y:.1f}}<extra></extra>",
                    showlegend=(i == 1), legendgroup=f"ref{action}"), row=i, col=1)
            fig.update_yaxes(title_text=nfr["unit"], row=i, col=1)
        elif metric in ("joint_avg_met", "rt_share"):
            fig.update_yaxes(range=[-0.02, 1.02], row=i, col=1)
        # Numeric, reversed: tighter to the right, and 0.85->0.825->0.8 drawn at their true
        # half-size spacing rather than as evenly spaced categories.
        fig.update_xaxes(autorange="reversed", tickmode="array", tickvals=factors, ticktext=labels,
                         row=i, col=1)
    return fig


def _comparisons(study: pd.DataFrame) -> dict[str, list[tuple[str, str, str]]]:
    """family -> [(label, arm, reference)], from the same rule set as the text report."""
    rows = study.to_dict("records")
    out: dict[str, list[tuple[str, str, str]]] = {"vs_static": [], "vs_bayes": [], "lambda": []}
    for label, arm, ref in threshold_reports._comparisons(rows):
        if " - static," in label:
            out["vs_static"].append((label, arm, ref))
        elif " - bayes," in label:
            out["vs_bayes"].append((label, arm, ref))
        else:
            out["lambda"].append((label, arm, ref))
    return {k: v for k, v in out.items() if v}


def paired(study: pd.DataFrame, family: str, comparisons: list[tuple[str, str, str]], metric: str,
           descriptions: dict[int, str]) -> go.Figure:
    label, nfr_index, _ = METRICS[metric]
    digits = 3 if nfr_index is None else 1
    factors = sorted(study["threshold_factor"].unique(), reverse=True)
    labels = _labels(factors)
    x = factors
    scenarios = sorted(study["scenario"].unique())
    what = {"vs_static": "learning arm − static (same λ)", "vs_bayes": "SMiLe − Bayes (same λ)",
            "lambda": "higher λ − λ=0 (same learning config)"}[family]
    fig = _panels(style.with_subtitle(
        f"Δ {label.split(' (')[0]} as thresholds tighten: {what}",
        "CRN-paired difference, 95% t-interval over seeds<br>" + SUBTITLE),
        scenarios, descriptions, f"Δ {label.split(' (')[0]}")
    indexed = study.set_index(["threshold_factor", "scenario", "seed", "arm"])[metric]
    lambdas = sorted(study.loc[study["baseline"] == "", "lam"].dropna().unique())

    for i, s in enumerate(scenarios, start=1):
        for label_cmp, arm, ref in comparisons:
            config = arm.split(" lam=")[0]
            lam = float(arm.split(" lam=")[1])
            means, lows, highs = [], [], []
            for f in factors:
                diffs = []
                for seed in sorted(study["seed"].unique()):
                    try:
                        a, b = indexed[(f, s, seed, arm)], indexed[(f, s, seed, ref)]
                    except KeyError:
                        continue
                    if pd.notna(a) and pd.notna(b):
                        diffs.append(float(a) - float(b))
                mean, low, high, _ = paired_ci(diffs) if diffs else (math.nan,) * 3 + (0,)
                means.append(mean), lows.append(low), highs.append(high)
            means, lows, highs = map(np.asarray, (means, lows, highs))
            colour = style.CONFIG_COLOURS.get(config, style.INK_SECONDARY)
            dash = LAMBDA_DASH[lambdas.index(lam) % len(LAMBDA_DASH)] if lam in lambdas else "solid"
            fig.add_trace(go.Scatter(
                x=x, y=means, mode="lines+markers", name=label_cmp,
                line=dict(color=colour, width=2, dash=dash),
                marker=dict(symbol=style.CONFIG_SYMBOLS.get(config, "circle"), size=8, color=colour,
                            line=dict(width=1, color="white")),
                error_y=dict(type="data", array=np.nan_to_num(highs - means),
                             arrayminus=np.nan_to_num(means - lows), thickness=1.3, width=3, color=colour),
                hovertemplate=f"{label_cmp}<br>f=%{{x}}: Δ %{{y:+.{digits}f}}<extra></extra>",
                showlegend=(i == 1), legendgroup=label_cmp), row=i, col=1)
        fig.add_hline(y=0, line=dict(color=style.INK_SECONDARY, width=1), row=i, col=1)
        # Numeric, reversed: tighter to the right, and 0.85->0.825->0.8 drawn at their true
        # half-size spacing rather than as evenly spaced categories.
        fig.update_xaxes(autorange="reversed", tickmode="array", tickvals=factors, ticktext=labels,
                         row=i, col=1)
    return fig


# ---------------------------------------------------------------------------
# Violins: one figure per factor, raw monitorables against that factor's threshold
# ---------------------------------------------------------------------------

VIOLIN_CACHE = PROJECT_ROOT / "experiments" / "analysis" / "threshold_timeseries_cache.pkl"
THRESHOLD_COLUMNS = ["thr_links", "thr_bw", "thr_ttw"]


def _factor_key(arm: str, factor: float) -> str:
    return f"{arm}@{factor:g}"


def load_study_series(study: pd.DataFrame, cells_root: str | Path | None = None,
                      use_cache: bool = True) -> dict[tuple[int, str, int], pd.DataFrame]:
    """Per-step frames of every study cell, keyed (scenario, "arm@f", seed).

    load_timeseries keys by arm, so the factor is folded into the arm label to keep the
    six copies of each (scenario, arm, seed) apart; cell_dir still finds each cell from
    its threshold_factor column.
    """
    from .data import load_timeseries
    keyed = study.copy()
    keyed["arm"] = [_factor_key(a, f) for a, f in zip(keyed["arm"], keyed["threshold_factor"])]
    return load_timeseries(keyed, cells_root, use_cache=use_cache, cache_path=VIOLIN_CACHE)


def _recorded_thresholds(study: pd.DataFrame, factor: float) -> tuple[float, float, float]:
    """Absolute thresholds the runs at ``factor`` were scored against (from runSummary.txt).

    Every cell at one factor must agree; a disagreement means a run used other thresholds.
    """
    at = study[np.isclose(study["threshold_factor"], factor)]
    values = []
    for column in THRESHOLD_COLUMNS:
        recorded = pd.to_numeric(at[column], errors="coerce").dropna().unique()
        if len(recorded) != 1:
            raise ValueError(f"f={factor:g}: cells disagree on {column}: {sorted(recorded)}")
        values.append(float(recorded[0]))
    return tuple(values)


def _violin_arms(lam: float) -> list[tuple[str, str, str]]:
    """(tick label, arm key, colour): the learning configs at lambda, then fixed MST / RT."""
    arms = [(style.CONFIG_SHORT[c] if c != "static" else "static", f"{c} lam={lam:g}",
             style.CONFIG_COLOURS[c]) for c in style.LEARNING_ORDER]
    arms += [(style.BASELINE_LABELS[b], f"fixed-{b}", style.BASELINE_COLOURS[b]) for b in ("mst", "rt")]
    return arms


def _y_ranges(series: dict, study: pd.DataFrame) -> list[tuple[float, float]]:
    """One y-range per NFR shared by every factor's figure, so the red line visibly moves
    between figures while the distributions stay put."""
    out = []
    for i, nfr in enumerate(style.NFRS):
        values = np.concatenate([f[nfr["series"]].to_numpy(dtype=float) for f in series.values()])
        values = values[np.isfinite(values)]
        thresholds = pd.to_numeric(study[THRESHOLD_COLUMNS[i]], errors="coerce").dropna()
        low = min(np.percentile(values, 0), thresholds.min())
        high = max(np.percentile(values, 100), thresholds.max())
        pad = 0.04 * (high - low)
        out.append((low - pad, high + pad))
    return out


def violin_figure(study: pd.DataFrame, by_arm: dict, factor: float, scenario: int,
                  descriptions: dict[int, str], y_ranges: list[tuple[float, float]]) -> go.Figure:
    """Rows = lambda, columns = MON1/MON2/MON3; red line = this factor's threshold."""
    lambdas = sorted(study.loc[study["baseline"] == "", "lam"].dropna().unique())
    current = _recorded_thresholds(study, factor)
    base = _recorded_thresholds(study, 1.0) if np.isclose(study["threshold_factor"], 1.0).any() else None
    tightened = base is not None and not np.isclose(factor, 1.0)

    titles = []
    for lam in lambdas:
        for i, nfr in enumerate(style.NFRS):
            was = f" (f=1: {base[i]:g})" if tightened else ""
            titles.append(f"{nfr['label']} · {style.lam_label(lam)}<br><span style='font-size:11px'>"
                          f"met when {style.OP_SYMBOL[nfr['op']]} {current[i]:g} {nfr['unit_short']}"
                          f"{was}: {nfr['goal']}</span>")
    fig = make_subplots(rows=len(lambdas), cols=3, subplot_titles=titles,
                        horizontal_spacing=0.07, vertical_spacing=0.2)
    goals = " · ".join(f"{nfr['key']} {style.OP_SYMBOL[nfr['op']]} {current[i]:g} {nfr['unit_short']}"
                       for i, nfr in enumerate(style.NFRS))
    reference = ("; grey dotted line = untightened threshold (f=1)" if tightened else "")
    style.base_layout(
        fig, style.with_subtitle(
            f"<b>S{scenario}</b> · {descriptions.get(scenario, '')} - monitorables at threshold "
            f"factor f={factor:g}",
            f"Red line = NFR threshold at this f ({goals}){reference}.<br>Violin = 5 seeds × all "
            "timesteps; black bar = mean ± 1 SD of the per-run time averages; ◇ = median of all "
            "timesteps pooled; tick label = both, ✓/✗ against the threshold, and how many runs' "
            "averages meet it"),
        # Wide enough that the bold four-digit 'mean' tick lines of adjacent arms do not touch.
        1900, 265 + 430 * len(lambdas))
    for annotation in fig.layout.annotations:
        annotation.font = dict(size=13, color=style.INK)

    for r, lam in enumerate(lambdas, start=1):
        arms = _violin_arms(lam)
        for i, nfr in enumerate(style.NFRS):
            col = i + 1
            ticks, ticktext = [], []
            for label, arm, colour in arms:
                frames = by_arm.get((scenario, _factor_key(arm, factor)))
                if not frames:
                    continue
                per_seed = [f[nfr["series"]].to_numpy(dtype=float) for f in frames]
                pooled = np.concatenate(per_seed)
                pooled = pooled[np.isfinite(pooled)]
                if pooled.size == 0:
                    continue
                flags = np.concatenate([f[nfr["series"] + "flag"].to_numpy(dtype=float) for f in frames])
                rate = np.nanmean(flags)
                # Judged on the time average over the whole run, as RDMSim defines its NFRs;
                # the per-step rate stays in the hover only.
                seed_means = [np.nanmean(p) for p in per_seed]
                median = float(np.median(pooled))
                ticks.append(label)
                ticktext.append(style.average_verdict(label, seed_means, current[i], nfr["op"],
                                                      median))
                fig.add_trace(go.Violin(
                    y=np.round(pooled, 1), name=label,
                    line=dict(color=colour, width=1.2), fillcolor=style.rgba(colour, 0.45),
                    spanmode="hard", points=False, meanline_visible=False, box_visible=False,
                    width=0.85, showlegend=False, hoverinfo="skip"),
                    row=r, col=col)
                mean, sd, n = mean_sd(seed_means)
                fig.add_trace(go.Scatter(
                    x=[label], y=[mean], mode="markers", showlegend=False,
                    marker=dict(color=style.INK, size=7, symbol="line-ew-open",
                                line=dict(width=2, color=style.INK)),
                    error_y=dict(type="data", array=[sd], thickness=1.6, width=6, color=style.INK),
                    hovertemplate=(f"{label}, f={factor:g}<br>mean of {n} seed means %{{y:.1f}} ± {sd:.1f} SD"
                                   f"<br>{nfr['key']} satisfied on {100 * rate:.1f}% of steps<extra></extra>")),
                    row=r, col=col)
                fig.add_trace(style.median_marker(label, median, f"{label}, f={factor:g}"),
                              row=r, col=col)
            if tightened:
                fig.add_hline(y=base[i], line=dict(color=style.REFERENCE_COLOUR, width=1.2, dash="dot"),
                              row=r, col=col)
            style.add_threshold(fig, current[i], nfr["op"], r, col, label=False)
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=ticks,
                             tickmode="array", tickvals=ticks, ticktext=ticktext, tickangle=0,
                             tickfont=dict(size=9), row=r, col=col)
            fig.update_yaxes(range=list(y_ranges[i]), row=r, col=col,
                             title_text=nfr["unit"])
    fig.update_layout(violinmode="overlay", margin=dict(t=215, b=90))
    return fig


def build_violins(exporter, descriptions: dict[int, str], study: pd.DataFrame,
                  cells_root: str | Path | None = None, use_cache: bool = True) -> int:
    series = load_study_series(study, cells_root, use_cache)
    from .timeseries import index_series
    by_arm = index_series(series)
    y_ranges = _y_ranges(series, study)
    count = 0
    for scenario in sorted(study["scenario"].unique()):
        for factor in sorted(study["threshold_factor"].unique(), reverse=True):
            exporter.save(violin_figure(study, by_arm, factor, int(scenario), descriptions, y_ranges),
                          f"threshold_violins/s{int(scenario)}/{run_ablation_tag(factor)}")
            count += 1
    return count


def run_ablation_tag(factor: float) -> str:
    """'f1', 'f0_95', ... - file stem per factor."""
    return "f" + f"{factor:g}".replace(".", "_")


def build_all(exporter, descriptions: dict[int, str], csv_path: str | Path | None = None,
              cells_root: str | Path | None = None, use_cache: bool = True) -> int:
    """Write all three families; returns the number of figures (0 if no tightened cells exist)."""
    study = load_study(csv_path)
    if study.empty:
        return 0
    count = build_violins(exporter, descriptions, study, cells_root, use_cache)
    for metric, (_, _, stem) in METRICS.items():
        exporter.save(response(study, metric, descriptions), f"threshold_response/{stem}")
        count += 1
    for family, comparisons in _comparisons(study).items():
        for metric in PAIRED_METRICS:
            exporter.save(paired(study, family, comparisons, metric, descriptions),
                          f"threshold_paired/{family}_{METRICS[metric][2]}")
            count += 1
    return count

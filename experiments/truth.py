#!/usr/bin/env python3
"""Analytic per-action NFR satisfaction rates for any (scenario, thresholds).

RDMSim is memoryless given the action - ``generateMonitorables`` redraws the environment
from scratch every timestep - so the rate at which always-MST or always-RT satisfies each
NFR is a fixed number per (scenario, thresholds), and every policy's rate lies on the line
between the two, weighted by its RT share. ``analyse.py`` hard-codes those numbers for the
published thresholds (``TRUTH``); the threshold-tightening ablation needs them at every
tightening factor, so this computes them.

The draw replicates ``rdm.network.Monitorables.generateMonitorables`` exactly, as
``src/remotemirroring/CRNStream.java`` does:

    dev_*         ~ U[min, max+1) as a double percentage, with 0 < dev < 1 clamped to 0
    raw_links     ~ randint[topology.min, topology.max]      (topology %s of number_of_links)
    active_links  = int(raw_links - dev_links/100 * raw_links)
    bandwidth     = active_links * randint[20,30];  bandwidth += dev_bw/100 * bandwidth
    time_to_write = active_links * randint[10,20];  ttw += dev_ttw/100 * ttw

Satisfied: active_links >= MON1, bandwidth <= MON2, time_to_write <= MON3.

Monte-Carlo with a fixed seed, 400k draws per topology, so the numbers are reproducible and
within about +/-0.002 of the exact values - the same precision as ``TRUTH``.

    python experiments/truth.py --scenarios 0 --factors all     # print a table
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = PROJECT_ROOT / "config_log_files" / "configuration.json"
DRAWS = 400_000
BANDWIDTH_PER_LINK = 30
WRITE_TIME_PER_LINK = 20


@lru_cache(maxsize=1)
def _config() -> dict:
    with CONFIG.open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=None)
def _draw(scenario: int, topology: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Environment draws for one (scenario, topology). Independent of the thresholds, so
    cached and reused across every tightening factor - which also means rates at different
    factors are computed on identical draws and their differences carry no MC noise."""
    config = _config()
    mirrors = int(config["mirror_number"])
    links_total = mirrors * (mirrors - 1) // 2
    rng = np.random.default_rng(10_007 * scenario + (0 if topology == "mst" else 1))

    def deviation(key: str) -> np.ndarray:
        low, high = config[f"deviation_scenario_{scenario}_{topology}_{key}"]
        value = low + rng.random(DRAWS) * ((high + 1) - low)
        value[(value > 0) & (value < 1)] = 0.0
        return value

    low_pct, high_pct = config[f"{topology}_active_links"]
    # Percent of number_of_links; for the shipped 25-mirror config both ends are whole
    # numbers (MST 24-174, RT 150-249), so truncation cannot matter here.
    low, high = int(low_pct * links_total / 100), int(high_pct * links_total / 100)
    raw = rng.integers(low, high + 1, DRAWS)
    active = (raw - deviation("links") / 100.0 * raw).astype(np.int64)
    bandwidth = active * rng.integers(20, 31, DRAWS).astype(float)
    bandwidth = bandwidth + deviation("bandwidth_consumption") / 100.0 * bandwidth
    write = active * rng.integers(10, 21, DRAWS).astype(float)
    write = write + deviation("writing_time") / 100.0 * write
    return active, bandwidth, write


def absolute_thresholds(percentages: tuple[float, float, float]) -> tuple[float, float, float]:
    """Percentages of capacity -> absolute values, as NetworkProperties computes them."""
    mirrors = int(_config()["mirror_number"])
    links_total = mirrors * (mirrors - 1) // 2
    link, bandwidth, write = percentages
    return (link * links_total / 100.0,
            bandwidth * (links_total * BANDWIDTH_PER_LINK) / 100.0,
            write * (links_total * WRITE_TIME_PER_LINK) / 100.0)


@lru_cache(maxsize=None)
def rates(scenario: int, percentages: tuple[float, float, float]) -> dict[str, tuple[float, float, float, float]]:
    """{'mst': (MON1, MON2, MON3, joint), 'rt': (...)} at the given threshold percentages."""
    mon1, mon2, mon3 = absolute_thresholds(percentages)
    out = {}
    for topology in ("mst", "rt"):
        active, bandwidth, write = _draw(scenario, topology)
        s1 = active >= mon1
        s2 = bandwidth <= mon2
        s3 = write <= mon3
        out[topology] = (float(s1.mean()), float(s2.mean()), float(s3.mean()),
                         float((s1 & s2 & s3).mean()))
    return out


def rates_for_factor(scenario: int, factor: float) -> dict[str, tuple[float, float, float, float]]:
    """Rates at a tightening factor (links / f, bandwidth * f, write time * f)."""
    config = _config()
    percentages = (float(config["link_threshold"]) / factor,
                   float(config["bandwidth_threshold"]) * factor,
                   float(config["writing_times_threshold"]) * factor)
    return rates(scenario, percentages)


@lru_cache(maxsize=None)
def means(scenario: int) -> dict[str, tuple[float, float, float]]:
    """{'mst': (links, bandwidth, time to write), 'rt': (...)}: the expected value of each
    monitorable under always-MST / always-RT.

    This is what a run's time average converges to, and it does not depend on the
    thresholds. Because the environment is memoryless given the action, any policy's
    expected time average is (1 - RT share) * MST mean + RT share * RT mean.
    """
    out = {}
    for topology in ("mst", "rt"):
        active, bandwidth, write = _draw(scenario, topology)
        out[topology] = (float(active.mean()), float(bandwidth.mean()), float(write.mean()))
    return out


def thresholds_for_factor(factor: float) -> tuple[float, float, float]:
    """Absolute (links, bandwidth, time to write) thresholds at a tightening factor."""
    config = _config()
    return absolute_thresholds((float(config["link_threshold"]) / factor,
                                float(config["bandwidth_threshold"]) * factor,
                                float(config["writing_times_threshold"]) * factor))


def feasible_band(scenario: int, factor: float) -> tuple[float, float] | None:
    """RT shares whose expected time averages meet all three NFRs at once, or None.

    Each expected average is linear in the RT share, so each NFR cuts [0, 1] at one point
    and the feasible set is an interval. Links need enough RT; bandwidth and time to write
    need little enough.
    """
    m = means(scenario)
    low, high = 0.0, 1.0
    for i, threshold in enumerate(thresholds_for_factor(factor)):
        a, b = m["mst"][i], m["rt"][i]
        if a == b:
            ok = a >= threshold if i == 0 else a <= threshold
            if not ok:
                return None
            continue
        cut = (threshold - a) / (b - a)
        # Links (index 0) rise with RT share and must stay above; the others must stay below.
        if (i == 0) == (b > a):
            low = max(low, cut)
        else:
            high = min(high, cut)
    return (low, high) if low <= high else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenarios", default="0-6", help="e.g. 0 or 0,3,6 or 0-6")
    parser.add_argument("--factors", default="1", help="tightening factors, or all")
    args = parser.parse_args(argv)

    scenarios: list[int] = []
    for part in args.scenarios.split(","):
        low, _, high = part.partition("-")
        scenarios.extend(range(int(low), int(high or low) + 1))
    if args.factors.strip().lower() == "all":
        factors = [1.0, 0.95, 0.9, 0.85, 0.825, 0.8]
    else:
        factors = [float(f) for f in args.factors.split(",")]

    print(f"{'scen':>4s} {'factor':>6s}  {'always-MST  MON1  MON2  MON3  all3':>35s}"
          f"  {'always-RT  MON1  MON2  MON3  all3':>34s}")
    for scenario in scenarios:
        for factor in factors:
            r = rates_for_factor(scenario, factor)
            mst = "  ".join(f"{v:.3f}" for v in r["mst"])
            rt = "  ".join(f"{v:.3f}" for v in r["rt"])
            print(f"{scenario:>4d} {factor:>6g}  {mst:>35s}  {rt:>34s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

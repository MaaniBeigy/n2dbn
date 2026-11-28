"""Reproduce the intervals and paired comparisons in forecasting Tables 3 and 4."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t


RESULTS = Path(__file__).resolve().parents[1] / "results" / "paper"
SEED = 2027
RESAMPLES = 49999


def save(folder, rows):
    # Holm correction over all comparisons with N2DBN within this benchmark.
    tests = sorted((r for r in rows if "p" in r), key=lambda r: r["p"])
    adjusted = 0.0
    for rank, row in enumerate(tests):
        adjusted = max(adjusted, (len(tests) - rank) * row["p"])
        row["p_holm"] = min(1.0, adjusted)
    fields = ["period", "method", "metric", "units", "estimate", "lower", "upper",
              "difference_vs_n2dbn", "difference_lower", "difference_upper", "p", "p_holm"]
    with (folder / "forecast-intervals.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quito():
    folder = RESULTS / "quito-ten-minute-forecast"
    report = json.loads((folder / "forecast-scores.json").read_text())
    reference = "N2DBN/recent-days"
    scores = {}
    with np.load(folder / "ten-minute-forecasts.npz") as forecasts:
        observed = forecasts["observed"]
        n, horizon, outcomes = observed.shape
        for method, expected in report["median"].items():
            error = forecasts[method] - observed
            fine = error / forecasts["train_sd"].reshape(n, 1, outcomes)
            hourly = error.reshape(n, horizon // 6, 6, outcomes).sum(axis=2)
            hourly = hourly / forecasts["hourly_train_sd"].reshape(n, 1, outcomes)
            scores[method] = np.column_stack([
                loss(values).mean(axis=(1, 2))
                for values in (fine, hourly) for loss in (np.abs, np.square)
            ])
            np.testing.assert_allclose(np.median(scores[method], axis=0), expected)

    rng = np.random.default_rng(SEED)
    indices = rng.integers(n, size=(RESAMPLES, n))
    swap = rng.random((RESAMPLES, n)) < 0.5
    rows = []
    for column, metric in enumerate(report["metrics"]):
        ref = scores[reference][:, column]
        ref_boot = np.median(ref[indices], axis=1)
        for name, matrix in scores.items():
            values = matrix[:, column]
            estimate = np.median(values)
            bootstrap = np.median(values[indices], axis=1)
            lo, hi = np.quantile(bootstrap, [0.025, 0.975])
            row = dict(period="July 28 cutoff", method=name, metric=metric, units=n,
                       estimate=estimate, lower=lo, upper=hi)
            if name != reference:
                difference = estimate - np.median(ref)
                dlo, dhi = np.quantile(bootstrap - ref_boot, [0.025, 0.975])
                a = np.median(np.where(swap, values, ref), axis=1)
                b = np.median(np.where(swap, ref, values), axis=1)
                extreme = np.abs(a - b) >= abs(difference) * (1 - 1e-14)
                row.update(difference_vs_n2dbn=difference, difference_lower=dlo,
                           difference_upper=dhi, p=(1 + extreme.sum()) / (1 + RESAMPLES))
            rows.append(row)
    save(folder, rows)


def bpi():
    folder = RESULTS / "bpic2017-seasonal-structure-forecast"
    report = json.loads((folder / "forecast-comparison.json").read_text())
    rows = []
    for month, period in (("11", "november"), ("12", "december")):
        weeks = sorted(folder.glob(f"hourly-2016-{month}-*.npz"))
        n = len(weeks)
        assert n == 4
        scores = {method: [] for method in report[period]}
        for week in weeks:
            with np.load(week) as forecasts:
                for name in scores:
                    count, duration = np.hsplit(np.abs(forecasts[name] - forecasts["observed"]), 2)
                    scores[name].append([count.mean(), duration.mean() / 60])
        critical = t.ppf(0.975, n - 1)
        signs = np.array(list(product([-1, 1], repeat=n)))
        for col, metric in enumerate(("start_mae", "active_minutes_mae")):
            ref = np.asarray(scores["n2dbn-seasonal"])[:, col]
            for name, weeks_scores in scores.items():
                values = np.asarray(weeks_scores)[:, col]
                estimate = values.mean()
                np.testing.assert_allclose(estimate, report[period][name][metric])
                width = critical * values.std(ddof=1) / np.sqrt(n)
                row = dict(period=period, method=name, metric=metric, units=n, estimate=estimate,
                           lower=estimate - width, upper=estimate + width)
                if name != "n2dbn-seasonal":
                    differences = values - ref
                    difference = differences.mean()
                    width = critical * differences.std(ddof=1) / np.sqrt(n)
                    extreme = np.abs((signs * differences).mean(axis=1)) >= abs(difference) * (1 - 1e-14)
                    row.update(difference_vs_n2dbn=difference, difference_lower=difference - width,
                               difference_upper=difference + width, p=extreme.mean())
                rows.append(row)
    save(folder, rows)


if __name__ == "__main__":
    quito()
    bpi()

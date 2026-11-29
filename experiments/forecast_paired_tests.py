"""Reproduce the paired Wilcoxon signed-rank tests in forecasting Tables 3 and 4.

For each benchmark, methods are scored on the same units (QuitoBench: 40 series;
BPI Challenge 2017: eight weekly forecast origins), so each baseline is compared
with N2DBN by an exact two-sided Wilcoxon signed-rank test on the paired errors.
Differences are baseline minus N2DBN, so a positive difference favors N2DBN.
P-values are Holm-adjusted within each error metric across the baselines shown in
the paper table. Results are written to each benchmark's forecast-paired-tests.csv.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


RESULTS = Path(__file__).resolve().parents[1] / "results" / "paper"

# Methods shown in Table 3 (the time-of-day mean stays in forecast-scores.json
# but is not tabled, so it is excluded from the tested family).
QUITO_METHODS = ["Seasonal naive", "Naive", "N2DBN/recent-days", "DLinear/24h-b16", "PatchTST/24h-b16"]
QUITO_REFERENCE = "N2DBN/recent-days"

BPI_METHODS = ["calendar-profile", "calendar-median", "weekly-persistence",
               "n2dbn-seasonal", "no-graph-no-latents", "dlinear", "patchtst"]
BPI_REFERENCE = "n2dbn-seasonal"


def holm(pvalues):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def save(folder, rows):
    fields = ["period", "method", "metric", "units", "estimate", "difference_vs_n2dbn",
              "p_wilcoxon", "p_holm"]
    with (folder / "forecast-paired-tests.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_pvalue(baseline, reference):
    return wilcoxon(baseline - reference, alternative="two-sided",
                    zero_method="wilcox", method="exact").pvalue


def quito():
    folder = RESULTS / "quito-ten-minute-forecast"
    report = json.loads((folder / "forecast-scores.json").read_text())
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

    rows = []
    for column, metric in enumerate(report["metrics"]):
        pvalues = {name: paired_pvalue(scores[name][:, column], scores[QUITO_REFERENCE][:, column])
                   for name in QUITO_METHODS if name != QUITO_REFERENCE}
        adjusted = holm([pvalues[name] for name in pvalues])
        for name, p_holm in zip(pvalues, adjusted):
            pvalues[name] = (pvalues[name], p_holm)
        for name in QUITO_METHODS:
            values = scores[name][:, column]
            estimate = np.median(values)
            row = dict(period="July 28 cutoff", method=name, metric=metric, units=n,
                       estimate=estimate)
            if name != QUITO_REFERENCE:
                row.update(difference_vs_n2dbn=estimate - np.median(scores[QUITO_REFERENCE][:, column]),
                           p_wilcoxon=pvalues[name][0], p_holm=pvalues[name][1])
            rows.append(row)
    save(folder, rows)


def bpi():
    folder = RESULTS / "bpic2017-seasonal-structure-forecast"
    report = json.loads((folder / "forecast-comparison.json").read_text())
    months = {"11": "november", "12": "december"}
    weekly = {month: {} for month in months.values()}
    for month, period in months.items():
        weeks = sorted(folder.glob(f"hourly-2016-{month}-*.npz"))
        assert len(weeks) == 4
        for week in weeks:
            with np.load(week) as forecasts:
                for name in BPI_METHODS:
                    count, duration = np.hsplit(np.abs(forecasts[name] - forecasts["observed"]), 2)
                    weekly[period].setdefault(name, []).append([count.mean(), duration.mean() / 60])
    all_weeks = {name: weekly["november"][name] + weekly["december"][name] for name in BPI_METHODS}

    rows = []
    for col, metric in enumerate(("start_mae", "active_minutes_mae")):
        pvalues = {name: paired_pvalue(np.asarray(all_weeks[name])[:, col],
                                       np.asarray(all_weeks[BPI_REFERENCE])[:, col])
                   for name in BPI_METHODS if name != BPI_REFERENCE}
        adjusted = holm(list(pvalues.values()))
        pvalues = {name: (p, a) for (name, p), a in zip(pvalues.items(), adjusted)}
        for period in ("november", "december", "pooled-8-weeks"):
            weeks = all_weeks if period == "pooled-8-weeks" else weekly[period]
            units = len(all_weeks[BPI_REFERENCE]) if period == "pooled-8-weeks" else 4
            for name in BPI_METHODS:
                values = np.asarray(weeks[name])[:, col]
                estimate = values.mean()
                if period != "pooled-8-weeks":
                    np.testing.assert_allclose(estimate, report[period][name][metric])
                row = dict(period=period, method=name, metric=metric, units=units, estimate=estimate)
                if name != BPI_REFERENCE:
                    row["difference_vs_n2dbn"] = estimate - np.asarray(weeks[BPI_REFERENCE])[:, col].mean()
                    if period == "pooled-8-weeks":
                        row.update(p_wilcoxon=pvalues[name][0], p_holm=pvalues[name][1])
                rows.append(row)
    save(folder, rows)


if __name__ == "__main__":
    quito()
    bpi()

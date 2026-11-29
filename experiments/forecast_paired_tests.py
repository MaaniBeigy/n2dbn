"""Reproduce the paired Wilcoxon signed-rank tests in forecasting Table 3.

On QuitoBench, methods are scored on the same 40 series, so each baseline is
compared with N2DBN by an exact two-sided Wilcoxon signed-rank test on the
paired per-series errors. Differences are baseline minus N2DBN, so a positive
difference favors N2DBN. P-values are Holm-adjusted within each error metric
across the baselines shown in the paper table. Results are written to
results/paper/quito-ten-minute-forecast/forecast-paired-tests.csv.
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

# Table 3 method name -> method name in the per-resolution reconciliation summary,
# which carries the relative coherence gap (coh_rel) used for the Coh. column.
QUITO_COHERENCE_SOURCE = {
    "N2DBN/recent-days": "n2dbn",
    "Naive": "naive",
    "Seasonal naive": "snaive-day",
    "DLinear/24h-b16": "dlinear",
    "PatchTST/24h-b16": "patchtst",
}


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
              "p_wilcoxon", "p_holm", "coh_rel", "coh_k1_rel", "coh_k2_rel"]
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

    reconciled = json.loads(
        (RESULTS / "quito-forecast-reconciliation" / "reconciled-traffic_min_cutoff.json").read_text()
    )
    coherence = {name: reconciled["summary"][source]["coh_rel"]
                 for name, source in QUITO_COHERENCE_SOURCE.items()}
    # Present once the quito-reconciliation refit has run (per-level relative gaps).
    per_level = {name: {k: reconciled["summary"][source].get(k)
                        for k in ("coh_k1_rel", "coh_k2_rel")}
                 for name, source in QUITO_COHERENCE_SOURCE.items()}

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
                       estimate=estimate, coh_rel=coherence[name],
                       coh_k1_rel=per_level[name]["coh_k1_rel"],
                       coh_k2_rel=per_level[name]["coh_k2_rel"])
            if name != QUITO_REFERENCE:
                row.update(difference_vs_n2dbn=estimate - np.median(scores[QUITO_REFERENCE][:, column]),
                           p_wilcoxon=pvalues[name][0], p_holm=pvalues[name][1])
            rows.append(row)
    save(folder, rows)


if __name__ == "__main__":
    quito()

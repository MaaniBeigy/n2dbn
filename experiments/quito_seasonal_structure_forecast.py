"""Compare seasonal lag search and calendar initialization on the QuitoBench traffic panel."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.exp19_quito_forecast import (
    anchor_forecasts,
    fit_once,
    levels_of,
    model_forecast,
    plan_origins,
    summarize,
)
from src.core.graph import MultiScaleDBNGraph
from src.data.initialize import initialize_from_data
from src.data.quito import (
    MIN_PANEL,
    collapse,
    four_channel_ids,
    read_panel,
    window_to_multiscale,
)
from src.evaluation.forecast_metrics import (
    coherence_error,
    mae,
    mse,
    relative_coherence,
    relative_coherence_per_level,
    standardize,
    train_scaler,
)
from src.learning.evidence import evidence_chain
from src.learning.structural_em import TopDownSEM
from src.model.forecast import forecast_ladder
from src.utils.provenance import write_provenance

LAGS = {1: [1, 6, 144], 2: [1, 24, 168], 3: [1, 7]}
HALF_LIFE = 7
PANEL = MIN_PANEL
HORIZON = 2 * PANEL.block
BASE = Path("results/paper/quito-forecast-reconciliation")


def calendar_fit(train, future, seed):
    daily = train.X[0].reshape(-1, PANEL.block, train.L)
    weights = np.exp2((np.arange(len(daily)) - len(daily) + 1) / HALF_LIFE)
    profile = np.average(daily, weights=weights, axis=0)
    profiles = [profile, collapse(profile, 6), profile.sum(axis=0, keepdims=True)]
    for i, values in enumerate(profiles):
        # A constant shift in a label's log allocation scores cancels in the softmax.
        ctx = np.log(np.maximum(values, 1e-8))
        ctx -= ctx.mean(axis=0)
        for window in (train, future):
            window.C[i] = np.tile(ctx, (len(window.X[i]) // len(ctx), 1))
    bounds = [max(x) for x in LAGS.values()]
    params = initialize_from_data(
        train, M_k=[2] * 3, r_k=[1] * 3, max_lag=bounds, d_ctx=[train.L] * 3, seed=seed
    )
    for level in params:
        if level.is_coarsest:
            count = level.coarse_count
            count.beta0 = np.log(np.maximum(profiles[-1][0], 1e-8))
            count.gamma0.fill(-7)
        else:
            count = level.fine_count
            count.betaCtx = np.eye(train.L)
            count.kappa = 100.0
        count.betaS *= 0.05
        count.betaH *= 0.05
    learner = TopDownSEM(
        max_outer_iter=8,
        verbose=0,
        require_support=True,
        sstep_kwargs=dict(
            max_lag=bounds,
            candidate_lags=LAGS,
            max_indegree=3,
            search="greedy",
            profile_steps=5,
        ),
        estep_kwargs=dict(max_inner_iter=3),
        mstep_kwargs=dict(lr=0.001, n_steps_emission=8, n_steps_regime=8),
    )
    params, graph, history = learner.fit(
        train, params, MultiScaleDBNGraph(train.hierarchy, train.label_names)
    )
    q = evidence_chain(train, params, graph, estep=learner.estep).summaries
    levels = forecast_ladder(
        params,
        [s.gamma[-1] for s in q],
        [s.m_H[-1] for s in q],
        future.C,
        future.hierarchy,
        train.X[-1],
        history_fine=train.X[:-1],
    )
    return (
        levels,
        levels_of(np.tile(profile, (HORIZON // PANEL.block, 1)), future),
        history,
    )


def score(levels, window, truth, mean, sd):
    forecast = standardize(collapse(levels[0], 6), mean, sd)
    stats = dict(
        mae=mae(truth, forecast),
        mse=mse(truth, forecast),
        **coherence_error(levels, window.hierarchy),
        coh_rel=relative_coherence(levels, window.hierarchy),
        **relative_coherence_per_level(levels, window.hierarchy),
    )
    if not np.isfinite(list(stats.values())).all():
        raise ValueError("Nonfinite QuitoBench score")
    return stats


def fit_series(job):
    counts, item, origin, blocks, seed = job
    start = origin - blocks * PANEL.block
    prefix = counts[start:origin]
    lag_params, graph, _ = fit_once(
        prefix, PANEL, start, len(counts), seed, candidate_lags=LAGS
    )
    lag_only, future = model_forecast(
        counts, PANEL, lag_params, graph, origin, HORIZON, len(counts), blocks
    )
    train = window_to_multiscale(prefix, PANEL, offset=start, total_finest=len(counts))
    seasonal, calendar, history = calendar_fit(train, future, seed)
    forecasts = {
        "n2dbn-lag-list": lag_only,
        "n2dbn-seasonal": seasonal,
        "calendar-profile": calendar,
    }
    for name, values in anchor_forecasts(counts, PANEL, origin, HORIZON).items():
        forecasts[name] = levels_of(values, future)
    actual = collapse(counts[origin : origin + HORIZON], 6)
    mean, sd = train_scaler(collapse(prefix, 6))
    truth = standardize(actual, mean, sd)
    rows = [
        dict(
            item_id=item,
            origin=origin,
            method=name,
            **score(levels, future, truth, mean, sd),
        )
        for name, levels in forecasts.items()
    ]
    arrays = {"observed_hour": actual, "train_mean": mean, "train_sd": sd}
    for name, levels in forecasts.items():
        for unit, values in zip(("slot", "hour", "day"), levels):
            arrays[f"{name}_{unit}"] = values
    return rows, arrays, history.n_edges_per_scale[-1]


def run(args):
    grid, panel = read_panel(PANEL, root=str(args.data_root))
    with (args.data_root / PANEL.filename).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    items = four_channel_ids(panel)[:40]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_provenance(str(out))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ("cutoff", "extended"):
            origins, blocks = plan_origins(PANEL, len(grid), split, grid)
            (origin,) = origins
            source = BASE / f"reconciled-traffic_min_{split}.json"
            old = json.loads(source.read_text())
            if (
                old["source_sha256"] != digest
                or old["origins"] != origins
                or old["horizon"] != HORIZON
                or old["score_units"] != 6
                or old["train_blocks"] != blocks
                or [r["item_id"] for r in old["rows"] if r["method"] == "n2dbn"]
                != items
            ):
                raise ValueError(
                    "Archived comparison uses different data, series or forecast windows"
                )
            rows, predictions, edges = [], [], []
            archived = {(r["item_id"], r["method"]): r for r in old["rows"]}
            jobs = [
                (panel[item], item, origin, blocks, i) for i, item in enumerate(items)
            ]
            for records, arrays, graph_edges in pool.map(fit_series, jobs):
                for row in records:
                    if row["method"] in ("naive", "snaive-day"):
                        ref = archived[row["item_id"], row["method"]]
                        np.testing.assert_allclose(
                            [row["mae"], row["mse"]],
                            [ref["mae"], ref["mse"]],
                            rtol=1e-10,
                        )
                rows.extend(records)
                predictions.append(arrays)
                edges.append(graph_edges)
                if len(predictions) % 10 == 0:
                    print(split, len(predictions), "of", len(items), flush=True)
            combined = rows + [
                r for r in old["rows"] if r["method"] not in ("naive", "snaive-day")
            ]
            summary = summarize(combined)
            np.savez_compressed(
                out / f"traffic-{split}.npz",
                item_ids=items,
                **{k: np.stack([p[k] for p in predictions]) for k in predictions[0]},
            )
            result = dict(
                source_sha256=digest,
                archived_scores=str(source),
                archived_scores_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                split=split,
                origin=origin,
                forecast_start=str(grid[origin]),
                train_days=blocks,
                horizon_hours=HORIZON // 6,
                seed_by_item=list(range(len(items))),
                item_ids=items,
                candidate_lags=LAGS,
                profile_half_life_days=HALF_LIFE,
                seasonal_edges_by_scale=edges,
                rows=combined,
                summary=summary,
            )
            (out / f"traffic-{split}.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            print(split, summary["n2dbn-seasonal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/quito"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/paper/quito-seasonal-structure-forecast"),
    )
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())

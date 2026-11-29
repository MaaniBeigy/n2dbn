"""Forecast QuitoBench traffic in ten-minute intervals at the published cutoff."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.graph import MultiScaleDBNGraph
from src.core.scales import ScaleHierarchy
from src.core.variables import MultiScaleData
from src.data.initialize import initialize_from_data
from src.data.quito import (
    COUNT_CHANNELS,
    CUTOFF,
    MIN_PANEL,
    collapse,
    four_channel_ids,
    read_panel,
    split_at_cutoff,
)
from src.evaluation.forecast_metrics import (
    relative_coherence,
    relative_coherence_per_level,
    train_scaler,
)
from src.learning.evidence import evidence_chain
from src.learning.structural_em import TopDownSEM
from src.model.forecast import forecast_ladder
from src.utils.provenance import write_provenance

SLOTS_PER_HOUR = 6
SLOTS_PER_DAY = 24 * SLOTS_PER_HOUR
HORIZON = 2 * SLOTS_PER_DAY
DEEP_CONFIGS = {
    "24h-b16": (24, 16),
    "72h-b16": (72, 16),
    "168h-b16": (168, 16),
    "168h-b128": (168, 128),
}
# Hourly profile, recency half-life in days, eligible hourly and daily lags, maximum parents.
NESTED = {
    "daily": ("all", 7, [1, 24], [1, 7], 1),
    "weekday": ("weekday", 7, [1, 24, 168], [1, 7], 3),
    "recent-days": ("all", 2, [1, 24], [1], 1),
    "recent-level": ("recent-level", 2, [24, 168], [1, 7], 2),
    "median-profile": ("median", 7, [24, 168], [1, 7], 2),
}


def profiles(history, weekdays, group, half_life):
    daily = history.reshape(-1, SLOTS_PER_DAY, history.shape[1])
    weights = np.exp2((np.arange(len(daily)) - len(daily) + 1) / half_life)
    overall = np.average(daily, weights=weights, axis=0)
    if group == "median":
        overall = np.median(daily, axis=0)
    elif group == "recent-level":
        total = daily.sum(axis=1)
        shares = daily / np.maximum(1, total[:, None, :])
        shape = np.mean(shares, axis=0)
        shape /= np.maximum(shape.sum(axis=0), 1e-12)
        overall = shape * np.average(total, axis=0, weights=weights)
    result = []
    for day in weekdays:
        if group in ("all", "median", "recent-level"):
            result.append(overall)
            continue
        past = weekdays[: len(daily)]
        # One prior day stabilizes a weekday represented only once in a short prefix.
        same_type = (past >= 5) == (day >= 5)
        prior = np.average(daily[same_type], weights=weights[same_type], axis=0)
        w = weights * (past == day)
        result.append((np.einsum("d,dhl->hl", w, daily) + prior) / (1 + w.sum()))
    return np.stack(result)


def nested(history, weekdays, config, seed):
    group, half_life, hour_lags, day_lags, degree = NESTED[config]
    pattern = profiles(history, weekdays, group, half_life)
    slots = pattern.reshape(-1, history.shape[1])
    hours = collapse(slots, SLOTS_PER_HOUR)
    days = pattern.sum(axis=1)
    x = [history, collapse(history, SLOTS_PER_HOUR), collapse(history, SLOTS_PER_DAY)]
    if group == "recent-level":
        # Before each day only earlier totals are available. The two future
        # days share the last level observable at the forecast origin.
        alpha = 1 - 2 ** (-1 / half_life)
        level = x[-1][0].astype(float)
        for t, observed in enumerate(x[-1]):
            days[t] = level
            level = (1 - alpha) * level + alpha * observed
        days[len(x[-1]) :] = level
    ctx = [np.log(np.maximum(level, 1e-8)) for level in (slots, hours, days)]
    centers = [feature[: len(y)].mean(axis=0) for feature, y in zip(ctx, x)]
    ctx = [feature - center for feature, center in zip(ctx, centers)]
    hierarchy = ScaleHierarchy.from_uniform_branching(
        len(history), [SLOTS_PER_HOUR, 24]
    )
    data = MultiScaleData(
        hierarchy,
        list(COUNT_CHANNELS),
        x,
        [np.zeros_like(y) for y in x],
        [c[: len(y)] for c, y in zip(ctx, x)],
    )
    delays = {1: [1, SLOTS_PER_HOUR, SLOTS_PER_DAY], 2: hour_lags, 3: day_lags}
    bounds = [max(lags) for lags in delays.values()]
    params = initialize_from_data(
        data,
        M_k=[2] * data.K,
        r_k=[1] * data.K,
        max_lag=bounds,
        d_ctx=[data.L] * data.K,
        seed=seed,
    )
    for level, base in zip(params, centers):
        if level.is_coarsest:
            count = level.coarse_count
            count.beta0 = base
            count.gamma0.fill(-7)
        else:
            count = level.fine_count
            count.kappa = 100
        count.betaCtx = np.eye(data.L)
        count.betaS *= 0.05
        count.betaH *= 0.05
    sem = TopDownSEM(
        max_outer_iter=8,
        verbose=0,
        require_support=True,
        sstep_kwargs=dict(
            max_lag=bounds,
            candidate_lags=delays,
            max_indegree=degree,
            search="greedy",
            profile_steps=5,
        ),
        estep_kwargs=dict(max_inner_iter=3),
        mstep_kwargs=dict(lr=0.001, n_steps_emission=8, n_steps_regime=8),
    )
    params, graph, _ = sem.fit(
        data, params, MultiScaleDBNGraph(hierarchy, data.label_names)
    )
    q = evidence_chain(data, params, graph, estep=sem.estep).summaries
    preds = forecast_ladder(
        params,
        [s.gamma[-1] for s in q],
        [s.m_H[-1] for s in q],
        [c[len(y) :] for c, y in zip(ctx, x)],
        ScaleHierarchy.from_uniform_branching(HORIZON, [SLOTS_PER_HOUR, 24]),
        x[-1],
        history_fine=x[:-1],
    )
    np.testing.assert_allclose(collapse(preds[0], SLOTS_PER_HOUR), preds[1], rtol=1e-12)
    np.testing.assert_allclose(collapse(preds[1], 24), preds[2], rtol=1e-12)
    return preds


def deep(history, name, config, seed):
    import torch

    from src.evaluation.deep_baselines import (
        DLinear,
        PatchTST,
        predict,
        train_model,
        windows,
    )

    mu, sd = train_scaler(history)
    context_hours, batch = DEEP_CONFIGS[config]
    context = context_hours * SLOTS_PER_HOUR
    z = ((history - mu) / sd).astype("float32")
    inputs, targets = windows(z, context, HORIZON, stride=4 * SLOTS_PER_HOUR)
    torch.manual_seed(seed)
    model = (
        DLinear(context, HORIZON)
        if name == "DLinear"
        else PatchTST(context, HORIZON, patch=48, stride=24)
    )
    model = train_model(model, inputs, targets, epochs=25, batch=batch, seed=seed)
    return predict(model, z[-context:][None])[0] * sd + mu


def deep_levels(history, name, config, seed):
    """
    The deep model's forecast at every resolution, finest first.

    The finest level comes from `deep`; each coarser level is a native fit of
    the same model on the block-summed history with the same wall-clock
    context, so the gap between levels measures the method's own incoherence.

    Args:
        history: `(T, L)` counts before the origin.
        name: `DLinear` or `PatchTST`.
        config: one key of `DEEP_CONFIGS`.
        seed: fixes every fit.

    Returns:
        One `(H_k, L)` forecast per scale, finest first.
    """
    import torch

    from src.evaluation.deep_baselines import (
        DLinear,
        PatchTST,
        predict,
        train_model,
        windows,
    )

    context_hours, batch = DEEP_CONFIGS[config]
    levels = [deep(history, name, config, seed)]
    for unit in (SLOTS_PER_HOUR, SLOTS_PER_DAY):
        context = max(1, context_hours // (unit // SLOTS_PER_HOUR))
        steps = HORIZON // unit
        h = collapse(history, unit)
        mu, sd = train_scaler(h)
        z = ((h - mu) / sd).astype("float32")
        inputs, targets = windows(z, context, steps, stride=max(1, steps // 6))
        torch.manual_seed(seed)
        model = (
            DLinear(context, steps)
            if name == "DLinear"
            else PatchTST(context, steps)
        )
        model = train_model(model, inputs, targets, epochs=25, batch=batch, seed=seed)
        levels.append(predict(model, z[-context:][None])[0] * sd + mu)
    return levels


def evaluate(job):
    item, seed, history, actual, weekdays, options, save = job
    _, sd = train_scaler(history)
    _, hourly_sd = train_scaler(collapse(history, SLOTS_PER_HOUR))
    hierarchy = ScaleHierarchy.from_uniform_branching(HORIZON, [SLOTS_PER_HOUR, 24])

    def levels_of(fine):
        hourly = collapse(fine, SLOTS_PER_HOUR)
        return [fine, hourly, collapse(hourly, 24)]

    models = {
        "Seasonal naive": np.tile(history[-SLOTS_PER_DAY:], (2, 1)),
        "Naive": np.repeat(history[-1:], HORIZON, axis=0),
    }
    levels = {name: levels_of(arr) for name, arr in models.items()}
    for name, choices in options.items():
        for choice in choices:
            if name == "N2DBN":
                lv = nested(history, weekdays, choice, seed)
            elif name == "Time-of-day mean":
                lv = levels_of(
                    profiles(history, weekdays, "all", choice)[-2:].reshape(
                        actual.shape
                    )
                )
            elif save:
                lv = deep_levels(history, name, choice, seed)
            else:
                lv = [deep(history, name, choice, seed)]
            models[f"{name}/{choice}"] = lv[0]
            levels[f"{name}/{choice}"] = lv
    metrics = {}
    for name, arr in models.items():
        if arr.shape != actual.shape or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {name} predictions for series {item}")
        error = (arr - actual) / sd
        hourly_error = collapse(arr - actual, SLOTS_PER_HOUR) / hourly_sd
        metrics[name] = [
            float(np.abs(e).mean()) if metric == "mae" else float(np.square(e).mean())
            for e in (error, hourly_error)
            for metric in ("mae", "mse")
        ]
    coherence = (
        {
            name: {
                "coh_rel": relative_coherence(lv, hierarchy),
                **relative_coherence_per_level(lv, hierarchy),
            }
            for name, lv in levels.items()
        }
        if save
        else {}
    )
    return (
        metrics,
        dict(**models, observed=actual, train_sd=sd, hourly_train_sd=hourly_sd)
        if save
        else {},
        coherence,
    )


def run(args):
    grid, panel = read_panel(MIN_PANEL, str(args.data_root))
    cutoff = split_at_cutoff(grid, CUTOFF)
    valid = [cutoff - i * HORIZON for i in (3, 2, 1)]
    items = four_channel_ids({k: v[: valid[0]] for k, v in panel.items()})[:40]
    times = pd.DatetimeIndex(grid)
    series = [panel[k] for k in items]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_provenance(str(out))
    options = {
        "N2DBN": list(NESTED),
        "DLinear": list(DEEP_CONFIGS),
        "PatchTST": list(DEEP_CONFIGS),
        "Time-of-day mean": [2, 7, 28],
    }

    def jobs(origin, choices, save):
        weekdays = times[: origin + HORIZON : SLOTS_PER_DAY].dayofweek.to_numpy()
        return [
            (item, i, y[:origin], y[origin : origin + HORIZON], weekdays, choices, save)
            for i, (item, y) in enumerate(zip(items, series))
        ]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        validation = {}
        for origin in valid:
            results = list(pool.map(evaluate, jobs(origin, options, False)))
            validation[str(times[origin])] = {
                key: np.median([r[0][key] for r in results], axis=0).tolist()
                for key in results[0][0]
            }
            print("Validation complete", times[origin], flush=True)
        selected = {
            name: min(
                choices,
                key=lambda c: np.mean(
                    [v[f"{name}/{c}"][i] for v in validation.values() for i in (0, 2)]
                ),
            )
            for name, choices in options.items()
        }
        record = dict(
            selection="Lowest average of ten-minute and hourly median standardized MAEs over three validation origins",
            validation=validation,
            selected=selected,
            nested_candidates=NESTED,
            deep_configurations=DEEP_CONFIGS,
            deep_epochs=25,
            deep_window_stride_slots=4 * SLOTS_PER_HOUR,
            patch_length_slots=48,
            patch_stride_slots=24,
            torch_version=version("torch"),
            training_start=str(times[0]),
            forecast_start=str(times[cutoff]),
            training_slots=cutoff,
            horizon_slots=HORIZON,
            slot_minutes=10,
            item_ids=items,
            input_sha256=hashlib.sha256(
                (args.data_root / MIN_PANEL.filename).read_bytes()
            ).hexdigest(),
        )
        (out / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
        print("Selected", selected, flush=True)
        results = list(
            pool.map(
                evaluate, jobs(cutoff, {k: [v] for k, v in selected.items()}, True)
            )
        )
    scores = [r[0] for r in results]
    aggregate = {
        key: np.median([v[key] for v in scores], axis=0).tolist() for key in scores[0]
    }
    coherence = [r[2] for r in results]
    coherence_median = {
        key: {
            m: float(np.median([c[key][m] for c in coherence]))
            for m in ("coh_rel", "coh_k1_rel", "coh_k2_rel")
        }
        for key in coherence[0]
    }
    np.savez_compressed(
        out / "ten-minute-forecasts.npz",
        item_ids=items,
        **{k: np.stack([r[1][k] for r in results]) for k in results[0][1]},
    )
    (out / "forecast-scores.json").write_text(
        json.dumps(
            dict(
                metrics=[
                    "ten_minute_mae",
                    "ten_minute_mse",
                    "hourly_mae",
                    "hourly_mse",
                ],
                median=aggregate,
                coherence=coherence_median,
                item_ids=items,
                per_series=scores,
                coherence_per_series=coherence,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(aggregate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=Path("data/quito"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/paper/quito-ten-minute-forecast"),
    )
    run(parser.parse_args())

"""Validate seasonal structure and latent factors for hourly BPIC 2017 forecasts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bpic2017_workflow_forecast import (
    HOURS,
    ORIGINS,
    SEED,
    TRAIN_DAYS,
    direct_forecast,
    draw_future_days,
    draw_future_hours,
    hourly_panel,
    multiscale,
    read_segments,
)
from src.core.graph import MultiScaleDBNGraph
from src.data.initialize import initialize_from_data
from src.learning.evidence import evidence_chain
from src.learning.structural_em import TopDownSEM
from src.model.latent_regime import RegimeChain
from src.nested.evaluate import write_json
from src.utils.provenance import write_provenance

VALIDATION = pd.date_range("2016-10-03", periods=4, freq="7D", tz="UTC")
CONFIRMATION = pd.date_range("2016-12-05", periods=4, freq="7D", tz="UTC")
CANDIDATES = ("mean", "median")
LAGS = {1: [24, 168], 2: [1, 7, 14]}
DRAWS = 128


def prepare(segments, origin):
    past = pd.date_range(end=origin, periods=24 * TRAIN_DAYS + 1, freq="h")[:-1]
    future = pd.date_range(start=origin, periods=HOURS, freq="h")
    stop = origin + pd.Timedelta(hours=HOURS)
    if past[0] < segments.start.min() or stop > segments.end.max():
        raise ValueError(f"Incomplete recording window at {origin}")
    known = segments[
        (segments.start >= past[0])
        & (segments.start < origin)
        & (segments.end <= origin)
    ]
    labels = sorted(known.activity.unique())
    held = segments[(segments.start >= origin) & (segments.start < stop)]
    if not held.activity.isin(labels).all():
        raise ValueError(f"An untrained activity occurs in {origin}")
    return (
        past,
        future,
        labels,
        hourly_panel(known, past, labels),
        np.column_stack(hourly_panel(held, future, labels)),
    )


def calendar_context(past, future, x, y):
    """Estimate recent local hour-of-week means from the training window."""
    local = past.append(future).tz_convert("Europe/Amsterdam")
    keys = np.asarray(24 * local.dayofweek + local.hour)
    weight = np.exp2((np.arange(len(past)) - len(past) + 1) / (28 * 24))
    values = np.column_stack((x, y))
    profile, medians = [], []
    for key in range(168):
        selected = keys[: len(past)] == key
        rows, weights = values[selected], weight[selected]
        profile.append(np.average(rows, weights=weights, axis=0))
        order = rows.argsort(axis=0)
        middle = (np.cumsum(weights[order], axis=0) >= weights.sum() / 2).argmax(axis=0)
        cols = np.arange(rows.shape[1])
        medians.append(rows[order[middle, cols], cols])
    profile = np.asarray(profile)
    hourly = profile[keys]
    # The benchmark uses UTC day blocks. Local slots can shift within a block at DST.
    daily = hourly.reshape(-1, 24, hourly.shape[1]).sum(axis=1)
    contexts = []
    for level in (hourly, daily):
        counts, seconds = np.hsplit(level, 2)
        # With alphaX=1, exp(alphaCtx C) is seconds per (1 + count) on active slots.
        activity_probability = -np.expm1(-counts)
        seconds_per_active = (seconds + 0.1) / (counts + activity_probability + 0.1)
        contexts.append(
            np.column_stack((np.log(counts + 0.01), np.log(seconds_per_active)))
        )
    return contexts, {
        "calendar-profile": hourly[-len(future) :],
        "calendar-median": np.asarray(medians)[keys[-len(future) :]],
    }


def initialize(train, structure):
    width = 2 * train.L
    regimes, factors = (2, 1) if structure else (1, 0)
    params = initialize_from_data(
        train,
        M_k=[regimes] * 2,
        r_k=[factors] * 2,
        max_lag=[168, 14],
        d_ctx=[width, width],
        seed=SEED,
    )
    for level in params:
        if level.is_coarsest:
            count, duration = level.coarse_count, level.coarse_dur
            count.gamma0.fill(-7)
        else:
            count, duration = level.fine_count, level.fine_dur
            count.kappa = 100.0
            duration.tau = 100.0
        count.beta0.fill(0)
        duration.alpha0.fill(0)
        # Calendar effects already explain much of the variation used to seed the states.
        count.betaS *= 0.05
        count.betaH *= 0.05
        duration.alphaS *= 0.05
        count.betaCtx[: train.L] = np.eye(train.L)
        duration.alphaCtx[train.L :] = np.eye(train.L)
        duration.alphaX.fill(1)
    return params


def simulate(train, index, contexts, params, posterior):
    prefix = 14 * 24
    window = multiscale(
        index[-(prefix + HOURS) :],
        train.label_names,
        *[
            np.vstack((values[0][-prefix:], np.zeros((HOURS, train.L), int)))
            for values in (train.X, train.Y)
        ],
    )
    window.C = [ctx[-len(values) :] for ctx, values in zip(contexts, window.X)]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS):
        parent = None
        for i, start in ((1, prefix // 24), (0, prefix)):
            ctx = window.C[i]
            window.X[i][start:] = 0
            window.Y[i][start:] = 0
            level, q = params[i], posterior[i]
            last = rng.choice(level.M, p=q.gamma[-1] / q.gamma[-1].sum())
            path = RegimeChain(level.regime).sample_sequence(
                len(ctx) - start, ctx[start:], parent, rng, prev_S=[last]
            )
            states = np.pad(path, (start, 0))
            factor = level.factor
            factors = np.zeros((len(ctx), factor.r))
            if factor.r:
                previous = rng.multivariate_normal(q.m_H[-1], q.Sigma_H[-1])
                for t in range(start, len(ctx)):
                    s = states[t]
                    previous = rng.multivariate_normal(
                        factor.F[s] @ previous + factor.G[s] @ ctx[t], factor.Sigma[s]
                    )
                    factors[t] = previous
            if i == 1:
                draw_future_days(window, level, states, factors, start, rng)
                parent = np.repeat(path, 24)
            else:
                draw_future_hours(window, level, states, factors, prefix // 24, rng)
        hours = np.column_stack((window.X[0][prefix:], window.Y[0][prefix:]))
        days = np.column_stack(
            (window.X[1][prefix // 24 :], window.Y[1][prefix // 24 :])
        )
        if not np.array_equal(hours.reshape(7, 24, -1).sum(axis=1), days):
            raise ValueError("A sampled forecast failed hourly-to-daily aggregation")
        draws.append(hours)
    return np.mean(draws, axis=0), np.median(draws, axis=0)


def scores(predicted, observed):
    if predicted.shape != observed.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid hourly forecast")
    x, y = np.hsplit(np.abs(predicted - observed), 2)
    return dict(start_mae=float(x.mean()), active_minutes_mae=float(y.mean() / 60))


def fit_nested(train, index, contexts, structure):
    learner = TopDownSEM(
        max_outer_iter=8,
        do_structure=structure,
        verbose=0,
        sstep_kwargs=dict(
            max_lag=[168, 14],
            candidate_lags=LAGS,
            max_indegree=3,
            search="greedy",
            profile_steps=5,
        ),
        estep_kwargs=dict(max_inner_iter=3),
        mstep_kwargs=dict(lr=0.001, n_steps_emission=8, n_steps_regime=8),
    )
    params, graph, history = learner.fit(
        train,
        initialize(train, structure),
        MultiScaleDBNGraph(train.hierarchy, train.label_names),
    )
    posterior = evidence_chain(train, params, graph, estep=learner.estep).summaries
    mean, median = simulate(train, index, contexts, params, posterior)
    return {"mean": mean, "median": median}, params, history


def fit_origin(job):
    data, phase, output, point = job
    past, future, labels, training, observed = data
    date = future[0].date().isoformat()
    print(f"{phase} {date} fitting", flush=True)
    train = multiscale(past, labels, *training)
    contexts, calendar = calendar_context(past, future, *training)
    train.C = [ctx[: len(values)] for ctx, values in zip(contexts, train.X)]
    index = past.append(future)
    summaries, params, history = fit_nested(train, index, contexts, True)
    calendar_only, _, _ = fit_nested(train, index, contexts, False)
    predictions = {**calendar, "weekly-persistence": np.column_stack(training)[-HOURS:]}
    if phase == "validation":
        predictions.update({f"n2dbn-{name}": arr for name, arr in summaries.items()})
        predictions.update(
            {f"no-graph-no-latents-{name}": arr for name, arr in calendar_only.items()}
        )
    else:
        predictions["n2dbn-seasonal"] = summaries[point]
        predictions["no-graph-no-latents"] = calendar_only[point]
        from src.evaluation.deep_baselines import DLinear, PatchTST

        for name, model in (("dlinear", DLinear), ("patchtst", PatchTST)):
            predictions[name] = direct_forecast(np.column_stack(training), model, HOURS)
    record = dict(
        origin=date,
        labels=labels,
        phase=phase,
        retained_objectives=history.elbo,
        parents=[
            {
                labels[dst]: [[labels[src], lag] for src, lag in sorted(parents)]
                for dst, parents in level.parent_sets.items()
            }
            for level in params
        ],
        methods={name: scores(arr, observed) for name, arr in predictions.items()},
    )
    np.savez_compressed(
        output / f"hourly-{date}.npz",
        activities=labels,
        observed=observed,
        **predictions,
    )
    write_json(output / f"scores-{date}.json", record)
    print(f"{phase} {date} complete", flush=True)
    return record


def averages(rows):
    return {
        name: {
            metric: float(np.mean([row["methods"][name][metric] for row in rows]))
            for metric in values
        }
        for name, values in rows[0]["methods"].items()
    }


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_provenance(str(out))
    segments, audit = read_segments(args.input)
    audit["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    write_json(out / "interval-audit.json", audit)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:

        def evaluate(origins, phase, point=None):
            jobs = [(prepare(segments, o), phase, out, point) for o in origins]
            return list(pool.map(fit_origin, jobs))

        validation = averages(evaluate(VALIDATION, "validation"))
        baseline = validation["weekly-persistence"]
        point = min(
            CANDIDATES,
            key=lambda name: sum(
                validation[f"n2dbn-{name}"][m] / baseline[m] for m in baseline
            ),
        )
        protocol = dict(
            training_days=TRAIN_DAYS,
            horizon_hours=HOURS,
            simulations=DRAWS,
            seed=SEED,
            regimes=[2, 2],
            factor_dimensions=[1, 1],
            candidate_lags=LAGS,
            max_parents=3,
            calendar_half_life_days=28,
            torch_version=version("torch"),
            origins={
                name: [d.date().isoformat() for d in dates]
                for name, dates in (
                    ("validation", VALIDATION),
                    ("replication", ORIGINS),
                    ("confirmation", CONFIRMATION),
                )
            },
            validation=validation,
            selected_point_forecast=point,
            selection="Equal weight on starts and minutes MAE relative to weekly persistence",
        )
        write_json(out / "selection.json", protocol)
        print(f"October selected the predictive {point}", flush=True)
        result = {
            "november": averages(evaluate(ORIGINS, "replication", point)),
            "december": averages(evaluate(CONFIRMATION, "confirmation", point)),
        }
        write_json(out / "forecast-comparison.json", result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("data/bpic2017/workflow.xes.gz")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/paper/bpic2017-seasonal-structure-forecast"),
    )
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())

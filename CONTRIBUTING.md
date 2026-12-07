# Contributing to N²DBN

## Run the tests

From the repository root, build the shared CPU image and run the complete test suite.

```bash
docker compose build tests
docker compose run --rm tests
```

Pytest discovers all tests under [tests/](tests/), including the paper implementation, experiment pipelines and the separate model in [src/nested/](src/nested/). The full run prints coverage for `src/` and writes `results/coverage.xml`. For a code change, use the relevant test file or test name during development and run the full suite before submitting it.

```bash
docker compose run --rm tests python -m pytest --collect-only -q tests/
docker compose run --rm tests python -m pytest -q tests/test_phase01.py
docker compose run --rm tests python -m pytest -q tests/test_phase01.py -k reconciliation
```

Use `docker compose run --rm lint` to check imports and formatting, or `docker compose run --rm format` to apply isort and Black to the working tree. The test, lint, format and shell services read your local edits directly. Rebuild with `docker compose build tests` after changing dependencies or before running a paper experiment with edited Python code.

## Reproduce the paper experiments

The [reproduction instructions](README.md#reproduce-the-paper) give the commands for each table, the QuitoBench download and the LifeSnaps database restore and CSV export. Run each service below with `docker compose run --rm SERVICE`, replacing `SERVICE` with its name. For example, `docker compose run --rm latent-matched-recovery` fits both models on the same synthetic records.

| Paper result | Compose service | Python module under [experiments/](experiments/) |
| --- | --- | --- |
| Table 1, structure recovery and runtime | `synthetic-structure-recovery` | `exp5_algorithm_comparison` |
| Independent latent DBN comparison | `latent-matched-recovery` | `latent_matched_recovery` |
| Variance and R² sortability | `benchmark-sortability` | `exp9_selection_and_search` |
| Ordering baselines | `ordering-baselines` | `exp5_algorithm_comparison` |
| Table 2, CalendarBench rule recovery by N²DBN | `calendarbench-pooled-recovery` | `exp11_pooling` |
| Table 2, comparison with eight structure learners | `calendarbench-structure-baselines` | `exp13_classical_on_benchmark` |
| CalendarBench simulation fidelity | `calendarbench-log-fidelity` | `exp12_fidelity` |
| Forecast agreement across resolutions | `cross-resolution-coherence` | `exp17_coherence_gap` |
| Table 3, QuitoBench ten-minute forecasts | `quito-ten-minute-forecast` | `quito_ten_minute_forecast` |
| Table 3, paired comparisons on the saved forecasts | `quito-paired-tests` | `forecast_paired_tests` |
| LifeSnaps participant coverage and observation windows | `lifesnaps-preparation` | `exp14_arm1_lifesnaps` |
| LifeSnaps survey counts and duration recoding | `lifesnaps-observation-audit` | `lifesnaps_observation_audit` |
| LifeSnaps graph stability | `lifesnaps-graph-stability` | `exp15_arm1_fit` |
| Table 4, LifeSnaps observed and simulated logs | `lifesnaps-log-fidelity` | `exp16_round_trip` |

Run `quito-ten-minute-forecast` before `quito-paired-tests`. For LifeSnaps, run `lifesnaps-restore` and then `lifesnaps-build` before the four analyses. The paper services write to `results/paper/<service-name>/`. The QuitoBench paired tests write their CSV alongside the forecasts they read. The exact arguments, including worker counts and time budgets where applicable, are in [docker-compose.yml](docker-compose.yml).

## Run development experiments

Use the `shell` service to run an experiment module from your working tree. For example, this command runs the smaller structure-recovery comparison with one worker and saves the results separately from the paper runs.

```bash
docker compose run --rm shell python -m experiments.exp5_algorithm_comparison --quick --jobs 1 --output-dir results/local/structure-recovery
```

The following modules provide additional experiments. Each lives in [experiments/](experiments/) and can be invoked as `python -m experiments.MODULE` through the same service. See the individual module for its inputs and options.

| Question | Modules |
| --- | --- |
| How well can the model recover known structure and parameters? | `exp1_ideal_recovery`, `exp7_parameter_recovery`, `exp8_bnlearn_tiling` |
| What changes with a single resolution, an omitted component or model misspecification? | `exp2_hierarchy_benefit`, `exp3_ablation`, `exp4_misspecification` |
| Which scales have enough observations, and how does the model fit an observed log? | `exp10_sufficiency_ledger`, `exp6_real_log` |
| How do alternative forecast setups perform on QuitoBench? | `exp19_quito_forecast`, `quito_seasonal_structure_forecast` |
| How does the DYNOTEARS solver perform across computing backends? | `bench_backends` |
| How does the separate implementation in `src/nested/` perform? | `revision` accepts `smoke`, `synthetic`, `lifesnaps`, `forecast`, `scalability`, `benchmark` and `report` |

## Model changes and regression tests

The paper uses the allocation formulation in `src/model/allocation.py` and `src/synthetic/`. Keep its existing import paths for reproducibility. [The frozen-allocation test](tests/test_frozen_allocation_path.py) identifies the source modules that may depend on it. Develop the separate nested formulation in [src/nested/](src/nested/).

| If you change | Check |
| --- | --- |
| Simulation or aggregation | Fine-scale counts and durations sum exactly to their parent totals. Binary finest-scale scenarios allow at most one start per label and slot. |
| Likelihoods or gradients | Include the block normalizer in the allocation score. Compare vectorized calculations with the reference loops and analytic gradients with finite differences. |
| Parameter or structure updates | Each guarded parameter block preserves its objective. The retained objective trace is nondecreasing. Structure search can add an edge to an empty graph, respects the lag and in-degree bounds, and edge confirmation only removes edges. |
| Baselines or evaluation | Initialize coefficients for externally supplied edges so they affect the held-out score. For parameter recovery, score quantities identifiable from the observations. |

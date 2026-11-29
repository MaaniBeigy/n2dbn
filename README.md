# N²DBN: Nested Non-Stationary Dynamic Bayesian Networks

The WSDM manuscript reports synthetic structure recovery with a top-down allocation model, QuitoBench point forecasts, and event-log studies with a finest-minute start and duration model. The experiment commands below use the implementations that produced those comparisons.

## Paper experiments

From the repository root on the server, record the input files and build the CPU image once.

```bash
git rev-parse HEAD
sha256sum data/observed_lifesnaps_event_log.csv data/quito/test_min.parquet
docker compose build tests
```

The QuitoBench service fits all methods on the same 40 ten-minute series and evaluates a single 48-hour forecast at the published cutoff.

```bash
docker compose run --rm lifesnaps-observation-audit
docker compose run --rm latent-matched-recovery
docker compose run --rm quito-ten-minute-forecast
```

The LifeSnaps audit compares raw annotation counts with occupied participant-label-minutes on the observation mask used by the event model. Its `audit.json` records the source SHA-256, denominator for each label, simultaneous starts and duration recodings. The paired structure experiment writes `paired.csv` with both arms and their differences for each of 18 scenarios and three seeds. For Table 3, the [selection record](results/paper/quito-ten-minute-forecast/validation.json) contains the three training-period validation scores for each configuration and the [forecast scores](results/paper/quito-ten-minute-forecast/forecast-scores.json) contain per-series errors and their medians. The submitted LifeSnaps fit records input SHA-256 `fe8a2b019cec94b78968a40f55245eb8f5a6e4b5919eb6e94155eaafce10fb06`. The separate annotation audit cited in the text records `e3d372b60d6297413da2616e8e3b66ddd3803fec9afcd864b142cda14089f6b9`.

| Paper comparison | Compose service |
| --- | --- |
| Simulated structure recovery, Table 1 | `synthetic-structure-recovery` |
| Ordering baselines and sortability measures | `ordering-baselines`, `benchmark-sortability` |
| Recovery with matched latent orders | `latent-matched-recovery` |
| CalendarBench log fidelity | `calendarbench-log-fidelity` |
| Agreement across resolutions | `cross-resolution-coherence` |
| CalendarBench declared-rule recovery | `calendarbench-pooled-recovery`, `calendarbench-structure-baselines` |
| QuitoBench ten-minute and hourly forecasting | `quito-ten-minute-forecast` |
| QuitoBench per-resolution refits and per-level coherence gaps | `quito-reconciliation` (`quito-reconciliation-gpu` on GPU hosts) |
| LifeSnaps coverage, recoding and multiplicity | `lifesnaps-preparation`, `lifesnaps-observation-audit` |
| LifeSnaps graph, falsification and half-panel stability | `lifesnaps-graph-stability` |
| LifeSnaps simulation, volume and changepoints | `lifesnaps-log-fidelity` |

Run a service with `docker compose run --rm SERVICE`. Set `JOBS` to choose the number of parallel fits in the QuitoBench, recovery and CalendarBench experiments. The QuitoBench fit uses July 10 through 27, then predicts all 288 ten-minute intervals on July 28 and 29. The hourly predictions are sums of six consecutive ten-minute predictions. Configuration selection uses the average of the median standardized MAEs at both resolutions on the three 48-hour validation windows beginning July 22, 24 and 26. The same rule selects the time-of-day mean's recency half-life. The archived arrays contain forecasts, observations and per-resolution training standard deviations in [ten-minute-forecasts.npz](results/paper/quito-ten-minute-forecast/ten-minute-forecasts.npz).

For the selected N²DBN fit, the eligible delays were 1, 6 and 144 ten-minute intervals, 1 and 24 hours, and 1 day, with one parent allowed per target. Both deep models used 144 input intervals, a batch size of 16 and 25 epochs. The selected time-of-day mean averaged historical counts at each of the 144 clock times separately, halving the weight every two days.

Run `python experiments/forecast_paired_tests.py` from the repository root to reproduce the paired tests in Table 3 from the archived predictions. The benchmark's `forecast-paired-tests.csv` gives the point estimates, the paired differences (baseline error minus N²DBN error; a positive difference favors N²DBN), and exact two-sided Wilcoxon signed-rank p-values against N²DBN, Holm-adjusted within each error metric across the tabled baselines. The Coherence column of Table 3 is the `coh_rel` summary in [reconciled-traffic_min_cutoff.json](results/paper/quito-forecast-reconciliation/reconciled-traffic_min_cutoff.json), produced by `experiments/quito_seasonal_structure_forecast.py`, which fits each method once per resolution. To refit every method once per resolution at both splits and record the per-level relative gaps (`coh_k1_rel` ten-minute-to-hourly, `coh_k2_rel` hourly-to-daily), run `docker compose run --rm quito-reconciliation` (set `DEVICE=cuda` on a host whose image has CUDA torch); it rewrites `results/paper/quito-forecast-reconciliation/reconciled-traffic_min_*.json` in place.

## Data

| Path                                      | Holds                                                                                                           | Shipped                    |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------------- |
| `data/dynamic_patterns/`                | the declared benchmark: 30 simulated participants over 12 weeks, 60 labels, with its manifest                   | yes                        |
| `data/observed_lifesnaps_event_log.csv` | the observed log derived from the LifeSnaps MongoDB dump                                                        | no, rebuild it (below)     |
| `data/quito/`                           | QuitoBench `test_min.parquet` ([arXiv:2603.26017](https://arxiv.org/abs/2603.26017)) | no, supply the server's copy |

## Rebuilding the LifeSnaps log

The observed log is derived from the published LifeSnaps dump and is not redistributed here. Two services rebuild it, and the restore needs about 12 GiB of disk and runs once.

```bash
docker compose run --rm lifesnaps-restore   # fetch the dump, load it into mongo
docker compose run --rm lifesnaps-build     # write data/observed_lifesnaps_event_log.csv
```

`src/lifesnaps/event_log.py` holds the derivation and `src/lifesnaps/roster.txt` the 60 participants it keeps, in the order that numbers them.

## Building the paper

```bash
docker compose run --rm paper        # paper/WSDM/sigconf.pdf, the submission
```

## Running the test suite

```bash
docker compose run --rm tests
```

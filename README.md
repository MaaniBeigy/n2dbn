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
| LifeSnaps coverage, recoding and multiplicity | `lifesnaps-preparation`, `lifesnaps-observation-audit` |
| LifeSnaps graph, falsification and half-panel stability | `lifesnaps-graph-stability` |
| LifeSnaps simulation, volume and changepoints | `lifesnaps-log-fidelity` |

Run a service with `docker compose run --rm SERVICE`. Set `JOBS` to choose the number of parallel fits in the QuitoBench, recovery and CalendarBench experiments. The QuitoBench fit uses July 10 through 27, then predicts all 288 ten-minute intervals on July 28 and 29. The hourly predictions are sums of six consecutive ten-minute predictions. Configuration selection uses the average of the median standardized MAEs at both resolutions on the three 48-hour validation windows beginning July 22, 24 and 26. The same rule selects the time-of-day mean's recency half-life. The archived arrays contain forecasts, observations and per-resolution training standard deviations in [ten-minute-forecasts.npz](results/paper/quito-ten-minute-forecast/ten-minute-forecasts.npz).

For the selected N²DBN fit, the eligible delays were 1, 6 and 144 ten-minute intervals, 1 and 24 hours, and 1 day, with one parent allowed per target. Both deep models used 144 input intervals, a batch size of 16 and 25 epochs. The selected time-of-day mean averaged historical counts at each of the 144 clock times separately, halving the weight every two days.

Run `python experiments/forecast_paired_tests.py` from the repository root to reproduce the paired tests in Tables 3 and 4 from the archived predictions. Each benchmark's `forecast-paired-tests.csv` gives the point estimates, the paired differences (baseline error minus N²DBN error; a positive difference favors N²DBN), and exact two-sided Wilcoxon signed-rank p-values against N²DBN, Holm-adjusted within each error metric across the tabled baselines. For BPI Challenge 2017 the tests pool the eight paired origin weeks; the monthly rows report per-month estimates.

## Forecasting workflow starts and active time

The BPI Challenge 2017 loan-application log records dated workflow transitions. We pair consecutive transitions for the same case and activity when the same recorded resource starts or resumes work and then suspends or completes it. Each positive interval counts as one work segment. This definition excludes pauses and can give several segments for one task. The audit records the number of retained and excluded openings. [Original event log](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b)

Run from the repository root on the server. The published gzip file is about 30 MB.

```bash
mkdir -p data/bpic2017
curl -fL --retry 3 https://data.4tu.nl/file/34c3f44b-3101-4ea9-8281-e38905c68b8d/f3aec4f7-d52c-4217-82f4-57d719a8298c -o data/bpic2017/workflow.xes.gz
echo '183c5e5189282779c811c78c33ff936351b3dd201165d612211fc220936f8249  data/bpic2017/workflow.xes.gz' | sha256sum -c -
docker compose build bpic2017-workflow-forecast
docker compose run --rm bpic2017-workflow-forecast
```

At midnight UTC on November 7, 14, 21 and 28, 2016, we fit each method on the preceding 180 days and forecast the next 168 hours. We count starts and sum active seconds by activity in the hour of the start, rounding the hourly sum to whole seconds. Training includes only intervals closed by the forecast origin. We select labels from that training window and report unseen test starts. Hourly starts can exceed one and active time can exceed one hour when workers act concurrently. We use the uncapped allocation model for these aggregate observations.

We fit two regimes and no continuous factor at each of the hourly and daily resolutions, with two candidate hourly lags, seven daily lags, maximum in-degree one and up to six fitting sweeps. We supply daily and weekly calendar terms at their respective resolutions. At each origin we initialize each regime from its fitted terminal marginal and average 64 simulated future paths using observed count and duration lags. We compare with weekly persistence and direct hourly DLinear and PatchTST forecasts using one week of input, one week of output and 25 training epochs. All methods receive the same historical starts and active times. We score hourly forecast MAE separately in starts and active minutes. We retain errors by activity and origin. Each hourly NPZ file contains observations and forecasts, with columns ordered as starts followed by active seconds in the saved activity order.

The service writes `interval-audit.json` and `hourly-forecasts.json` in `results/paper/bpic2017-workflow-forecast/`. The comparison has its own protocol on a public BPM log. The reported QuitoBench results use a different dataset and task.

The seasonal structure experiment uses the same event log and targets. At each forecast origin we fit an Amsterdam hour-of-week profile on the preceding 180 days, giving observations half the weight for every 28 days of age. We use this profile to initialize the hourly and daily predictors. We fit two regimes and one continuous factor per resolution and allow up to three parents per activity. We search hourly delays of 24 and 168 hours and daily delays of 1, 7 and 14 days. We choose between the hourly mean and median of 128 simulated paths on four October weeks. We keep that choice for the four original November weeks and four further weeks beginning December 5, 12, 19 and 26. Each simulated path preserves its sampled daily totals. Hourly marginal medians need not sum to the median daily total.

```sh
docker compose build bpic2017-seasonal-structure-forecast
docker compose run --rm bpic2017-seasonal-structure-forecast
```

We refit DLinear and PatchTST at every test origin with the same 25-epoch settings as the original experiment. We also score the local hour-of-week mean and median directly, repeat the previous week, and refit the same nested calendar model with one regime, no continuous factor and an empty graph. We save the October selection, per-origin graphs and hourly predictions, and the November and December comparisons in `results/paper/bpic2017-seasonal-structure-forecast/`.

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

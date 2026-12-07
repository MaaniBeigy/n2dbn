# N²DBN: Nested Non-Stationary Dynamic Bayesian Networks

[![DOI: 10.1145/3862322.3863893](https://img.shields.io/badge/DOI-10.1145%2F3862322.3863893-005A9C.svg)](https://doi.org/10.1145/3862322.3863893)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](docker/Dockerfile.cpu)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)](docker-compose.yml)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)](https://scipy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MongoDB 7](https://img.shields.io/badge/MongoDB-7-47A248?style=flat&logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy_Me_a_Coffee-maani-FFDD00?style=flat&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/maani)

N²DBN learns how past events predict the counts and durations of later events at several time scales. It models changes in behavior over time and allocates event totals from coarser intervals to finer ones, so the counts and durations agree across resolutions.

## Reproduce the paper

From the repository root, build the shared CPU image once for all experiments.

```bash
docker compose build synthetic-structure-recovery
```

Experiment outputs are written to `results/paper/<service-name>/`. The QuitoBench paired tests write into the forecast directory. The synthetic experiments generate their own inputs, and the repository includes the [CalendarBench event log and ground truth](data/dynamic_patterns/).

### 1. Synthetic structure recovery (Table 1)

```bash
docker compose run --rm synthetic-structure-recovery   # Graph recovery and runtime
docker compose run --rm latent-matched-recovery       # Comparison with independent latent DBNs
docker compose run --rm benchmark-sortability         # Variance and R² sortability
docker compose run --rm ordering-baselines            # Recovery using variable order alone
```

### 2. CalendarBench temporal rule recovery (Table 2)

Table 2 compares N²DBN with eight structure learners on 30 simulated participants. It reports how many of three daily rules each method recovered and how many spurious edges it selected.

```bash
docker compose run --rm calendarbench-pooled-recovery      # N²DBN row
docker compose run --rm calendarbench-structure-baselines  # Eight comparison rows
```

The paper also evaluates simulated behavior patterns and forecast agreement across time scales.

```bash
docker compose run --rm calendarbench-log-fidelity
docker compose run --rm cross-resolution-coherence
```

### 3. QuitoBench traffic forecasting (Table 3)

Download the ten-minute test split from [QuitoBench](https://huggingface.co/datasets/hq-bench/quitobench/blob/main/README.md). The first service fits the models on July 10–27, 2023 and forecasts July 28–29 for 40 series. The second reads those predictions and writes `forecast-paired-tests.csv` with the errors, paired tests and coherence measures.

```bash
mkdir -p data/quito
curl -fL --retry 3 -o data/quito/test_min.parquet https://huggingface.co/datasets/hq-bench/quitobench/resolve/ed4bf8eea27862aa01a063393ee48732910ecd87/v20260315/test_min-00001-of-00001.parquet
docker compose run --rm quito-ten-minute-forecast
docker compose run --rm quito-paired-tests
```

### 4. LifeSnaps case study (Table 4)

Generate the event log locally from the [published LifeSnaps dataset](https://zenodo.org/records/6832242). The first command starts MongoDB and restores the study database. The second extracts Fitbit and survey events for the study participants and writes the CSV used by the four experiments below. Allow about 12 GiB of disk space for the restore.

```bash
docker compose run --rm lifesnaps-restore
docker compose run --rm lifesnaps-build     # Writes data/observed_lifesnaps_event_log.csv
```

```bash
docker compose run --rm lifesnaps-preparation        # Participant coverage and observation windows
docker compose run --rm lifesnaps-observation-audit  # Survey records, durations and events sharing a minute
docker compose run --rm lifesnaps-graph-stability    # Graph estimation, controls and stability
docker compose run --rm lifesnaps-log-fidelity       # Episode counts, trend, drift and changepoints
```

The [simulation results](results/exp16/exp16_results.json) and the [observation audit](results/paper/lifesnaps-observation-audit/audit.json) record the SHA-256 checksums of the two event-log extracts used in the paper.

## How to cite

```bibtex
@inproceedings{beigy2027n2dbn,
  author    = {Beigy, Maani and Genga, Laura and Van Gorp, Pieter},
  title     = {{N{$^2$}DBN}: Nested Non-Stationary Dynamic Bayesian Networks},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining},
  series    = {WSDM '27},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  location  = {Hong Kong, China},
  doi       = {10.1145/3862322.3863893},
  url       = {https://doi.org/10.1145/3862322.3863893}
}
```

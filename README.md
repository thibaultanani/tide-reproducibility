# TiDE feature-selection benchmark

Reproduction package for the TiDE feature-selection study.

- [Revised 80/20 benchmark](experiments/80-20/README.md) with one partition per
  dataset, 20 benchmark configurations and seven TiDE variants, including
  TiDE-Lite. This protocol uses the Date Fruit dataset and the corrected
  search implementation. The [revised results](results/80-20/README.md) include
  task-level scores, rankings and paired comparisons.
- [Historical v1.0.0 benchmark](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v1.0.0)
  with ten 60/20/20 partitions per dataset, 26 distinct configurations, and
  31,200 archived tasks. The instructions below reproduce that release using
  its Git tag.

## Code and data availability

For the revised study, use the [80/20 code and instructions](experiments/80-20/README.md)
and the [archived 80/20 results](results/80-20/README.md). To cite the historical
study, use the [v1.0.0 release](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v1.0.0).
The preparation script obtains the input datasets from their original
providers. Dataset versions, sources and reported terms are recorded in the
[historical data manifest](data_sources/manifest.json) and the
[Date Fruit manifest](data_sources/date_fruit.json).

## Set up the environment and prepare the data

Use Python 3.12. The data-preparation and experimental dependencies are
pinned in `requirements.txt`.

```bash
git clone --branch v1.0.0 https://github.com/thibaultanani/tide-reproducibility.git
cd tide-reproducibility
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py
```

The preparation script downloads the original sources listed in
[`data_sources/manifest.json`](data_sources/manifest.json), verifies their
SHA-256 hashes, prepares the numeric arrays, and recreates the shared split
indices. The prepared arrays and split files must match the benchmark
checksums. Source versions, attribution, and provider terms are in the
manifest. Input and generated datasets are stored locally under `data/`.
For offline preparation, supply the original files with `--raw-dir`.

## Run the experiment

A quick end-to-end run exercises all configurations on one data split per
learner. Use a separate output directory for this reduced-budget test.

```bash
python scripts/run_benchmark.py --dataset autouniv_au1_1000 --repeats 1 \
  --budget 120 --checkpoint-interval 60 --workers 8 --output runs/smoke
```

The complete experiment uses the 30 datasets, four learners, ten fixed
stratified 60/20/20 splits per dataset, and 10,000 distinct subset evaluations
per wrapper. Five-fold Train-CV balanced accuracy guides search. Ranking methods
fit on Train and propose prefixes from the fixed geometric cardinality grid.
Validation chooses from the archived candidates and the full-feature set.
The selected mask is refitted on Train+Validation and scored on Test.

```bash
python scripts/run_benchmark.py --workers 24
python scripts/summarize.py --input runs
```

Run the same command with `--resume` after interruption. Completed tasks are
saved individually by learner. Each task runs its search and five folds in
series, with parallel processes across tasks. Native numerical-library threads
are capped at one per process. Use `--panel main` or `--panel ablation` to run
one panel. Use a separate `--output` directory when changing the panel or
experimental settings. Recorded task times depend on hardware and concurrent
load.

Fresh runs write `results.csv`, the de-duplicated `candidate_validation.csv`,
and `search_checkpoints.csv` per learner. The last file stores the original
Train-CV checkpoints before Validation deduplication, including repeated masks
and the full-feature set when it is the search incumbent.

## Reproduce the analysis from the archived results

The archived task results can be analysed immediately after installing the
dependencies, without downloading the benchmark inputs.

```bash
python scripts/summarize.py
```

This command rebuilds the performance and resource summaries, paired
dataset-bootstrap confidence intervals, Holm-adjusted signed-rank tests,
and exploratory learner regression. The main and ablation ranks use their
respective method panels, with TiDE as the shared reference. To rebuild the
budget analysis, first prepare the dataset inputs, then run:

```bash
python scripts/replay_budget.py --workers 24
```

The budget analysis restricts each Validation pool to candidates recorded by
the corresponding budget. It reuses the saved searches and recomputes Test
scores on the fixed splits after each choice is determined on Validation.

## Archived results

| File | Contents |
|---|---|
| [`task_results.csv.gz`](results/task_results.csv.gz) | 31,200 original runs with selected masks, BA, recorded task times, evaluation counts, and available search diagnostics |
| [`candidate_validation.csv.gz`](results/candidate_validation.csv.gz) | 172,133 distinct Validation candidates with the recording checkpoint, score, and selected indicator |
| [`provenance.csv`](results/provenance.csv) | Source run for every learner–method cohort |
| [`results/paper/`](results/paper/) | Source data for the paper's rank, budget, search-efficiency, cost and ablation analyses |

Mask indices and split indices are zero-based. The `repeat` column in results
is one-based. Historical candidate archives preserve the Train-CV scores
available at the time, so `train_cv_ba` can be empty in that file. The paper's
rescored search-efficiency trajectories and budget replay data are supplied in
`results/paper/`.

## Verification

The reference release was checked by preparing all 30 datasets from their
downloaded sources, running the reduced-budget experiment for all 26 methods
and four learners, and reproducing five archived GNB tasks at the complete
evaluation budget (TiDE, NSGA-II, DE/best/1/bin, DBDE, and Binary JADE on
AutoUniv, repetition 1). The selected masks, archived Validation candidate
pools, evaluation counts, and Test scores matched. The statistical tables
were rebuilt from the released archive, and all 9,600 budget replay endpoints
matched the corresponding main-benchmark Test scores.

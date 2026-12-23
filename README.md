# TiDE feature-selection benchmark

## Study overview

This repository reproduces the revised TiDE feature-selection benchmark
on 30 binary classification datasets with four downstream classifiers
(GNB, NC, OLS and DT). The main comparison includes 20 configurations.
The ablation study compares full TiDE with seven variants, including
TiDE-Lite. Date Fruit replaces Authorship in the revised panel.

## Experimental protocol

Each dataset has one fixed stratified 80/20 Train–Test partition. Methods
select features using mean balanced accuracy (BA) on the same five
stratified folds within Train. Wrappers return their best evaluated mask
under a budget of 10,000 distinct masks, including initialisation. Ranking
methods use cross-validation to select a prefix size and refit the ranking
on Train. Each classifier is refitted with the frozen mask on the entire
training split and scored on the held-out Test split.

See the [protocol and run options](experiments/80-20/README.md).

## Installation

Use Python 3.12 on Linux or macOS. Clone the
[manuscript release](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v2.0.0)
to reproduce the published version.

```bash
git clone --branch v2.0.0 https://github.com/thibaultanani/tide-reproducibility.git
cd tide-reproducibility
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r experiments/80-20/requirements-analysis.txt
```

## Data preparation

```bash
python scripts/prepare_data.py --dataset-panel revision
```

Preparation downloads the original sources and verifies their checksums,
then reconstructs and verifies prepared arrays and split indices under
`data/benchmark30-revision/`. Use `--raw-dir` with local copies for offline
preparation. Dataset provenance and provider terms are in the
[dataset manifest](data_sources/manifest.json) and
[Date Fruit manifest](data_sources/date_fruit.json). The archived
statistical analyses and figures can be reproduced without preparing data.

## Reproducing the benchmark

For a quick end-to-end check, prepare just Date Fruit and run all
20 configurations with GNB and a reduced wrapper budget.

```bash
python scripts/prepare_data.py --dataset-panel revision --dataset date_fruit
python experiments/80-20/run_gnb_comparison.py --dataset date_fruit --learners GNB --budget 200 --workers 2
```

For the full benchmark, prepare all datasets as above, then run the
main comparison and the two ablation stages.

```bash
python experiments/80-20/run_gnb_comparison.py --learners GNB NC OLS DT --lambda 0 --workers 24
python experiments/80-20/run_ablations.py --workers 24
python experiments/80-20/run_ablations.py --include-lite --workers 24
```

Adjust the worker count to the available hardware. Run the same command
to resume. The smoke run writes to `runs/80-20/smoke/` and the full runs
write to their respective directories under `runs/80-20/`.

## Reproducing the statistical analyses

```bash
python experiments/80-20/summarize_results.py --verify-archive --heatmap
```

The script takes the two archived task tables and rebuilds overall and
per-learner rankings, paired results with W/T/L counts, dataset-bootstrap
intervals, Wilcoxon tests with Holm correction, and the exploratory
dataset-clustered regression. It writes CSV summaries, the corresponding
LaTeX tables, and Figure 2 to `runs/80-20/statistics/`. Use
`--main` and `--ablations` to supply other complete task tables and
`--output` to change the destination.

## Reproducing the figures

```bash
python experiments/80-20/render_figures.py
```

This generates Figures 2–6 in PDF, PNG and SVG under `runs/80-20/figures/`
from the archived statistical and checkpoint tables.
[Commands to rebuild the checkpoint analyses](experiments/80-20/README.md#reproduce-figures-26)

## Archived results

The [revised results](results/80-20/README.md) include 2,400 main task rows
and 960 ablation task rows, with 120 shared full-TiDE references. The
[analysis archive](results/80-20/analysis/README.md) includes the figures,
convergence events, fixed checkpoints, budget analysis and source tables.
See [CITATION.cff](CITATION.cff) for software citation metadata.

## Historical benchmark

The [historical reproduction guide](docs/historical-benchmark.md) covers the
original 60/20/20 protocol and the
[v1.0.0 release](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v1.0.0).

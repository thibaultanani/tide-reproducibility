# Revised TiDE benchmark

This experiment compares 20 configurations across 30 binary classification
datasets and four downstream learners (GNB, NC, OLS and DT). The revised panel
replaces Authorship with [Date Fruit](../../data_sources/date_fruit.json).
Date Fruit contains 898 fruits and 34 quantitative predictors. The positive
class is Sukkary (204 observations).

The experiment uses one stratified 80/20 Train–Test partition per dataset. Train
combines the first archived Train and Validation splits. The original 20% Test
split is held out during selection. The unpenalized benchmark uses mean
balanced accuracy over the same five fixed stratified Train folds for all
methods.

- Wrappers return the best mask evaluated during their search. The budget is
  10,000 distinct masks per task, including initialization. Sequential searches
  may finish earlier. NSGA-II also minimizes cardinality during search.
- Ranking methods select a prefix size from a rounded geometric grid using
  rankings fitted separately within each fold. They refit their ranking on
  all of Train before returning the selected prefix.
- The learner is refitted on all of Train with the frozen mask and evaluated
  against All features on the same Test split. The eight-configuration ablation
  study adds TiDE-Lite to full TiDE and its six individual ablations.

[Archived results and statistical comparisons](../../results/80-20/README.md)

## Reproduce the benchmark

From the repository root, use Python 3.12 on Linux or macOS and install the
[pinned dependencies](../../requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py --dataset-panel revision
python experiments/80-20/run_gnb_comparison.py --learners GNB NC OLS DT --lambda 0 --workers 24
python experiments/80-20/run_ablations.py --workers 24
python experiments/80-20/run_ablations.py --include-lite --workers 24
```

Preparation uses the original data providers and checks the raw files,
prepared arrays and split hashes. Supply local source files with
`--raw-dir` for offline preparation. Adjust `--workers` to fit the machine.
Tasks run in separate processes with one numerical thread per worker.

Outputs are written under `runs/80-20/`. The comparison generates
`lambda0-comparison/ranking-overall.csv` and per-learner tables. The last
ablation command reuses the first ablation run and generates
`lambda0-ablations-with-lite/summary-overall.csv`. Each learner has a frozen
selection plan, task-level results, and a protocol manifest with source and
input hashes. To resume, rerun the same command with the same settings.

The optional `--lambda 2` comparison subtracts twice the standard error
of the five paired fold-level BA differences against All features from the
mean Train-CV BA. Its results are written to separate directories.

The [historical release](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v1.0.0)
contains the original 60/20/20 experiment and its archived results.

### Quick end-to-end check

```bash
python scripts/prepare_data.py --dataset-panel revision --dataset date_fruit
python experiments/80-20/run_gnb_comparison.py --dataset date_fruit --learners GNB --budget 200 --workers 2
```

This runs all 20 configurations and writes to
`runs/80-20/smoke/date_fruit-budget-200/lambda0-comparison/gnb/`.

## Reproduce the statistical analyses and Figure 2

```bash
python -m pip install -r requirements.txt -r experiments/80-20/requirements-analysis.txt
python experiments/80-20/summarize_results.py --verify-archive --heatmap
```

The script rebuilds the rankings, paired Test BA and rank comparisons,
dataset-bootstrap confidence intervals, Holm-adjusted signed-rank tests
and exploratory learner regression from the two task tables under
`results/80-20/`. It writes the CSVs, LaTeX tables and rank heatmap
under `runs/80-20/statistics/`. The `--verify-archive` flag also
checks the rebuilt statistics and the published archive fingerprints.

## Reproduce Figures 2–6

Regenerate the figures in PDF, PNG and SVG from the
[archived analysis tables](../../results/80-20/analysis/README.md).

```bash
python -m pip install -r requirements.txt -r experiments/80-20/requirements-analysis.txt
python experiments/80-20/render_figures.py
```

With the revised datasets prepared, replay the Train-CV searches or
recompute the checkpoint Test scores as needed.

```bash
python experiments/80-20/replay_train_cv.py --panel search --workers 24
python experiments/80-20/replay_train_cv.py --panel ablations --workers 24
python experiments/80-20/score_budget_checkpoints.py --workers 4
```

The two replay commands verify each final mask and Train-CV score against the
published selection and resume from completed task files. The ablation command
uses the 120 archived full-TiDE trajectories by default. Pass
`--full-tide-events runs/80-20/analysis/search/train_cv_events.csv.gz` to use
newly replayed full-TiDE trajectories. The budget scorer uses the frozen
published checkpoint masks by default and verifies the 960 full-budget Test
scores and the All features baselines. Pass `--checkpoints` to use a reproduced
checkpoint table. Analysis outputs are written under `runs/80-20/analysis/`
and rendered figures under `runs/80-20/figures/`.

## Check the implementation

After installing the pinned packages, run the focused regression tests
and the synthetic end-to-end 80/20 check from the repository root.

```bash
PYTHONPATH=src python -m unittest discover -s tests
python scripts/prepare_data.py --dataset-panel revision --verify-only
```

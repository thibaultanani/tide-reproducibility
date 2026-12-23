# Revised 80/20 benchmark analyses

These are the manuscript's Figures 2–6 and their source tables. They use the
same repeat, split and learners as the
[archived benchmark](../README.md).

| Analysis | Figure | Source data |
|---|---|---|
| Mean Test ranks | [Figure 2](statistics/figure-2.pdf) | [Rank heatmap data](statistics/mean-test-ranks.csv) |
| Search convergence | [Figure 3](search/figure-3.pdf) | [Curve summary](search/train_cv_convergence_summary.csv), [events](search/train_cv_events.csv.gz), [fixed checkpoints](search/train_cv_checkpoints.csv.gz) |
| Budget and Test gain | [Figure 4](budget/figure-4.pdf) | [Budget summary](budget/budget_gain_summary.csv), [task-level Test scores](budget/budget_gain_by_task.csv.gz) |
| Performance, parsimony and cost | [Figure 5](tradeoffs/figure-5.pdf) | [Method summary](tradeoffs/method_summary.csv), [LaTeX table](tradeoffs/appendix-main-benchmark-summary.tex) |
| TiDE ablations | [Figure 6](ablations/figure-6.pdf) | [Curve summary](ablations/train_cv_convergence_summary.csv), [events](ablations/train_cv_events.csv.gz), [fixed checkpoints](ablations/train_cv_checkpoints.csv.gz), [LaTeX summary](ablations/appendix-tide-ablation-summary.tex), [paired LaTeX table](ablations/tide-ablation-statistical-comparison.tex) |

Each convergence archive contains 960 trajectories and 19,200 fixed checkpoints,
spaced 500 distinct evaluations apart. The event tables also capture each
strict improvement in the best Train-CV BA. A row can be both an improvement
and a fixed checkpoint. Each row gives the selected mask, cardinality,
Train-CV BA, evaluations spent and remaining, and elapsed selector search time
since the folds were constructed. Feature indices are zero-based. The
ablation archive reuses 120 full-TiDE trajectories from the main replay.

The budget analysis freezes the incumbent Train-CV mask at each checkpoint,
refits the learner on the 80% training split, and reports paired gains on the
original 20% Test split. The final-mask panel counts a mask from the first
fixed checkpoint that selects it. Figures 5 and 6 use the original recorded
selection times. The linear segment around zero in Figure 5 shows the
zero-selection-time All features reference.

The main [paired comparisons](statistics/tide-statistical-comparison.tex)
and [exploratory regression appendix](statistics/tide-exploratory-regression-appendix.tex)
are also available in LaTeX.

See the [reproduction commands](../../../experiments/80-20/README.md#reproduce-figures-26)
and [analysis provenance](provenance.json).

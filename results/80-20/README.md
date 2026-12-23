# Revised 80/20 benchmark results

These tables cover one stratified Train–Test partition for each of the 30
datasets in the revised panel (Date Fruit in place of Authorship), four
learners (GNB, NC, OLS and DT), and the shared unpenalized objective
(`λ = 0`). The 80% training split uses five fixed stratified CV folds for
selection. Each final mask is scored on the corresponding 20% Test split.
The partition had previously been examined during protocol development, so
these results are exploratory. [Protocol and reproduction commands](../../experiments/80-20/README.md)

[Figures 3–6, checkpoint traces, and budget analysis](analysis/README.md)

## Main comparison

TiDE led the 20 configurations in mean Test rank (8.40) and mean Test
balanced accuracy (83.27%). Its mean gain over All features was 2.61
percentage points (95% dataset bootstrap interval [1.73, 3.63]), with 50.0%
of predictors retained on average. Its mean lead over GA, the second method
by mean Test balanced accuracy, was 0.07 points (95% interval [−0.12, +0.28]).

| File | Contents |
|---|---|
| [Task results](main/task_results.csv) | 2,400 rows across 20 configurations, with the selected masks and scores |
| [Overall ranking](main/ranking-overall.csv) and [ranking by learner](main/ranking-by-learner.csv) | Test BA, mean rank, feature retention and comparisons with All features |
| [Paired comparisons](main/pairwise.csv) | Full TiDE against all 19 comparators |
| [Exploratory learner regression](main/learner-regression.csv) and [learner contrasts](main/learner-contrasts.csv) | Dataset-clustered regression of TiDE's advantage over the mean of the other methods |

## TiDE ablations

TiDE-Lite had the best mean Test rank among the eight configurations (4.26).
Full TiDE achieved a mean Test rank of 4.35 and Test balanced accuracy of
83.27%. TiDE-NR had the highest mean Test balanced accuracy (83.30%). The
120 full-TiDE rows in this study are the same rows as in the main comparison.

| File | Contents |
|---|---|
| [Task results](ablations/task_results.csv) | 960 rows covering full TiDE and its seven variants |
| [Overall summary](ablations/summary-overall.csv) and [summary by learner](ablations/summary-by-learner.csv) | Test BA, mean rank, feature retention and comparisons with full TiDE |
| [Paired comparisons](ablations/pairwise.csv) | Full TiDE against all seven variants |
| [Summary for the original six ablations](ablations/summary-original-six-ablations.csv) | Full TiDE and its six individual ablations, with ranks calculated among these seven configurations |

## Reading the tables

- Task-level `test_ba` and `train_cv_ba` use the 0–1 scale. Summary means
  with a `_pct` suffix are percentages. Paired differences with a `_pp` suffix
  are percentage points. The `candidate` column lists zero-based feature indices.
- Ranks use Test BA rounded to 12 decimal places within each dataset–learner
  pair, with average ranks for ties. Wins, ties and losses use paired Test BA
  with a tolerance of 10⁻¹². Positive differences in the paired comparison
  tables favour full TiDE.
- The summary tables use 8,000 bootstrap replicates. The paired comparison
  tables use 8,000 for the main study and 20,000 for the ablations. The
  summaries and paired tables use different bootstrap draws. Resampling keeps
  each dataset and its learners together. Confidence intervals are
  unadjusted percentile intervals. The two-sided dataset-level Wilcoxon
  tests use Holm adjustment separately for Test BA and rank in each study.
  The exploratory regression clusters standard errors by dataset and uses
  log₂ sample size, log₂ predictor count and class imbalance as covariates.
  Its BA effects are in percentage points. [Statistical routines](../../scripts/summarize.py)
- The archive contains the terminal masks and scores. The protocol manifest
  records the data, split and implementation checksums and the fingerprints
  of the source exports. [Protocol manifest](protocol.json)

The original 60/20/20 benchmark is archived in the
[v1.0.0 release](https://github.com/thibaultanani/tide-reproducibility/releases/tag/v1.0.0).

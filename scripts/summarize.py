#!/usr/bin/env python3
"""Rebuild the primary manuscript summaries from published or rerun tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from scipy.stats import t as t_distribution
from scipy.stats import wilcoxon

from study import ABLATIONS, LEARNERS, MAIN, METHODS, TASK_KEYS, TIDE

ROOT = Path(__file__).resolve().parents[1]
LABELS = METHODS
ZERO_TOL = TOL = 1e-12
MAIN_BOOTSTRAP = 8_000
MAIN_SEED = 20261202


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    count = len(p_values)
    for position, index in enumerate(order):
        running = max(running, (count - position) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, n_boot: int
) -> tuple[float, float]:
    """Dataset-level percentile bootstrap confidence interval for a mean."""
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(
        axis=1
    )
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def comparison_order(cells: pd.DataFrame) -> list[str]:
    overall = cells.groupby("method").test_rank.mean().sort_values(kind="stable")
    return [method for method in overall.index if method != "tide_gamma0"]


def compute_statistical_table(
    cells: pd.DataFrame, n_boot: int, seed: int
) -> pd.DataFrame:
    """Reproduce the manuscript table with dataset as the inferential unit.

    Test BA is first averaged over repetitions. Ranks are then computed among
    all benchmark methods within each dataset--learner pair. Both paired
    quantities are averaged over the four learners within a dataset before
    bootstrap confidence intervals and Wilcoxon tests are computed.
    """
    ba_wide = cells.pivot(
        index=["dataset", "learner_label"], columns="method", values="test_ba"
    )
    rank_wide = cells.pivot(
        index=["dataset", "learner_label"], columns="method", values="test_rank"
    )
    competitors = comparison_order(cells)
    rng = np.random.default_rng(seed)
    rows = []
    ba_pvalues = []
    rank_pvalues = []
    for method in competitors:
        ba_dataset = (
            (ba_wide["tide_gamma0"] - ba_wide[method]).groupby(level="dataset").mean()
        )
        rank_dataset = (
            (rank_wide[method] - rank_wide["tide_gamma0"])
            .groupby(level="dataset")
            .mean()
        )
        ba_values = ba_dataset.to_numpy()
        rank_values = rank_dataset.to_numpy()
        ba_low, ba_high = bootstrap_mean_ci(ba_values, rng, n_boot)
        rank_low, rank_high = bootstrap_mean_ci(rank_values, rng, n_boot)
        nonzero_ba = ba_values[~np.isclose(ba_values, 0.0, atol=ZERO_TOL)]
        nonzero_rank = rank_values[~np.isclose(rank_values, 0.0, atol=ZERO_TOL)]
        ba_p = (
            1.0
            if not len(nonzero_ba)
            else wilcoxon(nonzero_ba, alternative="two-sided", method="auto").pvalue
        )
        rank_p = (
            1.0
            if not len(nonzero_rank)
            else wilcoxon(nonzero_rank, alternative="two-sided", method="auto").pvalue
        )
        learner_differences = ba_wide["tide_gamma0"] - ba_wide[method]
        rows.append(
            {
                "method": method,
                "method_label": LABELS[method],
                "delta_ba_pp": ba_values.mean() * 100,
                "ba_ci_low_pp": ba_low * 100,
                "ba_ci_high_pp": ba_high * 100,
                "p_ba_raw": ba_p,
                "delta_rank": rank_values.mean(),
                "rank_ci_low": rank_low,
                "rank_ci_high": rank_high,
                "p_rank_raw": rank_p,
                "wins": int((learner_differences > ZERO_TOL).sum()),
                "ties": int(np.isclose(learner_differences, 0.0, atol=ZERO_TOL).sum()),
                "losses": int((learner_differences < -ZERO_TOL).sum()),
                "n_datasets": len(ba_values),
                "n_dataset_learner_pairs": len(learner_differences),
            }
        )
        ba_pvalues.append(ba_p)
        rank_pvalues.append(rank_p)
    table = pd.DataFrame(rows)
    table["p_ba_holm"] = holm(np.asarray(ba_pvalues))
    table["p_rank_holm"] = holm(np.asarray(rank_pvalues))
    return table


def bootstrap(values: np.ndarray) -> tuple[float, float]:
    indices = np.random.default_rng(20261204).integers(
        0, len(values), size=(20_000, len(values))
    )
    return tuple(np.quantile(values[indices].mean(axis=1), [0.025, 0.975]))


def ablation_comparison(
    values: pd.DataFrame, *, is_rank: bool, variants: dict[str, str] = ABLATIONS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Positive differences always favour full TiDE. Ranks are better when lower.
    direction = -1 if is_rank else 100
    pairwise = direction * values.rsub(values[TIDE], axis="index")
    pairwise = pairwise.drop(columns=TIDE)
    pairwise = pairwise.mask(pairwise.abs().le(TOL), 0)
    dataset_deltas = pairwise.groupby(level="dataset").mean()
    rows = []
    for method, label in variants.items():
        dataset_values = dataset_deltas[method].to_numpy()
        ci_low, ci_high = bootstrap(dataset_values)
        # Round before ranking signed differences to avoid floating-point tie artifacts.
        signed = np.round(dataset_values, decimals=10 if not is_rank else 12)
        p = (
            wilcoxon(signed[signed != 0], alternative="two-sided").pvalue
            if signed.any()
            else 1.0
        )
        comparison = pairwise[method]
        rows.append(
            dict(
                method=method,
                label=label,
                delta=dataset_values.mean(),
                ci_low=ci_low,
                ci_high=ci_high,
                p_raw=p,
                wins=int(comparison.gt(0).sum()),
                ties=int(comparison.eq(0).sum()),
                losses=int(comparison.lt(0).sum()),
            )
        )
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_raw.to_numpy())
    return table, pairwise


def fit_clustered_ols(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    dummies = pd.get_dummies(data.learner_label, dtype=float).reindex(
        columns=["OLS", "NC", "DT"], fill_value=0.0
    )
    x = np.column_stack(
        (
            np.ones(len(data)),
            data[["log2_n", "log2_p", "imbalance_index"]].to_numpy(),
            dummies.to_numpy(),
        )
    )
    names = [
        "Intercept",
        "log2(n)",
        "log2(p)",
        "Imbalance",
        "Learner: OLS vs GNB",
        "Learner: NC vs GNB",
        "Learner: DT vs GNB",
    ]
    y = data.tide_relative_advantage_ba.to_numpy()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((x.shape[1], x.shape[1]))
    for dataset in data.dataset.unique():
        indices = data.dataset.eq(dataset).to_numpy()
        score = x[indices].T @ residual[indices]
        meat += np.outer(score, score)
    n, k, clusters = len(data), x.shape[1], data.dataset.nunique()
    cr1 = (clusters / (clusters - 1)) * ((n - 1) / (n - k))
    covariance = cr1 * bread @ meat @ bread
    se = np.sqrt(np.diag(covariance))
    t_values = beta / se
    degrees_freedom = clusters - 1
    p_values = 2 * t_distribution.sf(np.abs(t_values), degrees_freedom)
    critical = t_distribution.ppf(0.975, degrees_freedom)
    coefficients = pd.DataFrame(
        {
            "term": names,
            "estimate_ba": beta,
            "robust_se": se,
            "t": t_values,
            "df_cluster": degrees_freedom,
            "p_value": p_values,
            "ci95_low": beta - critical * se,
            "ci95_high": beta + critical * se,
        }
    )

    # Global Wald test of the three learner indicators, with an F reference
    # using the number of clusters minus one denominator degrees of freedom.
    learner_indices = np.array([4, 5, 6])
    b_learner = beta[learner_indices]
    cov_learner = covariance[np.ix_(learner_indices, learner_indices)]
    wald = float(b_learner.T @ np.linalg.inv(cov_learner) @ b_learner)
    global_p = float(
        f_distribution.sf(
            wald / len(learner_indices), len(learner_indices), degrees_freedom
        )
    )

    contrasts = []
    contrast_vectors = {
        "GNB minus OLS": np.array([0, 0, 0, 0, -1, 0, 0], dtype=float),
        "GNB minus NC": np.array([0, 0, 0, 0, 0, -1, 0], dtype=float),
        "GNB minus DT": np.array([0, 0, 0, 0, 0, 0, -1], dtype=float),
        "GNB minus mean(OLS, NC, DT)": np.array(
            [0, 0, 0, 0, -1 / 3, -1 / 3, -1 / 3], dtype=float
        ),
    }
    for label, vector in contrast_vectors.items():
        estimate = float(vector @ beta)
        contrast_se = float(np.sqrt(vector @ covariance @ vector))
        statistic = estimate / contrast_se
        p_value = float(2 * t_distribution.sf(abs(statistic), degrees_freedom))
        contrasts.append(
            {
                "contrast": label,
                "estimate_ba": estimate,
                "robust_se": contrast_se,
                "t": statistic,
                "df_cluster": degrees_freedom,
                "p_value": p_value,
                "ci95_low": estimate - critical * contrast_se,
                "ci95_high": estimate + critical * contrast_se,
            }
        )
    contrasts = pd.DataFrame(contrasts)
    contrasts["p_holm"] = holm(contrasts.p_value.to_numpy())
    summary = {
        "n_observations": n,
        "n_datasets": clusters,
        "n_competing_methods": 19,
        "global_learner_wald_chi2": wald,
        "global_learner_F": wald / len(learner_indices),
        "global_learner_df_num": len(learner_indices),
        "global_learner_df_den": degrees_freedom,
        "global_learner_p": global_p,
        "cluster_covariance": "CR1",
        "reference_learner": "GNB",
    }
    return coefficients, contrasts, summary


def load_tasks(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path, float_precision="round_trip")
    frames = []
    for learner in LEARNERS:
        table = path / learner / "results.csv"
        if table.is_file():
            frames.append(
                pd.read_csv(table, float_precision="round_trip").assign(
                    learner_label=learner
                )
            )
    if not frames:
        raise ValueError(f"No results in {path}")
    return pd.concat(frames, ignore_index=True)


def panel_cells(
    tasks: pd.DataFrame, methods: list[str], datasets: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = tasks.loc[tasks.method.isin(methods)].copy()
    expected = pd.MultiIndex.from_product(
        [datasets, LEARNERS, range(1, 11), methods], names=TASK_KEYS
    )
    actual = pd.MultiIndex.from_frame(panel[TASK_KEYS])
    if (
        not actual.is_unique
        or len(expected.symmetric_difference(actual))
        or not np.isfinite(panel.test_ba).all()
    ):
        raise ValueError(
            "Expected the full 30-dataset, four-learner, ten-repetition panel"
        )
    means = panel.groupby(
        ["dataset", "learner_label", "method"], as_index=False
    ).test_ba.mean()
    means["test_rank"] = means.groupby(["dataset", "learner_label"]).test_ba.transform(
        lambda values: values.round(12).rank(ascending=False, method="average")
    )
    return panel, means


def performance_summary(
    tasks: pd.DataFrame, cells: pd.DataFrame, dimensions: pd.Series
) -> pd.DataFrame:
    tasks = tasks.assign(
        selected_pct=100 * tasks.cardinality / tasks.dataset.map(dimensions)
    )
    out = cells.groupby("method").agg(
        mean_test_ba=("test_ba", "mean"), mean_test_rank=("test_rank", "mean")
    )
    out["mean_test_ba_pct"] = 100 * out.pop("mean_test_ba")
    out = out.join(
        cells.groupby(["method", "learner_label"])
        .test_rank.mean()
        .unstack()
        .add_prefix("mean_test_rank_")
    )
    out = out.join(
        tasks.groupby("method").agg(
            mean_selected_features_pct=("selected_pct", "mean"),
            mean_recorded_task_seconds=("selection_seconds", "mean"),
            n_runs=("test_ba", "size"),
        )
    )
    out.insert(0, "method_label", out.index.map(METHODS))
    return out.sort_values("mean_test_rank")


def write_main(
    tables: Path, tasks: pd.DataFrame, cells: pd.DataFrame, metadata: pd.DataFrame
) -> None:
    performance_summary(tasks, cells, metadata.p).to_csv(
        tables / "main_performance.csv"
    )
    compute_statistical_table(cells, MAIN_BOOTSTRAP, MAIN_SEED).to_csv(
        tables / "main_paired_tests.csv", index=False
    )

    ba = cells.pivot(
        index=["dataset", "learner_label"], columns="method", values="test_ba"
    )
    gain = (ba[TIDE] - ba.drop(columns=TIDE).mean(axis=1)).rename(
        "tide_relative_advantage_ba"
    )
    data = gain.reset_index().join(metadata[["n", "p", "n0", "n1"]], on="dataset")
    data = data.assign(
        log2_n=np.log2(data.n),
        log2_p=np.log2(data.p),
        imbalance_index=1 - 2 * data[["n0", "n1"]].min(axis=1) / data.n,
    )
    coefficients, contrasts, model = fit_clustered_ols(data)
    coefficients.to_csv(tables / "heterogeneity_coefficients.csv", index=False)
    contrasts.to_csv(tables / "heterogeneity_contrasts.csv", index=False)
    (tables / "heterogeneity_summary.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf-8"
    )


def write_ablations(
    tables: Path, tasks: pd.DataFrame, cells: pd.DataFrame, metadata: pd.DataFrame
) -> None:
    performance_summary(tasks, cells, metadata.p).to_csv(
        tables / "ablation_performance.csv"
    )
    for statistic, column in (("ba", "test_ba"), ("rank", "test_rank")):
        wide = cells.pivot(
            index=["dataset", "learner_label"], columns="method", values=column
        )
        table, _ = ablation_comparison(wide, is_rank=(statistic == "rank"))
        table.to_csv(tables / f"ablation_paired_{statistic}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "task_results.csv.gz",
        help="Published task CSV or the output directory from run_benchmark.py.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "analysis")
    parser.add_argument("--panel", choices=("main", "ablation", "all"), default="all")
    args = parser.parse_args()
    metadata_file = ROOT / "data_sources" / "manifest.json"
    metadata = pd.DataFrame(
        json.loads(metadata_file.read_text(encoding="utf-8"))["datasets"]
    ).set_index("id")
    tasks = load_tasks(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.panel in {"main", "all"}:
        panel, cells = panel_cells(tasks, list(MAIN), metadata.index.tolist())
        write_main(args.output, panel, cells, metadata)
    if args.panel in {"ablation", "all"}:
        panel, cells = panel_cells(tasks, [TIDE, *ABLATIONS], metadata.index.tolist())
        write_ablations(args.output, panel, cells, metadata)
    print(f"Rebuilt the {args.panel} analysis tables in {args.output}")


if __name__ == "__main__":
    main()

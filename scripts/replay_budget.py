#!/usr/bin/env python3
"""Recalculate Test gains and final candidate availability at restricted budgets."""
from __future__ import annotations

import argparse
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from run_benchmark import ROOT, load_benchmark30_task, score
from study import LEARNERS, MAIN
from summarize import load_tasks

METHODS = (
    "tide_gamma0",
    "dbde_peng2016",
    "nsga2",
    "de_best1_bin",
    "de_pbest1_bin",
    "de_rand1_bin",
    "genetic_algorithm",
    "local_search_restarts",
)
TASK = ["dataset", "learner_label", "repeat"]
RUN = [*TASK, "method"]
MASK = [*TASK, "candidate"]
BUDGET_GRID = list(range(0, 10_001, 1_000))
MAX_BUDGET = BUDGET_GRID[-1]
NUM_DATASETS = 30


def select_subsets(candidates: pd.DataFrame) -> pd.DataFrame:
    # One row per checkpoint: zero makes All win ties, then the earliest wins.
    ordered = candidates.sort_values(
        ["validation_ba", "checkpoint"], ascending=[False, True]
    )
    cols = [*RUN, "candidate", "checkpoint", "validation_ba"]
    return pd.concat(
        [
            ordered.loc[ordered.checkpoint.le(budget), cols]
            .drop_duplicates(RUN)
            .assign(budget_evaluations=budget)
            for budget in BUDGET_GRID
        ],
        ignore_index=True,
    )


def score_split(
    root: Path, dataset: str, repeat: int, learner_masks: pd.DataFrame
) -> list[tuple]:
    X, y, train, validation, test, _ = load_benchmark30_task(root, dataset, repeat)
    development = np.concatenate([train, validation])
    dev_X, dev_y, test_X, test_y = X[development], y[development], X[test], y[test]
    return [
        (
            dataset,
            learner_label,
            repeat,
            mask,
            score(
                dev_X,
                dev_y,
                test_X,
                test_y,
                tuple(map(int, mask.split(","))),
                dataset,
                learner,
            ),
        )
        for learner_label, mask, learner in learner_masks.itertuples(
            index=False, name=None
        )
    ]


def replay(candidates, results, root: Path, workers: int) -> pd.DataFrame:
    choices = select_subsets(candidates)
    archived = results[
        ["candidate", "selected_checkpoint", "validation_ba", "test_ba"]
    ].add_suffix("_archived")
    final = (
        choices.loc[choices.budget_evaluations.eq(MAX_BUDGET)]
        .set_index(RUN)
        .join(archived)
    )
    if (
        not final.candidate.eq(final.candidate_archived).all()
        or not final.validation_ba.eq(final.validation_ba_archived).all()
        or not final.checkpoint.eq(
            final.selected_checkpoint_archived.replace("all", "0").astype(int)
        ).all()
    ):
        raise ValueError(
            "Validation replay did not reproduce the archived choices at 10,000 evaluations"
        )

    # Freeze all Validation choices first. Test scoring only sees those masks.
    distinct = (
        choices[[*RUN, "candidate"]]
        .join(results.learner, on=RUN)[[*MASK, "learner"]]
        .drop_duplicates()
    )
    print(
        f"Reconstructed {len(choices):,} budget choices. Scoring {len(distinct):,} distinct fits "
        f"with up to {workers} workers.",
        flush=True,
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=workers)(
            delayed(score_split)(
                root, dataset, repeat, masks[["learner_label", "candidate", "learner"]]
            )
            for (dataset, repeat), masks in distinct.groupby(
                ["dataset", "repeat"], sort=True
            )
        )
    evaluated = pd.DataFrame(
        [row for block in rows for row in block], columns=[*MASK, "test_ba"]
    )
    replayed = choices.merge(evaluated, on=MASK, validate="many_to_one")
    base = results.xs("all", level="method").test_ba.rename("all_test_ba")
    replayed = replayed.join(base, on=TASK)
    zero = replayed.loc[replayed.budget_evaluations.eq(0)]
    full = replayed.loc[replayed.budget_evaluations.eq(MAX_BUDGET)].set_index(RUN)
    np.testing.assert_allclose(
        zero.test_ba,
        zero.all_test_ba,
        rtol=0,
        atol=1e-14,
        err_msg="Budget-zero Test BA differs from the main All baseline",
    )
    np.testing.assert_allclose(
        full.test_ba,
        final.test_ba_archived.reindex(full.index),
        rtol=0,
        atol=1e-14,
        err_msg="Full-budget Test BA differs from the main benchmark",
    )
    replayed["test_ba_gain_pp"] = 100 * (replayed.test_ba - replayed.all_test_ba)
    replayed.loc[replayed.checkpoint.eq(0), "test_ba_gain_pp"] = 0.0
    return replayed.sort_values([*RUN, "budget_evaluations"])


def summarize(results: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    dimensions = ["method", "budget_evaluations"]
    means = (
        results.groupby(["dataset", *dimensions])
        .test_ba_gain_pp.mean()
        .unstack(dimensions)
    )
    if (
        means.shape != (NUM_DATASETS, len(METHODS) * len(BUDGET_GRID))
        or means.isna().any().any()
    ):
        raise ValueError("Incomplete budget replay for the dataset bootstrap")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        NUM_DATASETS, np.full(NUM_DATASETS, 1 / NUM_DATASETS), size=draws
    )
    bootstrap = weights @ means.to_numpy() / NUM_DATASETS
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    curves = means.mean().rename("mean_test_ba_gain_pp").reset_index()
    curves["gain_ci95_low_pp"], curves["gain_ci95_high_pp"] = low, high
    final_checkpoints = (
        results.loc[results.budget_evaluations.eq(MAX_BUDGET)]
        .groupby("method")
        .checkpoint
    )
    curves["cumulative_selected_pct"] = [
        100 * final_checkpoints.get_group(method).le(budget).mean()
        for method, budget in curves[dimensions].itertuples(index=False, name=None)
    ]
    curves["n_tasks"] = curves.method.map(final_checkpoints.size())
    curves["label"] = curves.method.map(MAIN)
    return curves.set_index("method").loc[list(METHODS)].reset_index()


def load_archives(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    published = path / "task_results.csv.gz"
    if published.is_file():
        tasks = load_tasks(published)
        candidates = pd.read_csv(
            path / "candidate_validation.csv.gz",
            float_precision="round_trip",
            dtype={"checkpoint_evaluations": str, "candidate": str},
        )
    else:
        tasks = load_tasks(path)
        candidates = pd.concat(
            [
                pd.read_csv(
                    path / learner / "candidate_validation.csv",
                    float_precision="round_trip",
                    dtype={"checkpoint_evaluations": str, "candidate": str},
                ).assign(learner_label=learner)
                for learner in LEARNERS
            ],
            ignore_index=True,
        )
    tasks = tasks.loc[tasks.method.isin([*METHODS, "all"])].set_index(RUN)
    candidates = candidates.loc[candidates.method.isin(METHODS)].copy()
    candidates["checkpoint"] = candidates.checkpoint_evaluations.replace(
        "all", "0"
    ).astype(int)
    expected = tasks.loc[
        tasks.index.get_level_values("method") != "all", "candidate_count"
    ]
    if (
        len(tasks) != 10_800
        or len(expected) != 9_600
        or not tasks.index.is_unique
        or not tasks.groupby(level="method").size().eq(1_200).all()
        or candidates.duplicated([*RUN, "checkpoint"]).any()
        or not candidates.groupby(RUN).size().reindex(expected.index).eq(expected).all()
        or not candidates.checkpoint.between(0, MAX_BUDGET).all()
        or not candidates.source.eq("all").eq(candidates.checkpoint.eq(0)).all()
    ):
        raise ValueError("Expected the complete eight-method archive and All baseline")
    return candidates, tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results",
        help="Published results directory or the output directory from run_benchmark.py.",
    )
    parser.add_argument(
        "--benchmark-root", type=Path, default=ROOT / "data" / "benchmark30"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "analysis")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    candidates, original = load_archives(args.input)
    tasks = replay(candidates, original, args.benchmark_root, args.workers)
    args.output.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(
        args.output / "budget_gain_by_task.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    summarize(tasks, 10_000, 20261205).to_csv(
        args.output / "budget_gain.csv", index=False
    )
    print(f"Replayed {len(tasks):,} budget choices in {args.output}")


if __name__ == "__main__":
    main()

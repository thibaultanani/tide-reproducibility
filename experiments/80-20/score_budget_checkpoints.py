#!/usr/bin/env python3
"""Score the fixed 80/20 budget choices against the paired full-feature baseline."""
from __future__ import annotations

import argparse
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import replay_train_cv as cv_replay
from run_pilot import RUNS, fit_and_score


PAIR = ["dataset", "learner"]
TASK = [*PAIR, "method"]
BUDGETS = cv_replay.CHECKPOINTS
NUM_DATASETS = 30


def load_choices(checkpoints):
    tasks, _config = cv_replay.load_plan("search")
    reference = pd.DataFrame(tasks).set_index(TASK, verify_integrity=True).sort_index()
    cols = [*TASK, "candidate", "cardinality", "fold_seed", "train_cv_ba", "evaluations_used"]
    choices = pd.read_csv(
        checkpoints, usecols=cols,
        dtype={"candidate": str}, float_precision="round_trip",
    ).rename(columns={"evaluations_used": "budget_evaluations"})
    checkpoint_key = [*TASK, "budget_evaluations"]
    observed = choices.set_index(checkpoint_key, verify_integrity=True).index
    expected = pd.MultiIndex.from_tuples(
        [(*key, budget) for key in reference.index for budget in BUDGETS], names=checkpoint_key,
    )
    if not observed.sort_values().equals(expected.sort_values()):
        raise ValueError("The checkpoint table must contain all 20 budgets for every search")
    if not choices.fold_seed.eq(choices.join(reference.fold_seed, on=TASK, rsuffix="_original").fold_seed_original).all():
        raise ValueError("Checkpoint fold seeds differ from the original benchmark")
    final = choices[choices.budget_evaluations.eq(BUDGETS[-1])].set_index(TASK).sort_index()
    if not final.candidate.equals(reference.candidate):
        raise ValueError("Final checkpoint masks differ from the original benchmark")
    np.testing.assert_allclose(final.train_cv_ba, reference.train_cv_ba, atol=1e-12, rtol=0)

    choices = choices.join(final.candidate.rename("final_candidate"), on=TASK)
    is_final_mask = choices.candidate.eq(choices.final_candidate)
    first_final = (
        choices[is_final_mask].groupby(TASK).budget_evaluations.min()
        .rename("first_final_choice_checkpoint")
    )
    choices = choices.join(first_final, on=TASK)
    if not is_final_mask.eq(choices.budget_evaluations.ge(choices.first_final_choice_checkpoint)).all():
        raise ValueError("A task switched away from the final incumbent after reaching it")
    return choices.drop(columns="final_candidate")


def score_fixed_masks(dataset, learner, candidates):
    data_root = cv_replay.BENCHMARK
    X, y, train = cv_replay.load_training(data_root, dataset)
    with np.load(data_root / "splits" / f"{dataset}.npz") as split:
        test = split["r00_test"]
    data = X[train], y[train], X[test], y[test]
    all_indices = tuple(range(X.shape[1]))
    baseline = fit_and_score(*data, all_indices, learner, dataset)
    output = []
    for candidate in candidates:
        indices = tuple(map(int, candidate.split(",")))
        score = baseline if indices == all_indices else fit_and_score(*data, indices, learner, dataset)
        output.append((dataset, learner, candidate, score, baseline))
    return output


def replay(checkpoints, workers):
    choices = load_choices(checkpoints)
    distinct = choices[[*PAIR, "candidate"]].drop_duplicates()
    print(f"Scoring {len(distinct):,} distinct masks for {len(choices):,} frozen choices.", flush=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        blocks = Parallel(n_jobs=workers)(
            delayed(score_fixed_masks)(dataset, learner, masks.candidate.to_list())
            for (dataset, learner), masks in distinct.groupby(PAIR)
        )
    scores = pd.DataFrame(
        [row for block in blocks for row in block],
        columns=[*PAIR, "candidate", "test_ba", "all_test_ba"],
    )
    results = choices.merge(scores, on=[*PAIR, "candidate"], validate="many_to_one")
    if len(results) != len(choices):
        raise ValueError("A frozen checkpoint mask is missing its Test score")

    archive = pd.read_csv(
        cv_replay.ARCHIVE / "main" / "task_results.csv", float_precision="round_trip"
    ).set_index(TASK, verify_integrity=True)
    all_scores = archive.xs("all", level="method").test_ba.rename("archived_all")
    final = results[results.budget_evaluations.eq(BUDGETS[-1])].set_index(TASK)
    np.testing.assert_allclose(final.test_ba, archive.test_ba.reindex(final.index), atol=1e-12, rtol=0)
    np.testing.assert_allclose(results.all_test_ba, results.join(all_scores, on=PAIR).archived_all, atol=1e-12, rtol=0)
    results["test_ba_gain_pp"] = 100 * (results.test_ba - results.all_test_ba)
    print(f"Matched {len(final):,} full-budget Test scores and all full-feature baselines.", flush=True)
    return results.sort_values([*TASK, "budget_evaluations"])


def summarize(results: pd.DataFrame, draws: int, seed: int, labels) -> pd.DataFrame:
    dimensions = ["method", "budget_evaluations"]
    means = results.groupby(["dataset", *dimensions]).test_ba_gain_pp.mean().unstack(dimensions)
    if means.shape != (NUM_DATASETS, len(labels) * len(BUDGETS)) or means.isna().any().any():
        raise ValueError("Incomplete budget replay for the dataset bootstrap")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(NUM_DATASETS, np.full(NUM_DATASETS, 1 / NUM_DATASETS), size=draws)
    bootstrap = weights @ means.to_numpy() / NUM_DATASETS
    low, high = np.quantile(bootstrap, [.025, .975], axis=0)
    curves = means.mean().rename("mean_test_ba_gain_pp").reset_index()
    curves["gain_ci95_low_pp"], curves["gain_ci95_high_pp"] = low, high
    final_checkpoints = results.loc[results.budget_evaluations.eq(BUDGETS[-1])].groupby("method")["first_final_choice_checkpoint"]
    curves["cumulative_selected_pct"] = [
        100 * final_checkpoints.get_group(method).le(budget).mean()
        for method, budget in curves[dimensions].itertuples(index=False, name=None)
    ]
    curves["n_tasks"] = curves.method.map(final_checkpoints.size())
    curves["label"] = curves.method.map(labels)
    return curves.set_index("method").loc[list(labels)].reset_index()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoints", type=Path, default=cv_replay.ANALYSIS / "search" / "train_cv_checkpoints.csv.gz")
    parser.add_argument("--output", type=Path, default=RUNS / "analysis" / "budget")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    results = replay(args.checkpoints, args.workers)
    archived = pd.read_csv(cv_replay.ANALYSIS / "budget" / "budget_gain_summary.csv")
    labels = archived.drop_duplicates("method").set_index("method").label.to_dict()
    curves = summarize(results, 10_000, 20261205, labels)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "budget_gain_by_task.csv.gz", index=False)
    curves.to_csv(args.output / "budget_gain_summary.csv", index=False)


if __name__ == "__main__":
    main()

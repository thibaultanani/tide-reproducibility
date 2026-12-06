#!/usr/bin/env python3
"""Run the paper's fixed 60/20/20 Train/Validation/Test benchmark."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from study import ABLATIONS, LEARNERS, MAIN, METHODS, TIDE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from feature_selection_benchmark.learners import build_learner
from feature_selection_benchmark.selectors.anova import AnovaSelector
from feature_selection_benchmark.selectors.lasso import LassoSelector
from feature_selection_benchmark.selectors.mrmr import MRMRSelector
from feature_selection_benchmark.selectors.multisurf import MultiSURFSelector
from feature_selection_benchmark.selectors.rf_importance import (
    RandomForestImportanceSelector,
)
from feature_selection_benchmark.wrappers import (
    BinaryJADESelector,
    DichotomousBinaryDifferentialEvolutionSelector,
    DifferentialEvolutionBestBinarySelector,
    DifferentialEvolutionBinarySelector,
    DifferentialEvolutionPBestBinarySelector,
    GeneticAlgorithmBinarySelector,
    LocalSearchSelector,
    NSGA2Selector,
    RandomSearchSelector,
    SBFSSelector,
    SBSSelector,
    SFFSSelector,
    SFSSelector,
    TideGammaZeroAnovaOnlySelector,
    TideGammaZeroFixedTournament20Selector,
    TideGammaZeroNoAnchorsSelector,
    TideGammaZeroNoEntropyRestartSelector,
    TideGammaZeroSelector,
    TideGammaZeroUniformCrossoverSelector,
    TideGammaZeroXORSelector,
)


RANKING_METHODS = frozenset(
    ("anova", "mrmr", "multisurf", "lasso_logistic_l1", "random_forest_importance")
)
RANKING_PREFIX_COUNT = 10
WRAPPERS = {
    "sfs": SFSSelector,
    "sffs": SFFSSelector,
    "sbs": SBSSelector,
    "sbfs": SBFSSelector,
    "random_search": RandomSearchSelector,
    "local_search_restarts": LocalSearchSelector,
    "genetic_algorithm": GeneticAlgorithmBinarySelector,
    "nsga2": NSGA2Selector,
    "de_rand1_bin": DifferentialEvolutionBinarySelector,
    "de_pbest1_bin": DifferentialEvolutionPBestBinarySelector,
    "de_best1_bin": DifferentialEvolutionBestBinarySelector,
    "dbde_peng2016": DichotomousBinaryDifferentialEvolutionSelector,
    "binary_jade_pereira2019": BinaryJADESelector,
    TIDE: TideGammaZeroSelector,
    "tide_gamma0_anova_only": TideGammaZeroAnovaOnlySelector,
    "tide_gamma0_no_anchors": TideGammaZeroNoAnchorsSelector,
    "tide_gamma0_xor": TideGammaZeroXORSelector,
    "tide_gamma0_fixed_tournament20": TideGammaZeroFixedTournament20Selector,
    "tide_gamma0_uniform_crossover": TideGammaZeroUniformCrossoverSelector,
    "tide_gamma0_no_entropy_restart": TideGammaZeroNoEntropyRestartSelector,
}
RESULT_FIELDS = (
    "dataset",
    "repeat",
    "method",
    "learner",
    "n_samples",
    "n_train",
    "n_validation",
    "n_test",
    "inner_folds",
    "wrapper_budget",
    "unique_evaluations",
    "candidate_count",
    "selected_source",
    "selected_checkpoint",
    "validation_ba",
    "test_ba",
    "cardinality",
    "candidate",
    "selection_seconds",
    "search_diagnostics",
)
CANDIDATE_FIELDS = (
    "dataset",
    "repeat",
    "method",
    "source",
    "checkpoint_evaluations",
    "train_cv_ba",
    "cardinality",
    "candidate",
    "validation_ba",
    "selected",
)


def load_benchmark30_task(root: Path, dataset: str, repeat: int):
    """Load one task using the benchmark package's shared, precomputed splits."""
    repeat_index = repeat - 1
    with np.load(
        root / "data" / "npz" / f"{dataset}.npz", allow_pickle=False
    ) as values:
        X = values["X"].astype(float)
        y = values["y"].astype(int)
    with np.load(root / "splits" / f"{dataset}.npz", allow_pickle=False) as values:
        prefix = f"r{repeat_index:02d}_"
        train_index = values[prefix + "train"].astype(int)
        validation_index = values[prefix + "validation"].astype(int)
        test_index = values[prefix + "test"].astype(int)
        folds = []
        for fold in range(5):
            fit_index = values[f"{prefix}cv{fold}_fit"].astype(int)
            score_index = values[f"{prefix}cv{fold}_score"].astype(int)
            folds.append((X[fit_index], y[fit_index], X[score_index], y[score_index]))
    return X, y, train_index, validation_index, test_index, folds


def score(
    train_X, train_y, evaluation_X, evaluation_y, indices, dataset: str, learner: str
) -> float:
    model = build_learner(learner, dataset_id=dataset)
    model.fit(train_X[:, indices], train_y)
    return float(
        balanced_accuracy_score(evaluation_y, model.predict(evaluation_X[:, indices]))
    )


def ranking_prefix_sizes(
    feature_count: int, count: int = RANKING_PREFIX_COUNT
) -> tuple[int, ...]:
    """Return at most ``count`` pre-specified, geometrically spaced prefix sizes."""
    if feature_count < 1:
        raise ValueError("feature_count must be positive")
    if count < 1:
        raise ValueError("count must be positive")
    sizes = np.rint(np.geomspace(1, feature_count, num=count)).astype(int)
    return tuple(sorted({1, feature_count, *sizes.tolist()}))


def filter_candidates(method: str, train_X, train_y):
    """Fit a Train-only ranking and expose a fixed geometric prefix grid to Validation."""
    selector = {
        "anova": AnovaSelector,
        "mrmr": MRMRSelector,
        "multisurf": MultiSURFSelector,
        "lasso_logistic_l1": LassoSelector,
        "random_forest_importance": RandomForestImportanceSelector,
    }[method]()
    ranking = selector.rank_features(train_X, train_y)
    return [
        (tuple(sorted(ranking[:size].tolist())), size)
        for size in ranking_prefix_sizes(len(ranking))
    ]


def wrapper_candidates(
    method: str,
    train_X,
    train_y,
    folds,
    dataset: str,
    repeat: int,
    learner: str,
    budget: int,
    checkpoints: tuple[int, ...],
):
    evaluation_X = [
        (fold_train_X, fold_validation_X)
        for fold_train_X, _, fold_validation_X, _ in folds
    ]
    evaluation_y = [
        (fold_train_y, fold_validation_y)
        for _, fold_train_y, _, fold_validation_y in folds
    ]
    result = WRAPPERS[method]().search(
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner,
        f"{dataset}:repeat-{repeat}",
        budget,
        metric="balanced_accuracy",
        checkpoint_evaluations=checkpoints,
    )
    snapshots = [
        (tuple(candidate.indices), int(candidate.metadata["checkpoint_evaluations"]))
        for candidate in result.checkpoints
    ]
    snapshot_scores = {
        (
            tuple(candidate.indices),
            int(candidate.metadata["checkpoint_evaluations"]),
        ): float(candidate.metadata["optimization_score"])
        for candidate in result.checkpoints
    }
    reached = {checkpoint for _, checkpoint in snapshots}
    # Sequential procedures can exhaust their complete path before the first
    # nominal checkpoint (e.g. SFS has only 210 subsets at p=20).  Their final
    # Train-CV optimum is still a valid pre-validation candidate and must not
    # be discarded merely because the common maximum budget was not reached.
    if result.unique_evaluations not in reached:
        if not result.candidates:
            raise RuntimeError(f"{method} returned no candidate archive")
        best = min(
            result.candidates,
            key=lambda candidate: (
                -float(candidate.metadata["optimization_score"]),
                tuple(candidate.indices),
            ),
        )
        snapshots.append((tuple(best.indices), result.unique_evaluations))
        snapshot_scores[(tuple(best.indices), result.unique_evaluations)] = float(
            best.metadata["optimization_score"]
        )
    return snapshots, result.unique_evaluations, result.diagnostics, snapshot_scores


def unique_candidates(candidates: list[tuple[tuple[int, ...], str, int | None]]):
    """Deduplicate masks while retaining the earliest source/checkpoint."""
    unique = []
    seen = set()
    for indices, source, checkpoint in candidates:
        if indices not in seen:
            unique.append((indices, source, checkpoint))
            seen.add(indices)
    return unique


def run_task(
    root: Path,
    dataset: str,
    method: str,
    repeat: int,
    learner: str,
    budget: int,
    checkpoints: tuple[int, ...],
):
    started = time.perf_counter()
    X, y, train_index, validation_index, test_index, folds = load_benchmark30_task(
        root, dataset, repeat
    )
    train_X, train_y = X[train_index], y[train_index]
    validation_X, validation_y = X[validation_index], y[validation_index]
    test_X, test_y = X[test_index], y[test_index]
    all_indices = tuple(range(X.shape[1]))
    search_diagnostics = {}
    snapshot_scores = {}

    if method == "all":
        search_candidates, evaluations = [], 0
    elif method in RANKING_METHODS:
        search_candidates, evaluations = filter_candidates(method, train_X, train_y), 0
    else:
        search_candidates, evaluations, search_diagnostics, snapshot_scores = (
            wrapper_candidates(
                method,
                train_X,
                train_y,
                folds,
                dataset,
                repeat,
                learner,
                budget,
                checkpoints,
            )
        )
    candidates = unique_candidates(
        [(all_indices, "all", None)]
        + [
            (
                indices,
                "filter_prefix" if method in RANKING_METHODS else "search_snapshot",
                checkpoint,
            )
            for indices, checkpoint in search_candidates
        ]
    )
    validation_scores = [
        score(train_X, train_y, validation_X, validation_y, indices, dataset, learner)
        for indices, _, _ in candidates
    ]
    # No cardinality preference: exact Validation ties go to All, then the
    # earliest predefined checkpoint, then a deterministic mask order.
    selected = min(
        range(len(candidates)),
        key=lambda index: (
            -validation_scores[index],
            0 if candidates[index][1] == "all" else 1,
            candidates[index][2] if candidates[index][2] is not None else -1,
            candidates[index][0],
        ),
    )
    indices, source, checkpoint = candidates[selected]
    final_X = np.concatenate([train_X, validation_X], axis=0)
    final_y = np.concatenate([train_y, validation_y], axis=0)
    task = {
        "dataset": dataset,
        "repeat": repeat,
        "method": method,
        "learner": learner,
        "n_samples": len(y),
        "n_train": len(train_y),
        "n_validation": len(validation_y),
        "n_test": len(test_y),
        "inner_folds": len(folds),
        "wrapper_budget": budget,
        "unique_evaluations": evaluations,
        "candidate_count": len(candidates),
        "selected_source": source,
        "selected_checkpoint": checkpoint if checkpoint is not None else "all",
        "validation_ba": validation_scores[selected],
        "test_ba": score(final_X, final_y, test_X, test_y, indices, dataset, learner),
        "cardinality": len(indices),
        "candidate": ",".join(map(str, indices)),
        "selection_seconds": time.perf_counter() - started,
        "search_diagnostics": json.dumps(search_diagnostics, sort_keys=True),
    }
    candidate_rows = [
        {
            "dataset": dataset,
            "repeat": repeat,
            "method": method,
            "source": candidate_source,
            "checkpoint_evaluations": (
                checkpoint_value if checkpoint_value is not None else "all"
            ),
            "train_cv_ba": snapshot_scores.get(
                (candidate_indices, checkpoint_value), ""
            ),
            "cardinality": len(candidate_indices),
            "candidate": ",".join(map(str, candidate_indices)),
            "validation_ba": validation_score,
            "selected": str(index == selected).lower(),
        }
        for index, (
            (candidate_indices, candidate_source, checkpoint_value),
            validation_score,
        ) in enumerate(zip(candidates, validation_scores))
    ]
    checkpoint_rows = [
        {
            "dataset": dataset,
            "repeat": repeat,
            "method": method,
            "checkpoint_evaluations": checkpoint_value,
            "train_cv_ba": train_cv_ba,
            "cardinality": len(mask),
            "candidate": ",".join(map(str, mask)),
        }
        for (mask, checkpoint_value), train_cv_ba in sorted(
            snapshot_scores.items(), key=lambda item: item[0][1]
        )
    ]
    return {"task": task, "candidates": candidate_rows, "checkpoints": checkpoint_rows}


def checkpoint_path(directory: Path, dataset: str, repeat: int, method: str) -> Path:
    return directory / f"{dataset}__repeat{repeat}__{method}.json"


def write_checkpoint(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def materialize(output: Path) -> None:
    tasks = []
    for path in sorted((output / "checkpoints").glob("*.json")):
        tasks.append(json.loads(path.read_text(encoding="utf-8")))
    checkpoint_fields = (
        "dataset",
        "repeat",
        "method",
        "checkpoint_evaluations",
        "train_cv_ba",
        "cardinality",
        "candidate",
    )
    for filename, fields, records in (
        ("results.csv", RESULT_FIELDS, (value["task"] for value in tasks)),
        (
            "candidate_validation.csv",
            CANDIDATE_FIELDS,
            (row for value in tasks for row in value["candidates"]),
        ),
        (
            "search_checkpoints.csv",
            checkpoint_fields,
            (row for value in tasks for row in value["checkpoints"]),
        ),
    ):
        path = output / filename
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)


def run_learner(
    args, learner_label: str, methods: list[str], datasets: list[str]
) -> None:
    learner = LEARNERS[learner_label]
    output = args.output / learner_label
    output.mkdir(parents=True, exist_ok=args.resume)
    directory = output / "checkpoints"
    directory.mkdir(exist_ok=True)
    checkpoints = tuple(
        range(args.checkpoint_interval, args.budget + 1, args.checkpoint_interval)
    )
    protocol = {
        "benchmark_root": str(args.benchmark_root.resolve()),
        "learner": learner,
        "methods": methods,
        "datasets": datasets,
        "repeats": args.repeats,
        "inner_folds": 5,
        "budget": args.budget,
        "snapshot_evaluations": list(checkpoints),
    }
    configuration = output / "run.json"
    if configuration.exists():
        if (
            json.loads(configuration.read_text(encoding="utf-8"))["protocol"]
            != protocol
        ):
            raise ValueError(
                f"Existing run configuration does not match: {configuration}"
            )
    elif any(directory.glob("*.json")):
        raise ValueError(
            f"Missing run configuration for existing checkpoints: {directory}"
        )
    configuration.write_text(
        json.dumps({"protocol": protocol, "max_workers": args.workers}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    jobs = [
        (dataset, repeat, method)
        for dataset in datasets
        for repeat in range(1, args.repeats + 1)
        for method in methods
    ]
    pending = [job for job in jobs if not checkpoint_path(directory, *job).is_file()]
    completed = len(jobs) - len(pending)
    print(
        f"{learner_label}: {completed}/{len(jobs)} tasks already complete", flush=True
    )
    with threadpool_limits(limits=1), parallel_config(
        backend="loky", inner_max_num_threads=1
    ):
        results = Parallel(n_jobs=args.workers, return_as="generator_unordered")(
            delayed(run_task)(
                args.benchmark_root,
                dataset,
                method,
                repeat,
                learner,
                args.budget,
                checkpoints,
            )
            for dataset, repeat, method in pending
        )
        for value in results:
            row = value["task"]
            write_checkpoint(
                checkpoint_path(
                    directory, row["dataset"], row["repeat"], row["method"]
                ),
                value,
            )
            completed += 1
            print(
                f"{learner_label} {completed}/{len(jobs)} {row['dataset']} "
                f"repeat {row['repeat']} {row['method']}",
                flush=True,
            )
    materialize(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root", type=Path, default=ROOT / "data" / "benchmark30"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--panel", choices=("main", "ablation", "all"), default="all")
    parser.add_argument("--learner", choices=LEARNERS, action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (
        1 <= args.repeats <= 10
        and args.budget >= 100
        and 1 <= args.checkpoint_interval <= args.budget
        and args.workers >= 1
    ):
        parser.error(
            "Require 1–10 repeats, a budget of at least 100, a valid checkpoint interval, and positive workers"
        )
    panel = {"main": list(MAIN), "ablation": [TIDE, *ABLATIONS], "all": list(METHODS)}[
        args.panel
    ]
    methods = [method for method in panel if not args.method or method in args.method]
    if args.method and set(args.method) - set(panel):
        parser.error(
            "All explicitly requested methods must belong to the selected panel"
        )
    manifest_path = ROOT / "data_sources" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    known_datasets = {entry["id"] for entry in manifest["datasets"]}
    datasets = sorted(set(args.dataset) if args.dataset else known_datasets)
    if set(datasets) - known_datasets:
        parser.error(
            "Unknown dataset IDs: " + ", ".join(sorted(set(datasets) - known_datasets))
        )
    for dataset in datasets:
        for folder in ("data/npz", "splits"):
            path = args.benchmark_root / folder / f"{dataset}.npz"
            if not path.is_file():
                parser.error(f"Missing {path}. Run scripts/prepare_data.py first.")
    for learner in dict.fromkeys(args.learner or LEARNERS):
        run_learner(args, learner, methods, datasets)


if __name__ == "__main__":
    main()

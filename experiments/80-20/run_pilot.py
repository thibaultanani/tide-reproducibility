#!/usr/bin/env python3
"""Compare direct TiDE with paired-SE penalization against All features."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


IMPLEMENTATION = Path(__file__).resolve().parent
PACKAGE = IMPLEMENTATION.parents[1]
SOURCE_ROOT = PACKAGE / "src"
sys.path[:0] = [str(SOURCE_ROOT), str(PACKAGE / "scripts")]

from feature_selection_benchmark.learners import build_learner, stable_seed
from feature_selection_benchmark.wrappers import TideGammaZeroSelector
from prepare_data import sha, verify
from study import LEARNERS, dataset_entries


BENCHMARK = PACKAGE / "data" / "benchmark30-revision"
RUNS = PACKAGE / "runs" / "80-20"
PILOT_LEARNERS = ("GNB", "NC")
BUDGET = 10_000
FOLDS = 5
PENALTY = 2.0
CV_SEED = 2026
L1_SOURCE = "src/feature_selection_benchmark/selectors/lasso.py"


def sources_except_l1(sources):
    return {path: digest for path, digest in sources.items() if path != L1_SOURCE}


def load_training(data_root, dataset):
    with np.load(data_root / "data" / "npz" / f"{dataset}.npz") as data:
        X = data["X"].astype(float)
        y = data["y"].astype(int)
    with np.load(data_root / "splits" / f"{dataset}.npz") as splits:
        # Reuse the original first-repeat Test by combining its two other splits.
        train = np.concatenate((splits["r00_train"], splits["r00_validation"]))
    return X, y, train


def fit_and_score(train_X, train_y, eval_X, eval_y, indices, learner, seed_key):
    model = build_learner(LEARNERS[learner], dataset_id=seed_key)
    model.fit(train_X[:, indices], train_y)
    return float(balanced_accuracy_score(eval_y, model.predict(eval_X[:, indices])))


def training_folds(train_X, train_y, dataset):
    fold_seed = stable_seed("tide_se2_80train_cv", dataset, str(CV_SEED))
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=fold_seed)
    folds = [
        (train_X[fit], train_y[fit], train_X[score], train_y[score])
        for fit, score in splitter.split(train_X, train_y)
    ]
    return fold_seed, folds


def search_task(
    data_root,
    dataset,
    learner,
    budget,
    *,
    selector_type=TideGammaZeroSelector,
    penalty=PENALTY,
    require_full_budget=True,
):
    started = perf_counter()
    X, y, train = load_training(data_root, dataset)
    train_X, train_y = X[train], y[train]
    fold_seed, folds = training_folds(train_X, train_y, dataset)
    seed_key = f"{dataset}:repeat-1"
    result = selector_type().search(
        train_X,
        train_y,
        [(fit_X, eval_X) for fit_X, _, eval_X, _ in folds],
        [(fit_y, eval_y) for _, fit_y, _, eval_y in folds],
        LEARNERS[learner],
        seed_key,
        budget=budget,
        stability_penalty=penalty,
        checkpoint_evaluations=(budget,),
    )
    if require_full_budget and (result.unique_evaluations != budget or len(result.checkpoints) != 1):
        raise RuntimeError(
            f"{dataset}/{learner}/{selector_type.name} missed the budget: {result.stop_reason}"
        )
    if result.checkpoints:
        best = result.checkpoints[-1]
    else:
        best = min(
            result.candidates,
            key=lambda row: (-float(row.metadata["optimization_score"]), row.indices),
        )
    all_indices = tuple(range(X.shape[1]))
    subset_ba = [fit_and_score(*fold, best.indices, learner, seed_key) for fold in folds]
    full_ba = [fit_and_score(*fold, all_indices, learner, seed_key) for fold in folds]
    paired_se = float(np.std(np.subtract(subset_ba, full_ba), ddof=1) / np.sqrt(FOLDS))
    mean_cv_ba = float(np.mean(subset_ba))
    objective = float(best.metadata["optimization_score"])
    if not np.isclose(objective, mean_cv_ba - penalty * paired_se, rtol=0, atol=1e-12):
        raise RuntimeError(f"{dataset}/{learner} has a mask/objective mismatch")
    return {
        "dataset": dataset,
        "learner": learner,
        "repeat": 1,
        "n_train": len(train),
        "n_features": X.shape[1],
        "cardinality": len(best.indices),
        "candidate": ",".join(map(str, best.indices)),
        "selected_pct": 100 * len(best.indices) / X.shape[1],
        "fold_seed": fold_seed,
        "unique_evaluations": result.unique_evaluations,
        "train_cv_ba": mean_cv_ba,
        "all_train_cv_ba": float(np.mean(full_ba)),
        "paired_cv_se": paired_se,
        "penalized_objective": objective,
        "search_seconds": perf_counter() - started,
    }


def score_test(data_root, row):
    dataset, learner = row["dataset"], row["learner"]
    X, y, train = load_training(data_root, dataset)
    with np.load(data_root / "splits" / f"{dataset}.npz") as splits:
        test = splits["r00_test"]
    indices = tuple(map(int, row["candidate"].split(",")))
    all_indices = tuple(range(X.shape[1]))
    arrays = X[train], y[train], X[test], y[test]
    full_ba = fit_and_score(*arrays, all_indices, learner, dataset)
    subset_ba = full_ba if indices == all_indices else fit_and_score(*arrays, indices, learner, dataset)
    return {
        **row,
        "n_test": len(test),
        "test_ba": subset_ba,
        "all_test_ba": full_ba,
        "test_ba_gain_pp": 100 * (subset_ba - full_ba),
    }


def summarize(results):
    for learner in PILOT_LEARNERS:
        rows = [row for row in results if row["learner"] == learner]
        gains = np.asarray([row["test_ba_gain_pp"] for row in rows])
        draws = np.random.default_rng(CV_SEED).choice(
            gains, size=(8_000, len(gains)), replace=True
        ).mean(axis=1)
        low, high = np.quantile(draws, (0.025, 0.975))
        wins = int(np.count_nonzero(gains > 1e-10))
        losses = int(np.count_nonzero(gains < -1e-10))
        yield {
            "learner": learner,
            "datasets": len(rows),
            "mean_test_ba_pct": 100 * float(np.mean([row["test_ba"] for row in rows])),
            "mean_all_test_ba_pct": 100 * float(np.mean([row["all_test_ba"] for row in rows])),
            "mean_gain_pp": float(gains.mean()),
            "ci95_low_pp": float(low),
            "ci95_high_pp": float(high),
            "wins": wins,
            "ties": len(gains) - wins - losses,
            "losses": losses,
            "mean_selected_pct": float(np.mean([row["selected_pct"] for row in rows])),
        }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(output, workers, data_root, entries, budget):
    for entry in entries:
        verify(entry, data_root)
    tasks = [(entry["id"], learner) for entry in entries for learner in PILOT_LEARNERS]
    protocol = {
        "data_root": str(data_root),
        "data_sha256": {entry["id"]: entry["prepared_sha256"] for entry in entries},
        "split_sha256": {entry["id"]: entry["splits_sha256"] for entry in entries},
        "learners": {learner: LEARNERS[learner] for learner in PILOT_LEARNERS},
        "repeat": 1,
        "train_split": ["r00_train", "r00_validation"],
        "test_split": "r00_test",
        "folds": FOLDS,
        "cv_base_seed": CV_SEED,
        "method": TideGammaZeroSelector.name,
        "budget": budget,
        "objective": "mean(BA) - lambda * sd(BA - BA_all, ddof=1) / sqrt(folds)",
        "lambda": PENALTY,
        "selection": "best penalized objective, ties by lexicographic feature indices",
        "implementation_sha256": {
            str(path.relative_to(PACKAGE)): sha(path)
            for path in sorted(SOURCE_ROOT.rglob("*.py"))
        },
    }
    protocol_file = output / "protocol.json"
    if protocol_file.exists():
        previous = json.loads(protocol_file.read_text())
        # The TiDE-only pilot does not call the L1 ranking selector.
        for config in (protocol, previous):
            config["implementation_sha256"] = sources_except_l1(config["implementation_sha256"])
        if previous != protocol:
            raise ValueError(f"Existing output uses another protocol: {protocol_file}")
    else:
        write_json(protocol_file, protocol)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    pending = []
    selected = {}
    for dataset, learner in tasks:
        checkpoint = checkpoints / f"{dataset}__{learner}.json"
        if checkpoint.is_file():
            row = json.loads(checkpoint.read_text())
            if (row["dataset"], row["learner"], row["unique_evaluations"]) != (dataset, learner, budget):
                raise ValueError(f"Invalid search checkpoint: {checkpoint}")
            selected[dataset, learner] = row
        else:
            pending.append((dataset, learner))
    print(f"TiDE searches: {len(selected)}/{len(tasks)} ready, {workers} workers", flush=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(search_task)(data_root, dataset, learner, budget)
            for dataset, learner in pending
        )
        for row in results:
            dataset, learner = row["dataset"], row["learner"]
            write_json(checkpoints / f"{dataset}__{learner}.json", row)
            selected[dataset, learner] = row
            print(f"TiDE searches: {len(selected)}/{len(tasks)} {dataset} {learner}", flush=True)

        # Freeze the complete set of masks before evaluating the held-out split.
        plan = [selected[key] for key in tasks]
        write_csv(output / "selection_plan.csv", plan)
        results_path, summary_path = output / "results.csv", output / "summary.csv"
        if results_path.is_file() and summary_path.is_file():
            print(f"Results already exported to {output}", flush=True)
            return
        results = [score_test(data_root, row) for row in plan]
    write_csv(results_path, results)
    summary = list(summarize(results))
    write_csv(summary_path, summary)
    for row in summary:
        print(
            f"{row['learner']}: TiDE minus All features {row['mean_gain_pp']:+.3f} BA points, "
            f"W/T/L {row['wins']}/{row['ties']}/{row['losses']}",
            flush=True,
        )
    print(f"Results exported to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path, default=RUNS / "results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another pilot process is using {args.output}\n")
        run(args.output, args.workers, BENCHMARK, dataset_entries("revision"), BUDGET)


if __name__ == "__main__":
    main()

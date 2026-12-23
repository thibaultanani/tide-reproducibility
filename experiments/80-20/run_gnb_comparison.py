#!/usr/bin/env python3
"""Compare all main methods on the 80/20 pilot splits and CV criterion."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_pilot import (
    BENCHMARK,
    BUDGET,
    CV_SEED,
    FOLDS,
    IMPLEMENTATION,
    PACKAGE,
    RUNS,
    SOURCE_ROOT,
    PENALTY,
    fit_and_score,
    load_training,
    score_test,
    search_task,
    sources_except_l1,
    training_folds,
    write_csv,
    write_json,
)
from feature_selection_benchmark.selectors.anova import AnovaSelector
from feature_selection_benchmark.selectors.lasso import LassoSelector
from feature_selection_benchmark.selectors.mrmr import MRMRSelector
from feature_selection_benchmark.selectors.multisurf import MultiSURFSelector
from feature_selection_benchmark.selectors.rf_importance import RandomForestImportanceSelector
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
    TideGammaZeroSelector,
)
from prepare_data import sha, verify
from study import LEARNERS, MAIN, TIDE, dataset_entries
from summarize import MAIN_BOOTSTRAP, MAIN_SEED, ZERO_TOL, bootstrap_mean_ci


FILTERS = {
    "anova": AnovaSelector,
    "mrmr": MRMRSelector,
    "multisurf": MultiSURFSelector,
    "lasso_logistic_l1": LassoSelector,
    "random_forest_importance": RandomForestImportanceSelector,
}
WRAPPERS = {
    selector.name: selector
    for selector in (
        BinaryJADESelector, DichotomousBinaryDifferentialEvolutionSelector,
        DifferentialEvolutionBestBinarySelector, DifferentialEvolutionBinarySelector,
        DifferentialEvolutionPBestBinarySelector, GeneticAlgorithmBinarySelector,
        LocalSearchSelector, NSGA2Selector, RandomSearchSelector, SBFSSelector,
        SBSSelector, SFFSSelector, SFSSelector, TideGammaZeroSelector,
    )
}
SEQUENTIAL = {"sfs", "sffs", "sbs", "sbfs"}
CONTROL = "tide_gamma0_lambda0"
L1 = "lasso_logistic_l1"
LEARNER = "GNB"
GRID_POINTS = 10


def select_filter(data_root, dataset, method, learner, penalty):
    started = perf_counter()
    X, y, train = load_training(data_root, dataset)
    train_X, train_y = X[train], y[train]
    feature_count = train_X.shape[1]
    fold_seed, folds = training_folds(train_X, train_y, dataset)
    seed_key = f"{dataset}:repeat-1"
    sizes = np.unique(np.rint(np.geomspace(1, feature_count, num=GRID_POINTS)).astype(int))
    scores = []
    for fold in folds:
        fit_X, fit_y, _, _ = fold
        ranking = FILTERS[method]().rank_features(fit_X, fit_y)
        scores.append([
            fit_and_score(*fold, tuple(sorted(ranking[:size])), learner, seed_key)
            for size in sizes
        ])
    fold_ba = np.asarray(scores)
    mean_ba = fold_ba.mean(axis=0)
    paired_se = (fold_ba - fold_ba[:, -1:]).std(axis=0, ddof=1) / np.sqrt(FOLDS)
    objectives = mean_ba - penalty * paired_se
    best = int(np.argmax(objectives))  # Sizes ascend, so an exact tie favors the smaller prefix.
    size = int(sizes[best])
    ranking = FILTERS[method]().rank_features(train_X, train_y)
    return {
        "dataset": dataset,
        "learner": learner,
        "repeat": 1,
        "n_train": len(train),
        "n_features": feature_count,
        "cardinality": size,
        "candidate": ",".join(map(str, sorted(ranking[:size]))),
        "selected_pct": 100 * size / feature_count,
        "fold_seed": fold_seed,
        "unique_evaluations": len(sizes),
        "train_cv_ba": float(mean_ba[best]),
        "all_train_cv_ba": float(mean_ba[-1]),
        "paired_cv_se": float(paired_se[best]),
        "penalized_objective": float(objectives[best]),
        "search_seconds": perf_counter() - started,
    }


def select_all(data_root, dataset, learner):
    X, y, train = load_training(data_root, dataset)
    fold_seed, folds = training_folds(X[train], y[train], dataset)
    indices = tuple(range(X.shape[1]))
    mean_ba = float(np.mean([
        fit_and_score(*fold, indices, learner, f"{dataset}:repeat-1") for fold in folds
    ]))
    return all_features_row(dataset, {
        "learner": learner, "repeat": 1, "n_train": len(train),
        "n_features": X.shape[1], "fold_seed": fold_seed, "all_train_cv_ba": mean_ba,
    })


def all_features_row(dataset, reference):
    size = int(reference["n_features"])
    return {
        **reference, "dataset": dataset, "method": "all", "lambda": 0.0, "selection": "all_features",
        "cardinality": size, "candidate": ",".join(map(str, range(size))), "selected_pct": 100.0,
        "unique_evaluations": 0, "train_cv_ba": reference["all_train_cv_ba"],
        "paired_cv_se": 0.0, "penalized_objective": reference["all_train_cv_ba"], "search_seconds": 0.0,
    }


def select_task(data_root, dataset, method, budget, learner, penalty):
    penalty = 0.0 if method == CONTROL else penalty
    if method in FILTERS:
        row = select_filter(data_root, dataset, method, learner, penalty)
        selection = "filter_prefix_size"
    else:
        row = search_task(
            data_root, dataset, learner, budget,
            selector_type=WRAPPERS[TIDE if method == CONTROL else method],
            penalty=penalty,
            require_full_budget=method not in SEQUENTIAL,
        )
        selection = "wrapper_mask"
    return {**row, "method": method, "lambda": penalty, "selection": selection}


def paired_summary(differences):
    dataset_means = differences.groupby(level="dataset").mean()
    low, high = bootstrap_mean_ci(
        100 * dataset_means.to_numpy(), np.random.default_rng(MAIN_SEED), MAIN_BOOTSTRAP
    )
    return {
        "mean_gain_pp": 100 * float(differences.mean()),
        "ci95_low_pp": float(low),
        "ci95_high_pp": float(high),
        "wins": int((differences > ZERO_TOL).sum()),
        "ties": int((differences.abs() <= ZERO_TOL).sum()),
        "losses": int((differences < -ZERO_TOL).sum()),
    }


def ranking_rows(frame, scores, labels, reference, contrast=None):
    ranks = scores.round(12).rank(axis=1, ascending=False, method="average").mean()
    places = ranks.round(12).rank(method="min").astype(int)
    selected_pct = frame.groupby("method").selected_pct.mean()
    return [
        {
            "method": method, "method_label": labels[method],
            "place": int(places[method]), "mean_test_rank": float(ranks[method]),
            "mean_test_ba_pct": 100 * float(scores[method].mean()),
            "mean_selected_pct": float(selected_pct[method]),
            **({"contrast": contrast} if contrast else {}),
            **paired_summary(scores[reference] - scores[method] if contrast
                             else scores[method] - scores[reference]),
        }
        for method in sorted(labels, key=lambda method: (places[method], method))
    ]


def export_summary(output, results, control_method=CONTROL, ranking_name="ranking.csv"):
    frame = pd.DataFrame(results)
    scores = frame.pivot(index=["dataset", "learner"], columns="method", values="test_ba")
    main = scores[list(MAIN)]
    if main.isna().any().any() or (control_method is not None and scores[control_method].isna().any()):
        raise ValueError("Incomplete paired Test scores")
    leaderboard = ranking_rows(frame, main, MAIN, "all")
    write_csv(output / ranking_name, leaderboard)
    tide = next(row for row in leaderboard if row["method"] == TIDE)
    print(f"TiDE: place {tide['place']}/{len(MAIN)}, mean Test rank {tide['mean_test_rank']:.3f}", flush=True)
    if control_method is None:
        return
    control = paired_summary(scores[TIDE] - scores[control_method])
    selected_pct = frame.groupby("method").selected_pct.mean()
    write_csv(output / "penalty_comparison.csv", [{
        **control,
        "contrast": "TiDE lambda=2 minus TiDE lambda=0",
        "mean_test_ba_lambda2_pct": 100 * float(scores[TIDE].mean()),
        "mean_test_ba_lambda0_pct": 100 * float(scores[control_method].mean()),
        "mean_selected_lambda2_pct": float(selected_pct[TIDE]),
        "mean_selected_lambda0_pct": float(selected_pct[control_method]),
    }])
    print(f"TiDE lambda=2 minus lambda=0: {control['mean_gain_pp']:+.3f} BA points", flush=True)


def run(output, workers, data_root, entries, budget, pilot=None, reuse=None, learner=LEARNER, penalty=PENALTY):
    if set(MAIN) != {"all"} | FILTERS.keys() | WRAPPERS.keys():
        raise ValueError("The method registry differs from the main benchmark panel")
    for entry in entries:
        verify(entry, data_root)
    datasets = [entry["id"] for entry in entries]
    expected = {
        "data_root": str(data_root),
        "data_sha256": {entry["id"]: entry["prepared_sha256"] for entry in entries},
        "split_sha256": {entry["id"]: entry["splits_sha256"] for entry in entries},
        "repeat": 1,
        "train_split": ["r00_train", "r00_validation"],
        "test_split": "r00_test",
        "folds": FOLDS,
        "cv_base_seed": CV_SEED,
        "method": TIDE,
        "budget": budget,
        "lambda": penalty,
        "objective": "mean(BA) - lambda * sd(BA - BA_all, ddof=1) / sqrt(folds)",
    }
    sources = {
        str(path.relative_to(PACKAGE)): sha(path)
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
    }
    control = CONTROL if penalty else None
    config = {
        **expected, "learner": learner, "methods": list(MAIN), "control": control,
        "implementation_sha256": sources,
        "filter_grid_points": GRID_POINTS,
        "runner_sha256": {
            name: sha(IMPLEMENTATION / name) for name in ("run_pilot.py", "run_gnb_comparison.py")
        },
    }
    if pilot is not None:
        protocol = json.loads((pilot / "protocol.json").read_text())
        if (
            any(protocol.get(key) != value for key, value in expected.items())
            or protocol["learners"].get(learner) != LEARNERS[learner]
            or sources_except_l1(protocol["implementation_sha256"]) != sources_except_l1(sources)
        ):
            raise ValueError(f"Pilot protocol at {pilot} does not match this comparison")
        config["pilot"] = str(pilot)
        config["pilot_selection_sha256"] = sha(pilot / "selection_plan.csv")
    if reuse is not None:
        previous = json.loads((reuse / "protocol.json").read_text())
        if penalty:
            comparable = config
            same_sources = sources_except_l1(previous["implementation_sha256"]) == sources_except_l1(sources)
            reuse_keys = set(expected) | {"learner", "methods", "control", "filter_grid_points", "pilot_selection_sha256"}
        else:
            comparable = {**config, "lambda": PENALTY, "control": CONTROL}
            same_sources = previous["implementation_sha256"] == sources
            reuse_keys = set(expected) | {"learner", "methods", "control", "filter_grid_points"}
        if (
            any(previous.get(key) != comparable[key] for key in reuse_keys)
            or not same_sources
        ):
            raise ValueError(f"Cannot reuse comparison with a different protocol: {reuse}")
        reuse_label = "reuse_except_l1" if penalty else "reuse_all_and_tide_lambda0"
        config[reuse_label] = {
            "directory": str(reuse),
            "selection_plan_sha256": sha(reuse / "selection_plan.csv"),
            "results_sha256": sha(reuse / "results.csv"),
        }
    methods = (*MAIN, control) if control else tuple(MAIN)
    tasks = [(dataset, method) for method in methods for dataset in datasets]
    config_file = output / "protocol.json"
    results_file = output / "results.csv"
    if config_file.exists():
        previous = json.loads(config_file.read_text())
        if results_file.is_file():
            # A completed cohort is reusable across launcher refactors.
            if {**previous, "runner_sha256": config["runner_sha256"]} != config:
                raise ValueError(f"Existing output uses another protocol: {config_file}")
            results = pd.read_csv(results_file, float_precision="round_trip", dtype={"candidate": str})
            observed = set(zip(results.dataset, results.method))
            if (
                len(results) != len(tasks) or observed != set(tasks)
                or not results.learner.eq(learner).all() or not results.test_ba.between(0, 1).all()
            ):
                raise ValueError(f"Incomplete or invalid Test results: {results_file}")
            print(f"{learner}: reusing all {len(tasks)} completed results in {output}", flush=True)
            summary_files = ("ranking.csv", "penalty_comparison.csv") if control else ("ranking.csv",)
            if not all((output / name).is_file() for name in summary_files):
                export_summary(output, results.to_dict("records"), control)
            return
        if previous != config:
            raise ValueError(f"Existing output uses another protocol: {config_file}")
    write_json(config_file, config)

    if pilot is None and (reuse is None or penalty):
        with threadpool_limits(limits=1):
            selected = {
                (dataset, "all"): select_all(data_root, dataset, learner)
                for dataset in datasets
            }
    elif pilot is not None:
        original = pd.read_csv(pilot / "selection_plan.csv", float_precision="round_trip", dtype={"candidate": str})
        original = original.loc[original.learner.eq(learner)].set_index("dataset", verify_integrity=True)
        if set(original.index) != set(datasets) or not original.unique_evaluations.eq(budget).all():
            raise ValueError(f"Incomplete pilot selection plan for {learner}")
        selected = {}
        for dataset, row in original.iterrows():
            tide = row.to_dict()
            selected[dataset, TIDE] = {
                **tide, "dataset": dataset, "method": TIDE, "lambda": PENALTY, "selection": "wrapper_mask",
            }
            selected[dataset, "all"] = all_features_row(dataset, tide)
    else:
        selected = {}
    reused_keys = {}
    if reuse is not None:
        prior = pd.read_csv(reuse / "selection_plan.csv", float_precision="round_trip", dtype={"candidate": str})
        source_methods = {method: method for method in methods if method != L1} if penalty else {"all": "all", CONTROL: TIDE}
        valid = prior.loc[prior.method.isin(source_methods)].set_index(["dataset", "method"], verify_integrity=True)
        if set(valid.index) != {(dataset, method) for dataset in datasets for method in source_methods}:
            raise ValueError(f"Incomplete selection plan at {reuse}")
        for (dataset, source_method), row in valid.iterrows():
            method = source_methods[source_method]
            if (dataset, method) not in selected:
                if row["learner"] != learner or (not penalty and row["lambda"] != 0):
                    raise ValueError(f"Incompatible reused selection for {dataset}/{method}")
                selected[dataset, method] = {**row.to_dict(), "dataset": dataset, "method": method}
                reused_keys[dataset, method] = (dataset, source_method)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    pending = []
    for dataset, method in tasks:
        if (dataset, method) in selected:
            continue
        checkpoint = checkpoints / f"{dataset}__{method}.json"
        if checkpoint.is_file():
            row = json.loads(checkpoint.read_text())
            if (row["dataset"], row["method"], row["learner"]) != (dataset, method, learner):
                raise ValueError(f"Invalid checkpoint: {checkpoint}")
            selected[dataset, method] = row
        else:
            pending.append((dataset, method))
    print(f"{learner} selections: {len(selected)}/{len(tasks)} ready, {workers} workers", flush=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        searches = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(select_task)(data_root, dataset, method, budget, learner, penalty) for dataset, method in pending
        )
        for row in searches:
            dataset, method = row["dataset"], row["method"]
            ref = selected[dataset, "all"]
            if row["fold_seed"] != ref["fold_seed"] or not np.isclose(
                row["all_train_cv_ba"], ref["all_train_cv_ba"], rtol=0, atol=ZERO_TOL
            ):
                raise ValueError(f"CV differs from All features for {dataset}/{learner}/{method}")
            write_json(checkpoints / f"{dataset}__{method}.json", row)
            selected[dataset, method] = row
            print(f"{learner} selections: {len(selected)}/{len(tasks)} {dataset} {method}", flush=True)

        # Test scoring starts after all masks have been determined.
        plan = [selected[key] for key in tasks]
        write_csv(output / "selection_plan.csv", plan)
        old_scores = None
        if pilot is not None:
            old_scores = pd.read_csv(pilot / "results.csv", float_precision="round_trip", dtype={"candidate": str})
            old_scores = old_scores.loc[old_scores.learner.eq(learner)].set_index("dataset", verify_integrity=True)
        if reuse is not None:
            reused_scores = pd.read_csv(reuse / "results.csv", float_precision="round_trip", dtype={"candidate": str})
            reused_scores = reused_scores.set_index(["dataset", "method"], verify_integrity=True)
        print(f"{learner}: scoring fixed masks on Test for {len(datasets)} datasets", flush=True)
        results = []
        for row in plan:
            key = row["dataset"], row["method"]
            if key in reused_keys:
                saved = reused_scores.loc[reused_keys[key]]
                all_ba = float(reused_scores.loc[(row["dataset"], "all"), "test_ba"])
                if saved.candidate != row["candidate"] or not np.isclose(
                    saved.all_test_ba, all_ba, rtol=0, atol=ZERO_TOL
                ):
                    raise ValueError(f"Cannot reuse Test score for {row['dataset']}/{row['method']}")
                results.append({
                    **row, "n_test": int(saved.n_test), "test_ba": float(saved.test_ba),
                    "all_test_ba": float(saved.all_test_ba), "test_ba_gain_pp": float(saved.test_ba_gain_pp),
                })
                continue
            if old_scores is None:
                result = score_test(data_root, row)
                if reuse is not None and not np.isclose(
                    result["all_test_ba"], reused_scores.loc[(row["dataset"], "all"), "test_ba"],
                    rtol=0, atol=ZERO_TOL,
                ):
                    raise ValueError(f"All features Test BA differs for {row['dataset']}")
                results.append(result)
                continue
            original_score = old_scores.loc[row["dataset"]]
            if original_score.candidate != selected[row["dataset"], TIDE]["candidate"]:
                raise ValueError(f"Pilot score does not match the fixed mask for {row['dataset']}")
            if row["method"] in {"all", TIDE}:
                all_ba = float(original_score.all_test_ba)
                ba = all_ba if row["method"] == "all" else float(original_score.test_ba)
                result = {
                    **row, "n_test": int(original_score.n_test), "test_ba": ba,
                    "all_test_ba": all_ba, "test_ba_gain_pp": 100 * (ba - all_ba),
                }
            else:
                result = score_test(data_root, row)
                if not np.isclose(result["all_test_ba"], original_score.all_test_ba, rtol=0, atol=ZERO_TOL):
                    raise ValueError(f"All features Test BA differs for {row['dataset']}")
            results.append(result)
    write_csv(results_file, results)
    export_summary(output, results, control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    by_id = {entry["id"]: entry for entry in dataset_entries("revision")}
    parser.add_argument("--dataset", metavar="ID", help="Run only this dataset from the revised panel.")
    parser.add_argument("--budget", type=int, default=BUDGET, help="Maximum number of distinct masks per wrapper.")
    parser.add_argument("--learners", choices=LEARNERS, nargs="+", default=list(LEARNERS))
    parser.add_argument("--lambda", dest="penalty", choices=(0.0, PENALTY), type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path, help="Output directory, or parent directory for multiple learners.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if len(set(args.learners)) != len(args.learners):
        parser.error("--learners must list each learner once")
    if not 1 <= args.budget <= BUDGET:
        parser.error(f"--budget must be between 1 and {BUDGET}")
    if args.dataset and args.dataset not in by_id:
        parser.error(f"Unknown dataset ID: {args.dataset}")
    datasets = [by_id[args.dataset]] if args.dataset else list(by_id.values())
    partial = bool(args.dataset) or args.budget != BUDGET
    earlier = RUNS / "gnb-comparison"
    pilot_dir = RUNS / "results"
    root = RUNS
    if partial:
        panel = args.dataset or "all"
        root = RUNS / "smoke" / f"{panel}-budget-{args.budget}"
    zero_root = args.output or root / "lambda0-comparison"
    combined = []
    for learner in args.learners:
        name = f"{learner.lower()}-comparison-l1-converged"
        corrected = RUNS / name
        pilot = reuse = None
        if not args.penalty:
            output = args.output if args.output and len(args.learners) == 1 else zero_root / learner.lower()
            reuse = corrected if not partial and (corrected / "results.csv").is_file() else None
        elif args.output is None:
            output = root / name
        else:
            output = args.output if len(args.learners) == 1 else args.output / name
        if args.penalty and not partial:
            pilot = pilot_dir if learner in ("GNB", "NC") and (pilot_dir / "results.csv").is_file() else None
            reuse = earlier if learner == "GNB" and pilot is not None and (earlier / "results.csv").is_file() else None
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, f"Another comparison is using {output}\n")
            run(output, args.workers, BENCHMARK, datasets, args.budget, pilot, reuse, learner=learner, penalty=args.penalty)
            if not args.penalty and len(args.learners) > 1:
                results = pd.read_csv(output / "results.csv", float_precision="round_trip")
                combined.extend(results.to_dict("records"))
    if combined:
        print(f"Overall: {', '.join(args.learners)}", flush=True)
        export_summary(zero_root, combined, None, "ranking-overall.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare the six TiDE ablations with full TiDE on the unpenalized 80/20 pilot."""

import argparse
import fcntl
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_pilot import (
    BENCHMARK, BUDGET, CV_SEED, FOLDS, IMPLEMENTATION, PACKAGE, RUNS, SOURCE_ROOT,
    score_test, search_task,
    write_csv, write_json,
)
from feature_selection_benchmark.wrappers import (
    TideGammaZeroAnovaOnlySelector,
    TideGammaZeroFixedTournament20Selector,
    TideGammaZeroNoAnchorsSelector,
    TideGammaZeroNoEntropyRestartSelector,
    TideGammaZeroSelector,
    TideGammaZeroUniformCrossoverSelector,
    TideGammaZeroXORSelector,
)
from prepare_data import sha, verify
from run_gnb_comparison import paired_summary
from study import ABLATIONS, LEARNERS, MAIN, TIDE, dataset_entries
from summarize import ZERO_TOL


SELECTORS = {
    selector.name: selector
    for selector in (
        TideGammaZeroAnovaOnlySelector, TideGammaZeroFixedTournament20Selector,
        TideGammaZeroNoAnchorsSelector, TideGammaZeroNoEntropyRestartSelector,
        TideGammaZeroUniformCrossoverSelector, TideGammaZeroXORSelector,
    )
}
LABELS = {TIDE: MAIN[TIDE], **ABLATIONS}
SOURCES = ("run_pilot.py", "run_gnb_comparison.py", "run_ablations.py")


class TideLiteFixedCrossoverSelector(TideGammaZeroSelector):
    """Historical TiDE-Lite bit mixture using the corrected TiDE search loop."""

    name = "tide_lite_cr05"

    def __init__(self):
        super().__init__(
            use_anova_seed=True,
            use_sfs_seed=False,
            entropy_restart=True,
            fixed_tournament_size=20,
            random_seed_name=self.name,
        )
        self.configuration.update({
            "crossover": "fixed_cr_0.5",
            "mutation": "per_bit_target_guide_random_donor_mixture",
            "mutation_mode": "fused",
            "tournament_pressure": "fixed_20; target_excluded",
        })

    def _trial(self, population, scores, current, entropy, generator):
        guide = self._tournament(scores, entropy, generator, current)
        donor = int(generator.choice([
            index for index in range(len(population)) if index not in (current, guide)
        ]))
        draws = generator.random(population.shape[1])
        child = population[current].copy()
        from_donor = draws >= 0.75
        from_guide = (draws >= 0.50) & ~from_donor
        child[from_donor] = population[donor, from_donor]
        child[from_guide] = population[guide, from_guide]
        return self._nonempty(child, generator)


LITE = TideLiteFixedCrossoverSelector.name
WITH_LITE_LABELS = {**LABELS, LITE: "TiDE-Lite"}


def load_reference(path):
    frame = pd.read_csv(path, float_precision="round_trip", dtype={"candidate": str})
    return frame.loc[frame.method.eq(TIDE)].set_index("dataset", verify_integrity=True)


def select_variant(data_root, dataset, learner, method, budget):
    selector_type = TideLiteFixedCrossoverSelector if method == LITE else SELECTORS[method]
    row = search_task(
        data_root, dataset, learner, budget,
        selector_type=selector_type, penalty=0.0,
    )
    return {**row, "method": method, "lambda": 0.0, "selection": "wrapper_mask"}


def export_summary(path, results, labels=LABELS):
    frame = pd.DataFrame(results)
    scores = frame.pivot(index=["dataset", "learner"], columns="method", values="test_ba")
    if set(scores.columns) != set(labels) or scores.isna().any().any():
        raise ValueError("Incomplete paired ablation scores")
    ranks = scores.round(12).rank(axis=1, ascending=False, method="average").mean()
    places = ranks.round(12).rank(method="min").astype(int)
    selected_pct = frame.groupby("method").selected_pct.mean()
    rows = [
        {
            "method": method,
            "method_label": labels[method],
            "place": int(places[method]),
            "mean_test_rank": float(ranks[method]),
            "mean_test_ba_pct": 100 * float(scores[method].mean()),
            "mean_selected_pct": float(selected_pct[method]),
            "contrast": "Full TiDE minus variant",
            **paired_summary(scores[TIDE] - scores[method]),
        }
        for method in sorted(labels, key=lambda method: (places[method], method))
    ]
    write_csv(path, rows)


def run_learner(output, reference, data_root, entries, learner, workers, budget, reuse=None):
    datasets = [entry["id"] for entry in entries]
    source_protocol = json.loads((reference / "protocol.json").read_text())
    sources = {
        str(path.relative_to(PACKAGE)): sha(path)
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
    }
    expected = {
        "data_root": str(data_root),
        "data_sha256": {entry["id"]: entry["prepared_sha256"] for entry in entries},
        "split_sha256": {entry["id"]: entry["splits_sha256"] for entry in entries},
        "repeat": 1,
        "train_split": ["r00_train", "r00_validation"],
        "test_split": "r00_test",
        "folds": FOLDS,
        "cv_base_seed": CV_SEED,
        "learner": learner,
        "method": TIDE,
        "lambda": 0.0,
        "budget": budget,
        "implementation_sha256": sources,
    }
    if any(source_protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Full TiDE reference uses a different protocol: {reference}")
    labels = WITH_LITE_LABELS if reuse is not None else LABELS
    methods = (LITE,) if reuse is not None else tuple(ABLATIONS)
    config = {
        **expected, "ablation_methods": [method for method in labels if method != TIDE],
        "reference": str(reference),
        "reference_selection_sha256": sha(reference / "selection_plan.csv"),
        "reference_results_sha256": sha(reference / "results.csv"),
        "runner_sha256": {name: sha(IMPLEMENTATION / name) for name in SOURCES},
    }
    if reuse is not None:
        prior = json.loads((reuse / "protocol.json").read_text())
        if (
            any(prior.get(key) != value for key, value in expected.items())
            or prior["ablation_methods"] != list(ABLATIONS)
            or prior["reference_results_sha256"] != config["reference_results_sha256"]
        ):
            raise ValueError(f"Cannot reuse ablations with a different protocol: {reuse}")
        config["reused_ablations"] = {
            "directory": str(reuse),
            "selection_plan_sha256": sha(reuse / "selection_plan.csv"),
            "results_sha256": sha(reuse / "results.csv"),
        }
    file = output / "protocol.json"
    results_file = output / "results.csv"
    if file.exists():
        previous = json.loads(file.read_text())
        if results_file.is_file():
            previous["runner_sha256"] = config["runner_sha256"]
        if previous != config:
            raise ValueError(f"Existing output uses another protocol: {file}")
    else:
        write_json(file, config)

    reference_plan = load_reference(reference / "selection_plan.csv")
    if set(reference_plan.index) != set(datasets) or not (
        reference_plan.learner.eq(learner)
        & reference_plan["lambda"].eq(0)
        & reference_plan.unique_evaluations.eq(budget)
    ).all():
        raise ValueError(f"Incomplete or invalid reference selection plan: {reference}")

    if results_file.is_file():
        results = pd.read_csv(results_file, float_precision="round_trip", dtype={"candidate": str})
        expected_keys = {(dataset, method) for dataset in datasets for method in labels}
        if (
            len(results) != len(expected_keys)
            or set(zip(results.dataset, results.method)) != expected_keys
            or not (results.learner.eq(learner) & results["lambda"].eq(0)).all()
        ):
            raise ValueError(f"Incomplete or invalid ablation results: {results_file}")
        rows = results.to_dict("records")
        export_summary(output / "summary.csv", rows, labels)
        print(f"{learner}: reusing {len(rows)} completed results", flush=True)
        return rows

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    tasks = [(dataset, method) for method in methods for dataset in datasets]
    selected, pending = {}, []
    for dataset, method in tasks:
        path = checkpoints / f"{dataset}__{method}.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if (row["dataset"], row["learner"], row["method"], row["lambda"]) != (dataset, learner, method, 0):
                raise ValueError(f"Invalid ablation checkpoint: {path}")
            selected[dataset, method] = row
        else:
            pending.append((dataset, method))
    print(f"{learner} ablations: {len(selected)}/{len(tasks)} ready, {workers} workers", flush=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        searches = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(select_variant)(data_root, dataset, learner, method, budget)
            for dataset, method in pending
        )
        for row in searches:
            dataset, method = row["dataset"], row["method"]
            ref = reference_plan.loc[dataset]
            if row["fold_seed"] != ref.fold_seed or not np.isclose(
                row["all_train_cv_ba"], ref.all_train_cv_ba, rtol=0, atol=ZERO_TOL
            ):
                raise ValueError(f"CV differs from the reference for {dataset}/{learner}/{method}")
            write_json(checkpoints / f"{dataset}__{method}.json", row)
            selected[dataset, method] = row
            print(f"{learner} ablations: {len(selected)}/{len(tasks)} {dataset} {method}", flush=True)

        plan = [selected[key] for key in tasks]
        archived_plan = None
        if reuse is not None:
            archived_plan = pd.read_csv(
                reuse / "selection_plan.csv", float_precision="round_trip", dtype={"candidate": str}
            ).set_index(["dataset", "method"], verify_integrity=True)
            if set(archived_plan.index) != {(dataset, method) for dataset in datasets for method in ABLATIONS}:
                raise ValueError(f"Incomplete archived ablation plan: {reuse}")
        prior_rows = [] if archived_plan is None else archived_plan.reset_index().to_dict("records")
        write_csv(output / "selection_plan.csv", prior_rows + plan)
        baseline = load_reference(reference / "results.csv")
        if set(baseline.index) != set(datasets) or not baseline.candidate.eq(reference_plan.candidate).all():
            raise ValueError(f"Reference Test scores do not correspond to the frozen masks: {reference}")
        print(f"{learner}: scoring fixed ablation masks on Test", flush=True)
        results = []
        for row in plan:
            full = baseline.loc[row["dataset"]]
            if row["candidate"] == full.candidate:
                # Identical feature masks use the same fitted learner.
                scored = {
                    **row, "n_test": int(full.n_test), "test_ba": float(full.test_ba),
                    "all_test_ba": float(full.all_test_ba), "test_ba_gain_pp": float(full.test_ba_gain_pp),
                }
            else:
                scored = score_test(data_root, row)
                if not np.isclose(scored["all_test_ba"], full.all_test_ba, rtol=0, atol=ZERO_TOL):
                    raise ValueError(f"Test baseline differs for {row['dataset']}/{learner}")
            results.append(scored)
        if reuse is None:
            results.extend(baseline.reset_index().to_dict("records"))
        else:
            archived = pd.read_csv(reuse / "results.csv", float_precision="round_trip", dtype={"candidate": str})
            saved_tide = archived.loc[archived.method.eq(TIDE)].set_index("dataset", verify_integrity=True)
            saved_variants = archived.loc[archived.method.ne(TIDE)].set_index(
                ["dataset", "method"], verify_integrity=True
            )
            if (
                set(saved_tide.index) != set(datasets)
                or not saved_tide.sort_index().equals(baseline.sort_index())
                or set(saved_variants.index) != set(archived_plan.index)
                or not saved_variants.candidate.eq(archived_plan.candidate).all()
                or not (archived.learner.eq(learner) & archived["lambda"].eq(0)).all()
            ):
                raise ValueError(f"Archived results do not match the paired selections: {reuse}")
            results.extend(archived.to_dict("records"))
    write_csv(results_file, results)
    export_summary(output / "summary.csv", results, labels)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--include-lite", action="store_true", help="Add TiDE-Lite to the completed panel.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if set(SELECTORS) != set(ABLATIONS):
        raise ValueError("The selector registry differs from the six manuscript ablations")
    entries = dataset_entries("revision")
    for entry in entries:
        verify(entry, BENCHMARK)
    archived = RUNS / "lambda0-ablations"
    output = args.output or (archived.with_name("lambda0-ablations-with-lite") if args.include_lite else archived)
    output.mkdir(parents=True, exist_ok=True)
    reference = RUNS / "lambda0-comparison"
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another ablation run is using {output}\n")
        results = []
        for learner in ("GNB", "NC", "OLS", "DT"):
            directory = output / learner.lower()
            directory.mkdir(exist_ok=True)
            results.extend(run_learner(
                directory, reference / learner.lower(), BENCHMARK, entries, learner, args.workers, BUDGET,
                reuse=archived / learner.lower() if args.include_lite else None,
            ))
        labels = WITH_LITE_LABELS if args.include_lite else LABELS
        export_summary(output / "summary-overall.csv", results, labels)
        print(f"Ablation results exported to {output}", flush=True)


if __name__ == "__main__":
    main()

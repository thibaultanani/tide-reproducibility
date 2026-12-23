#!/usr/bin/env python3
"""Replay archived 80/20 selection tasks with a Train-CV event journal."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from joblib import Parallel, delayed, parallel_config
import pandas as pd
from threadpoolctl import threadpool_limits

from run_pilot import BENCHMARK, BUDGET, LEARNERS, PACKAGE, RUNS, load_training, training_folds, write_csv, write_json
from feature_selection_benchmark import wrappers
from prepare_data import sha, verify
from run_ablations import LITE, SELECTORS, TIDE, TideLiteFixedCrossoverSelector
from run_gnb_comparison import WRAPPERS
from study import dataset_entries


ARCHIVE = PACKAGE / "results" / "80-20"
ANALYSIS = ARCHIVE / "analysis"
INTERVAL = 500
CHECKPOINTS = tuple(range(INTERVAL, BUDGET + 1, INTERVAL))
TOLERANCE = 1e-12
REPLAY_SELECTORS = {**WRAPPERS, **SELECTORS, LITE: TideLiteFixedCrossoverSelector}
PLAN_FIELDS = ["dataset", "learner", "method", "candidate", "cardinality", "fold_seed", "lambda",
               "repeat", "n_features", "n_train", "train_cv_ba", "unique_evaluations", "search_seconds"]
EVENT_FIELDS = ["candidate", "cardinality", "evaluations_remaining", "evaluations_used", "train_cv_ba",
                "elapsed_search_seconds", "improvement", "checkpoint", "final"]


class SearchJournal:
    def __init__(self, budget, interval):
        self.budget = budget
        self.interval = interval
        self.best_score = -math.inf
        self.best_mask = ()
        self.events = []
        self.started = perf_counter()

    def record(self, subset, score, evaluations):
        improved = score > self.best_score
        if score >= self.best_score:
            mask = tuple(sorted(subset))
            if improved or mask < self.best_mask:
                self.best_score, self.best_mask = score, mask
        final = evaluations == self.budget
        checkpoint = evaluations % self.interval == 0 or final
        if improved or checkpoint:
            self.events.append({
                "candidate": ",".join(map(str, self.best_mask)),
                "cardinality": len(self.best_mask),
                "evaluations_remaining": self.budget - evaluations,
                "evaluations_used": evaluations,
                "train_cv_ba": float(self.best_score),
                "elapsed_search_seconds": perf_counter() - self.started,
                "improvement": improved,
                "checkpoint": checkpoint,
                "final": final,
            })


def trace_search(selector, train_X, train_y, folds, learner, seed_key, budget, interval):
    """Observe new cache entries while delegating every score to the frozen evaluator."""
    journal = SearchJournal(budget, interval)

    class ObservedEvaluator(wrappers.BudgetedHoldout):
        def evaluate(self, subset):
            before = len(self.cache)
            score = super().evaluate(subset)
            after = len(self.cache)
            if after > before:
                journal.record(subset, score, after)
            return score

    with patch.object(wrappers, "BudgetedHoldout", ObservedEvaluator):
        result = selector.search(
            train_X,
            train_y,
            [(fit_X, eval_X) for fit_X, _, eval_X, _ in folds],
            [(fit_y, eval_y) for _, fit_y, _, eval_y in folds],
            LEARNERS[learner],
            seed_key,
            budget=budget,
            stability_penalty=0.0,
            checkpoint_evaluations=(budget,),
        )
    return result, journal.events


def task_key(row):
    return row["learner"], row["dataset"], row["method"]


def validate_trace(trace, reference):
    key = task_key(reference)
    if task_key(trace) != key or trace["fold_seed"] != reference["fold_seed"]:
        raise ValueError(f"Trace does not match the archived task: {key}")
    events = trace["events"]
    expected_score = reference["train_cv_ba"]
    if not events:
        raise ValueError(f"Missing trajectory: {key}")
    last = events[-1]
    if not (
        last["candidate"] == reference["candidate"]
        and last["cardinality"] == reference["cardinality"]
        and math.isclose(last["train_cv_ba"], expected_score, rel_tol=0, abs_tol=TOLERANCE)
        and last["evaluations_used"] == BUDGET
        and last["final"]
    ):
        raise ValueError(f"Replayed final mask or Train-CV BA differs from the original: {key}")
    fixed = tuple(event["evaluations_used"] for event in events if event["checkpoint"])
    if fixed != CHECKPOINTS or events[0]["evaluations_used"] != 1:
        raise ValueError(f"Missing initial record or fixed checkpoints: {key}")
    previous_score, previous_time, previous_evaluations = -math.inf, 0.0, 0
    for event in events:
        score = event["train_cv_ba"]
        elapsed = event["elapsed_search_seconds"]
        evaluations = event["evaluations_used"]
        mask = tuple(map(int, event["candidate"].split(",")))
        if not (
            0 <= score <= 1
            and score >= previous_score
            and event["improvement"] == (score > previous_score)
            and event["final"] == (evaluations == BUDGET)
            and (event["improvement"] or event["checkpoint"])
            and math.isfinite(elapsed)
            and elapsed >= previous_time
            and previous_evaluations < evaluations <= BUDGET
            and evaluations + event["evaluations_remaining"] == BUDGET
            and len(mask) == event["cardinality"]
            and tuple(sorted(set(mask))) == mask
            and 0 <= mask[0] <= mask[-1] < reference["n_features"]
        ):
            raise ValueError(f"Invalid event at {evaluations} distinct evaluations: {key}")
        previous_score, previous_time, previous_evaluations = score, elapsed, evaluations


def replay(reference, destination):
    learner, dataset, method = task_key(reference)
    X, y, train = load_training(BENCHMARK, dataset)
    train_X, train_y = X[train], y[train]
    fold_seed, folds = training_folds(train_X, train_y, dataset)
    if fold_seed != reference["fold_seed"] or train_X.shape != (reference["n_train"], reference["n_features"]):
        raise ValueError(f"Training inputs differ from the original: {(learner, dataset, method)}")
    result, events = trace_search(
        REPLAY_SELECTORS[method](), train_X, train_y, folds, learner, f"{dataset}:repeat-1", BUDGET, INTERVAL,
    )
    if result.unique_evaluations != BUDGET or len(result.checkpoints) != 1:
        raise ValueError(f"Replay ended before the final checkpoint: {task_key(reference)}")
    terminal = result.checkpoints[-1]
    if (
        events[-1]["candidate"] != ",".join(map(str, terminal.indices))
        or events[-1]["train_cv_ba"] != terminal.metadata["optimization_score"]
    ):
        raise ValueError(f"Journal and frozen evaluator disagree: {task_key(reference)}")
    trace = {
        "learner": learner, "dataset": dataset, "method": method,
        "repeat": 1, "fold_seed": fold_seed, "budget": BUDGET, "events": events,
    }
    validate_trace(trace, reference)
    write_json(destination, trace)
    return task_key(reference)


def load_plan(panel):
    protocol_path = ARCHIVE / "protocol.json"
    provenance = json.loads((ANALYSIS / "provenance.json").read_text())
    protocol = json.loads(protocol_path.read_text())
    if sha(protocol_path) != provenance["benchmark_protocol_sha256"]:
        raise ValueError("The benchmark archive differs from the analysis provenance")
    if (
        protocol["repeat"] != 1
        or protocol["train_split"] != ["r00_train", "r00_validation"]
        or protocol["lambda"] != 0
        or protocol["budget"] != BUDGET
        or provenance["checkpoint_interval"] != INTERVAL
    ):
        raise ValueError("The analysis requires the unpenalized first-partition benchmark")
    for path, digest in protocol["implementation_sha256"].items():
        if sha(PACKAGE / path) != digest:
            raise ValueError(f"Implementation differs from the benchmark: {path}")
    entries = dataset_entries("revision")
    for entry in entries:
        name = entry["id"]
        if (
            entry["prepared_sha256"] != protocol["data_sha256"][name]
            or entry["splits_sha256"] != protocol["split_sha256"][name]
        ):
            raise ValueError(f"Dataset inputs differ from the benchmark: {name}")
        verify(entry, BENCHMARK)

    reference = ARCHIVE / ("main" if panel == "search" else "ablations") / "task_results.csv"
    reference_sha = sha(reference)
    if reference_sha != provenance[panel]["archived_task_results_sha256"]:
        raise ValueError("The reference selection plan differs from the published results")
    ranked = pd.read_csv(reference.parent / ("ranking-overall.csv" if panel == "search" else "summary-overall.csv"))
    methods = provenance[panel]["methods"]
    labels = ranked.set_index("method").loc[methods, "method_label"].to_dict()
    tasks = pd.read_csv(reference, usecols=PLAN_FIELDS, dtype={"candidate": str}, float_precision="round_trip")
    tasks = tasks[tasks.method.isin(methods)]
    keys = set(zip(tasks.learner, tasks.dataset, tasks.method))
    if (
        len(tasks) != 960 or len(keys) != 960
        or keys != {(learner, entry["id"], method) for learner in LEARNERS for entry in entries for method in methods}
        or not tasks["lambda"].eq(0).all() or not tasks.repeat.eq(1).all()
        or not tasks.unique_evaluations.eq(BUDGET).all()
    ):
        raise ValueError("Incomplete selection plan for the eight replay methods")
    config = {
        "panel": panel, "methods": labels, "budget": BUDGET, "checkpoint_interval": INTERVAL,
        "reference_sha256": reference_sha, "benchmark_protocol_sha256": sha(protocol_path),
        "replay_script_sha256": sha(Path(__file__)),
    }
    return tasks.to_dict("records"), config


def reuse_full_tide(path, tasks):
    rows = pd.read_csv(path, dtype={"candidate": str}, float_precision="round_trip")
    traces = {}
    refs = {task_key(task): task for task in tasks if task["method"] == TIDE}
    rows = rows[rows.method.eq(TIDE)]
    for key, group in rows.groupby(["learner", "dataset", "method"]):
        learner, dataset, method = key
        events = group.sort_values("evaluations_used")[EVENT_FIELDS].to_dict("records")
        trace = {
            "learner": learner, "dataset": dataset, "method": method,
            "fold_seed": int(group.fold_seed.iloc[0]), "events": events,
        }
        validate_trace(trace, refs[key])
        traces[key] = trace
    if traces.keys() != refs.keys():
        raise ValueError("Expected 120 matched full-TiDE trajectories")
    return traces


def summarize_checkpoints(scores):
    ordered = scores.copy()
    ordered["mean_train_cv_rank"] = ordered.groupby(
        ["learner", "dataset", "evaluations_used"]
    ).train_cv_ba.transform(lambda values: values.round(12).rank(ascending=False, method="average"))
    groups = ["evaluations_used", "method", "method_label"]
    metrics = {
        "mean_train_cv_ba": ("train_cv_ba", "mean"),
        "mean_train_cv_rank": ("mean_train_cv_rank", "mean"),
        "n_pairs": ("train_cv_ba", "size"),
    }
    learners = ordered.rename(columns={"learner": "scope"}).groupby(["scope", *groups], as_index=False).agg(**metrics)
    overall = ordered.groupby(groups, as_index=False).agg(**metrics).assign(scope="Overall")
    return pd.concat([learners, overall], ignore_index=True).rename(columns={"evaluations_used": "evaluation_budget"})


def export(output, tasks, locations, labels):
    rows = []
    for task in tasks:
        key = task_key(task)
        learner, dataset, method = key
        trace = json.loads(locations[key].read_text())
        validate_trace(trace, task)
        tags = {
            "learner": learner, "dataset": dataset, "method": method,
            "method_label": labels[method], "repeat": 1,
            "fold_seed": trace["fold_seed"], "evaluation_budget": BUDGET,
        }
        rows.extend({**tags, **event} for event in trace["events"])
    events = pd.DataFrame(rows)
    fixed = events[events.checkpoint]
    if len(fixed) != len(tasks) * len(CHECKPOINTS):
        raise ValueError("Incomplete checkpoint table")
    events.to_csv(output / "train_cv_events.csv.gz", index=False)
    fixed.to_csv(output / "train_cv_checkpoints.csv.gz", index=False)
    summary = summarize_checkpoints(fixed)
    write_csv(output / "train_cv_convergence_summary.csv", summary.to_dict("records"))
    print(f"Exported {len(tasks)} verified trajectories with {len(fixed)} fixed checkpoints.", flush=True)


def run(panel, output, workers, full_tide_events):
    tasks, config = load_plan(panel)
    reused = reuse_full_tide(full_tide_events, tasks) if panel == "ablations" else {}
    if reused:
        config["reused_events_sha256"] = sha(full_tide_events)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != config:
        raise ValueError(f"Cannot mix replay protocols in {output}")
    write_json(protocol_path, config)
    task_dir = output / "tasks"
    task_dir.mkdir(exist_ok=True)
    locations, pending = {}, []
    for task in tasks:
        key = task_key(task)
        dest = task_dir / ("__".join(key) + ".json")
        locations[key] = dest
        if dest.exists():
            validate_trace(json.loads(dest.read_text()), task)
        elif key in reused:
            write_json(dest, reused[key])
        else:
            pending.append(task)
    done = len(tasks) - len(pending)
    print(f"{panel}: {done}/{len(tasks)} verified, {len(pending)} remaining, {workers} workers", flush=True)
    pending.sort(key=lambda task: task["search_seconds"], reverse=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        completions = Parallel(n_jobs=workers, batch_size=1, return_as="generator_unordered")(
            delayed(replay)(task, locations[task_key(task)]) for task in pending
        )
        for count, key in enumerate(completions, start=done + 1):
            print(f"{count}/{len(tasks)} verified {' / '.join(key)}", flush=True)
    export(output, tasks, locations, config["methods"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("search", "ablations"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-tide-events", type=Path, default=ANALYSIS / "search" / "train_cv_events.csv.gz")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    output = args.output or RUNS / "analysis" / args.panel
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another replay is using {output}\n")
        run(args.panel, output, args.workers, args.full_tide_events)


if __name__ == "__main__":
    main()

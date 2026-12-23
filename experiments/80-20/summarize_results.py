#!/usr/bin/env python3
"""Rebuild the revised benchmark statistics from the two task result tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_gnb_comparison import ranking_rows
from run_pilot import BUDGET, PACKAGE, RUNS
from run_ablations import LABELS, WITH_LITE_LABELS
from prepare_data import sha
from study import LEARNERS, MAIN, TIDE, dataset_entries
from summarize import (
    MAIN_BOOTSTRAP, MAIN_SEED, ablation_comparison, compute_statistical_table,
    fit_clustered_ols,
)
from latex_tables import write_latex


ARCHIVE = PACKAGE / "results" / "80-20"
PAIR_KEYS = ["dataset", "learner"]
TASK_KEYS = [*PAIR_KEYS, "method"]


def load_panel(path, datasets, labels):
    tasks = pd.read_csv(path, float_precision="round_trip", dtype={"candidate": str})
    expected = pd.MultiIndex.from_product([datasets, LEARNERS, labels], names=TASK_KEYS)
    observed = tasks.set_index(TASK_KEYS).index
    if not observed.is_unique or len(expected.difference(observed)) or len(observed.difference(expected)):
        raise ValueError(f"Expected a complete revised dataset–learner–method panel in {path}")
    if not tasks.repeat.eq(1).all() or not tasks["lambda"].eq(0).all():
        raise ValueError(f"Expected one unpenalized result per task in {path}")
    if not tasks.test_ba.between(0, 1).all() or not tasks.train_cv_ba.between(0, 1).all():
        raise ValueError(f"Invalid balanced accuracy in {path}")
    if not tasks.unique_evaluations.between(0, BUDGET).all():
        raise ValueError(f"Invalid wrapper budget in {path}")
    if not tasks.n_features.eq(tasks.dataset.map({key: entry["p"] for key, entry in datasets.items()})).all():
        raise ValueError(f"Unexpected number of predictors in {path}")
    for row in tasks.itertuples(index=False):
        indices = tuple(map(int, row.candidate.split(",")))
        if indices != tuple(sorted(set(indices))) or len(indices) != row.cardinality:
            raise ValueError(f"Invalid mask for {row.dataset}/{row.learner}/{row.method} in {path}")
        if not (0 <= indices[0] <= indices[-1] < row.n_features):
            raise ValueError(f"Feature index out of bounds in {path}")
    if not np.allclose(tasks.selected_pct, 100 * tasks.cardinality / tasks.n_features, rtol=0, atol=1e-12):
        raise ValueError(f"Inconsistent feature percentages in {path}")
    return tasks


def test_scores(tasks):
    return tasks.pivot(index=PAIR_KEYS, columns="method", values="test_ba")


def test_ranks(scores):
    return scores.round(12).rank(axis=1, ascending=False, method="average")


def leaderboards(tasks, scores, labels, reference, contrast=None):
    overall = pd.DataFrame(ranking_rows(tasks, scores, labels, reference, contrast))
    by_learner = pd.DataFrame([
        {"learner": learner, **row}
        for learner in LEARNERS
        for row in ranking_rows(
            tasks[tasks.learner.eq(learner)], scores.xs(learner, level="learner", drop_level=False),
            labels, reference, contrast,
        )
    ])
    return overall, by_learner


def rank_heatmap_table(overall, by_learner):
    learner_ranks = by_learner.pivot(index="method", columns="learner", values="mean_test_rank")
    return (overall.set_index("method")[["method_label", "mean_test_rank"]]
            .rename(columns={"mean_test_rank": "Overall"}).join(learner_ranks)
            .reset_index()[["method", "method_label", *LEARNERS, "Overall"]])


def main_statistics(scores, ranks, datasets):
    cells = (scores.stack().rename("test_ba").to_frame().join(ranks.stack().rename("test_rank"))
             .reset_index().rename(columns={"learner": "learner_label"}))
    pairs = compute_statistical_table(cells, MAIN_BOOTSTRAP, MAIN_SEED)
    regression = (100 * (scores[TIDE] - scores.drop(columns=TIDE).mean(axis=1)))
    regression = regression.rename("tide_relative_advantage_ba").reset_index()
    regression = regression.rename(columns={"learner": "learner_label"})
    metadata = pd.DataFrame.from_dict(datasets, orient="index")
    covariates = pd.DataFrame({
        "log2_n": np.log2(metadata.n.astype(float)),
        "log2_p": np.log2(metadata.p.astype(float)),
        "imbalance_index": 1 - 2 * metadata[["n0", "n1"]].min(axis=1) / metadata.n,
    })
    coefficients, contrasts, model = fit_clustered_ols(regression.join(covariates, on="dataset"))
    return pairs, coefficients, contrasts, model


def ablation_statistics(scores):
    variants = {key: label for key, label in WITH_LITE_LABELS.items() if key != TIDE}
    ba, _ = ablation_comparison(scores, is_rank=False, variants=variants)
    rank, _ = ablation_comparison(test_ranks(scores), is_rank=True, variants=variants)
    ba = ba.rename(columns={
        "delta": "delta_ba_pp", "ci_low": "ba_ci_low_pp", "ci_high": "ba_ci_high_pp",
        "p_raw": "p_ba_raw", "p_holm": "p_ba_holm",
    })
    rank = rank.drop(columns=["label", "wins", "ties", "losses"]).rename(columns={
        "delta": "delta_rank", "ci_low": "rank_ci_low", "ci_high": "rank_ci_high",
        "p_raw": "p_rank_raw", "p_holm": "p_rank_holm",
    })
    return ba.merge(rank, on="method", validate="one_to_one")


def verify_archive(tables, model):
    for name, actual in tables.items():
        expected = pd.read_csv(ARCHIVE / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True), expected, check_like=True,
            check_exact=False, atol=1e-12, rtol=0,
            obj=name,
        )
    published = json.loads((ARCHIVE / "protocol.json").read_text(encoding="utf-8"))
    expected = published["exploratory_learner_regression"]
    pd.testing.assert_series_equal(
        pd.Series(model), pd.Series(expected), check_exact=False, atol=1e-12, rtol=0,
        obj="Exploratory regression model",
    )
    analysis = ARCHIVE / "analysis"
    provenance = json.loads((analysis / "provenance.json").read_text(encoding="utf-8"))
    fingerprints = {
        ARCHIVE / "protocol.json": provenance["benchmark_protocol_sha256"],
        ARCHIVE / "main/task_results.csv": provenance["search"]["archived_task_results_sha256"],
        ARCHIVE / "ablations/task_results.csv": provenance["ablations"]["archived_task_results_sha256"],
        **{analysis / path: digest for path, digest in provenance["file_sha256"].items()},
    }
    for path, digest in fingerprints.items():
        if sha(path) != digest:
            raise ValueError(f"Archive checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=ARCHIVE / "main" / "task_results.csv")
    parser.add_argument("--ablations", type=Path, default=ARCHIVE / "ablations" / "task_results.csv")
    parser.add_argument("--output", type=Path, default=RUNS / "statistics")
    parser.add_argument("--verify-archive", action="store_true", help="Check the rebuilt tables against the published archive.")
    parser.add_argument("--heatmap", action="store_true", help="Render Figure 2 in PDF, PNG and SVG.")
    args = parser.parse_args()

    datasets = {entry["id"]: entry for entry in dataset_entries("revision")}
    main_tasks = load_panel(args.main, datasets, MAIN)
    ablation_tasks = load_panel(args.ablations, datasets, WITH_LITE_LABELS)
    pd.testing.assert_frame_equal(
        main_tasks[main_tasks.method.eq(TIDE)].set_index(TASK_KEYS).sort_index(),
        ablation_tasks[ablation_tasks.method.eq(TIDE)].set_index(TASK_KEYS).sort_index(),
        check_like=True, check_exact=True, obj="Shared full-TiDE task rows",
    )
    main_scores = test_scores(main_tasks)
    ablation_scores = test_scores(ablation_tasks)
    main_overall, main_by_learner = leaderboards(main_tasks, main_scores, MAIN, "all")
    ablation_overall, ablation_by_learner = leaderboards(
        ablation_tasks, ablation_scores, WITH_LITE_LABELS, TIDE, "Full TiDE minus variant",
    )
    original_six, _ = leaderboards(
        ablation_tasks, ablation_scores[list(LABELS)], LABELS, TIDE, "Full TiDE minus variant",
    )
    main_paired, coefficients, contrasts, model = main_statistics(main_scores, test_ranks(main_scores), datasets)
    ablation_paired = ablation_statistics(ablation_scores)
    tables = {
        "main/ranking-overall.csv": main_overall,
        "main/ranking-by-learner.csv": main_by_learner,
        "main/pairwise.csv": main_paired,
        "main/learner-regression.csv": coefficients,
        "main/learner-contrasts.csv": contrasts,
        "ablations/summary-overall.csv": ablation_overall,
        "ablations/summary-by-learner.csv": ablation_by_learner,
        "ablations/summary-original-six-ablations.csv": original_six,
        "ablations/pairwise.csv": ablation_paired,
    }
    if args.verify_archive:
        verify_archive(tables, model)
        print(f"Verified {len(tables)} statistical tables, the exploratory regression and the archive checksums.")
    for name, table in tables.items():
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    (args.output / "main" / "learner-regression-model.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf-8",
    )
    write_latex(args.output / "latex", main_tasks, ablation_tasks, tables, model)
    heatmap = rank_heatmap_table(main_overall, main_by_learner)
    heatmap.to_csv(args.output / "main" / "mean-test-ranks.csv", index=False)
    if args.heatmap:
        from render_figures import draw_rank_heatmap, save

        save(draw_rank_heatmap(heatmap), args.output, "figure-2", facecolor="white")
    print(f"Statistical and LaTeX tables written to {args.output}")


if __name__ == "__main__":
    main()

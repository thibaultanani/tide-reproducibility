#!/usr/bin/env python3
"""Regenerate manuscript Figures 2–6 from the published 80/20 analysis tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from replay_train_cv import ANALYSIS, ARCHIVE, CHECKPOINTS, TIDE
from run_pilot import RUNS
from study import LEARNERS
from summarize_results import rank_heatmap_table


SEARCH_METHODS = {
    "tide_gamma0": ("TiDE", "#1f77b4", 2.8),
    "dbde_peng2016": ("DBDE", "#2ca02c", 1.65),
    "nsga2": ("NSGA-II", "#8c564b", 1.65),
    "de_best1_bin": ("DE/best/1/bin", "#ff7f0e", 1.65),
    "de_pbest1_bin": ("DE/pbest/1/bin", "#bcbd22", 1.65),
    "de_rand1_bin": ("DE/rand/1/bin", "#d62728", 1.65),
    "genetic_algorithm": ("GA", "#9467bd", 1.65),
    "local_search_restarts": ("Local search", "#e377c2", 1.65),
}

BUDGET_METHODS = {
    "tide_gamma0": ("TiDE", "#1f77b4", 2.8),
    "dbde_peng2016": ("DBDE", "#2ca02c", 1.65),
    "nsga2": ("NSGA-II", "#8c564b", 1.65),
    "de_best1_bin": ("DE/best/1/bin", "#ff7f0e", 1.65),
    "de_pbest1_bin": ("DE/pbest/1/bin", "#bcbd22", 1.65),
    "de_rand1_bin": ("DE/rand/1/bin", "#d62728", 1.65),
    "genetic_algorithm": ("GA", "#9467bd", 1.65),
    "local_search_restarts": ("Local search", "#e377c2", 1.65),
}

FAMILIES = {
    "All features": ("#70757c", ("all",)),
    "Filters": ("#0072b2", ("anova", "mrmr", "multisurf")),
    "Embedded rankings": ("#108063", ("lasso_logistic_l1", "random_forest_importance")),
    "Sequential wrappers": ("#8060a5", ("sfs", "sffs", "sbs", "sbfs")),
    "Random / local search": ("#927400", ("random_search", "local_search_restarts")),
    "GA / NSGA-II": ("#aa4b87", ("genetic_algorithm", "nsga2")),
    "Differential evolution": ("#c8512b", ("de_rand1_bin", "de_pbest1_bin", "de_best1_bin",
                                          "dbde_peng2016", "binary_jade_pereira2019", "tide_gamma0")),
}

SHORT_NAMES = dict(zip(("de_rand1_bin", "de_pbest1_bin", "de_best1_bin"),
                       ("DE/rand", "DE/pbest", "DE/best")))

ABLATION_METHODS = {
    TIDE: ("TiDE", "#1f77b4"),
    "tide_gamma0_anova_only": ("TiDE-ANOVA", "#008b74"),
    "tide_gamma0_no_anchors": ("TiDE-RI", "#a05b29"),
    "tide_gamma0_xor": ("TiDE-XOR", "#d62728"),
    "tide_gamma0_fixed_tournament20": ("TiDE-FT", "#db8100"),
    "tide_gamma0_uniform_crossover": ("TiDE-FCR", "#9467bd"),
    "tide_gamma0_no_entropy_restart": ("TiDE-NR", "#777777"),
}

ABLATION_METHODS["tide_lite_cr05"] = ("TiDE-Lite", "#b74883")


def draw_rank_heatmap(ranks: pd.DataFrame) -> plt.Figure:
    columns = [*LEARNERS, "Overall"]
    table = ranks.set_index("method_label")[columns]
    values = table.to_numpy()
    n_methods = len(table)
    figure, axis = plt.subplots(figsize=(8.7, 13.2))
    figure.subplots_adjust(left=.37, right=.96, top=.92, bottom=.095)
    image = axis.imshow(values, cmap="RdYlGn_r", vmin=1, vmax=n_methods, aspect="auto")
    axis.set_xticks(range(len(columns)), columns, fontsize=11.5, fontweight="bold")
    axis.tick_params(length=0, top=False, bottom=False, labeltop=True, labelbottom=False)
    axis.set_yticks(range(n_methods), table.index, fontsize=11.2, fontweight="bold")
    axis.axvline(len(LEARNERS) - .5, color="#333333", linewidth=1.8)
    minima = values.min(axis=0)
    for (row, column), rank in np.ndenumerate(values):
        axis.text(column, row, f"{rank:.2f}", ha="center", va="center", fontsize=10.4,
                  fontweight="bold" if rank == minima[column] else "normal", color="#111111")
    colorbar_axis = axis.inset_axes([.09, -.075, .82, .034])
    colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_ticks([1, 5, 10, 15, n_methods])
    colorbar.set_label("Mean test rank (lower is better)", fontsize=10.5, labelpad=3)
    colorbar.ax.xaxis.set_label_position("top")
    return figure


def plot_labels(ax: plt.Axes, summary: pd.DataFrame, coords: dict[str, tuple[float, float]]) -> None:
    """Place names and leader lines around points in the axes' data coordinates."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_pixels = fig.dpi / 72
    pixels = ax.transData.transform(list(coords.values()))
    used = [Bbox.from_extents(x-7, y-7, x+7, y+7) for x, y in pixels]
    outer = ax.get_window_extent().padded(-12)
    angles = np.radians([30, 75, 120, 160, -30, -75, -120, -160, 0, 180, 90, -90])
    offsets = [(r*np.cos(angle), r*np.sin(angle))
               for r in (8, 15, 23, 33, 45, 59, 75, 94, 115)
               for angle in angles]
    # Give the focal method first choice, then label the densest areas first.
    distances = np.linalg.norm(pixels[:, None, :] - pixels[None, :, :], axis=2)
    crowding = (distances < 50).sum(axis=1)
    order = [TIDE, *(m for m in summary.index[np.argsort(-crowding, kind="stable")] if m != TIDE)]
    for method in order:
        row = summary.loc[method]
        px, py = ax.transData.transform(coords[method])
        label = SHORT_NAMES.get(method, row.label)
        weight = "bold" if method == TIDE else "normal"
        size = 10 if method == TIDE else 8
        props = FontProperties(size=size, weight=weight)
        width, _, _ = renderer.get_text_width_height_descent(label, props, ismath=False)
        height = size * to_pixels
        for dx, dy in offsets:
            left = px + dx * to_pixels - (width if dx < -2 else 0)
            right = left + width
            mid = py + dy * to_pixels
            box = Bbox.from_extents(left, mid-height/2, right, mid+height/2).padded(2.5)
            if (outer.contains(box.x0, box.y0) and outer.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in used)):
                break
        else:
            raise RuntimeError(f"No label placement found for {label}")
        used.append(box)
        color = FAMILIES[row.family][0] if method == TIDE else "#242a31"
        ax.annotate(label, coords[method], xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < -2 else "left", va="center", color=color,
                    fontproperties=props, zorder=10,
                    arrowprops=dict(arrowstyle="-", linewidth=.55, color="#89939c",
                                    shrinkA=1.5, shrinkB=4))


def draw_search(summary: pd.DataFrame) -> plt.Figure:
    budgets = CHECKPOINTS
    figure, axes = plt.subplots(3, 2, figsize=(14.0, 12.4))
    margin = (budgets[1] - budgets[0]) / 4
    labelled_budgets = [budget for budget in budgets if budget in (budgets[0], budgets[-1]) or budget % 1_000 == 0]
    panels = (
        ("GNB", "mean_train_cv_ba", "(a) Gaussian Naive Bayes", "Mean best-so-far Train-CV BA"),
        ("OLS", "mean_train_cv_ba", "(b) Class-weighted OLS", "Mean best-so-far Train-CV BA"),
        ("NC", "mean_train_cv_ba", "(c) Nearest Centroid", "Mean best-so-far Train-CV BA"),
        ("DT", "mean_train_cv_ba", "(d) Decision Tree", "Mean best-so-far Train-CV BA"),
        ("Overall", "mean_train_cv_ba", "(e) Overall mean Train-CV BA", "Mean best-so-far Train-CV BA"),
        ("Overall", "mean_train_cv_rank", "(f) Overall mean Train-CV rank", "Mean Train-CV rank\n(lower is better)"),
    )
    for axis, (scope, metric, title, ylabel) in zip(axes.flat, panels):
        part = summary[summary.scope.eq(scope)]
        # Draw TiDE last so that it remains visible when trajectories overlap.
        plot_order = [method for method in SEARCH_METHODS if method != "tide_gamma0"] + ["tide_gamma0"]
        for method in plot_order:
            label, color, width = SEARCH_METHODS[method]
            curve = part[part.method.eq(method)].sort_values("evaluation_budget")
            axis.plot(curve.evaluation_budget, curve[metric], label=label, color=color,
                      linewidth=width, marker="o" if method == "tide_gamma0" else None, markersize=3.8)
        if metric == "mean_train_cv_rank":
            axis.invert_yaxis()
        axis.set_xlim(budgets[0] - margin, budgets[-1] + margin)
        axis.set_xticks(labelled_budgets, [f"{budget / 1000:g}k" for budget in labelled_budgets])
        axis.grid(axis="y", color="#d9d9d9", linewidth=.7); axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(title, fontweight="bold", fontsize=15, pad=9)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("Unique subset evaluations (budget)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handle_by_label = dict(zip(labels, handles))
    legend_labels = [values[0] for values in SEARCH_METHODS.values()]
    handles = [handle_by_label[label] for label in legend_labels]
    labels = legend_labels
    figure.legend(handles, labels, ncol=5, loc="lower center", frameon=False,
                  bbox_to_anchor=(.5, .002), columnspacing=1.5, handlelength=2.5, fontsize=10.5)
    figure.subplots_adjust(left=.085, right=.99, top=.97, bottom=.105, hspace=.27, wspace=.24)
    return figure


def draw_budget(curves: pd.DataFrame) -> plt.Figure:
    budget_grid = CHECKPOINTS
    methods = BUDGET_METHODS
    fig, (gain, heatmap) = plt.subplots(2, 1, figsize=(10.7, 7.3),
                                       gridspec_kw={"height_ratios": [1, 1.05]})
    fig.subplots_adjust(left=.17, right=.92, top=.94, bottom=.095, hspace=.25)
    budgets = np.asarray(budget_grid) / budget_grid[-1] * 100
    gain_grid = [budget for budget in budget_grid if budget > 0]
    gain_budgets = budgets[budgets > 0]
    half_step = (budgets[1] - budgets[0]) / 2
    gains = curves.loc[curves.budget_evaluations.gt(0)]
    gain.set_title("(a) Predictive gain under restricted budgets", fontweight="bold", pad=10)
    gain.set_ylabel("Mean Test BA gain over All (pp)")
    for (method, (label, color, width)), marker in zip(methods.items(), "os^DvPXh", strict=True):
        data = gains.loc[gains.method.eq(method)].set_index("budget_evaluations").loc[gain_grid]
        gain.plot(gain_budgets, data.mean_test_ba_gain_pp, label=label, color=color,
                  linewidth=width, marker=marker, markersize=3.6,
                  zorder=5 if method == "tide_gamma0" else 3)
    gain.set_xlim(gain_budgets[0] - half_step, budgets[-1] + half_step)
    gain.set_xticks(gain_budgets)
    gain.set_ylim(np.floor(gains.mean_test_ba_gain_pp.min() * 5) / 5 - .02,
                  np.ceil(gains.mean_test_ba_gain_pp.max() * 5) / 5 + .02)
    gain.yaxis.set_major_locator(MultipleLocator(.2))
    gain.grid(color="#e6e8eb", linewidth=.7)
    gain.set_axisbelow(True)
    gain.spines[["top", "right"]].set_visible(False)
    gain.tick_params(axis="x", which="both", labelbottom=False, length=0)
    gain.legend(loc="lower right", ncol=4, facecolor="white", edgecolor="none", fontsize=9,
                bbox_to_anchor=(.992, .055), columnspacing=1.25, handlelength=2.1)

    proportions = curves.pivot(index="method", columns="budget_evaluations",
                              values="cumulative_selected_pct").loc[list(methods), budget_grid]
    values = proportions.to_numpy()
    extent = (budgets[0] - half_step, budgets[-1] + half_step, len(methods) - .5, -.5)
    image = heatmap.imshow(values, cmap="RdBu", vmin=0, vmax=100, extent=extent,
                           aspect="auto", interpolation="none")
    title = "(b) Runs already selecting the final subset (%)"
    heatmap.set_title(title, fontweight="bold", pad=10)
    heatmap.set_xlabel("Share of the 10,000-evaluation budget (%)")
    heatmap.set_xticks(budgets, [f"{budget:.0f}" for budget in budgets])
    heatmap.set_yticks(range(len(methods)), [style[0] for style in methods.values()])
    heatmap.set_xticks(np.arange(extent[0], extent[1] + 1, 2 * half_step), minor=True)
    heatmap.set_yticks(np.arange(-.5, len(methods)), minor=True)
    heatmap.grid(which="minor", color="white", linewidth=.7)
    heatmap.tick_params(which="both", length=0)
    for spine in heatmap.spines.values():
        spine.set_visible(False)
    rgb = image.cmap(image.norm(values))[..., :3]
    linear_rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = linear_rgb @ [.2126, .7152, .0722]
    for (row, column), value in np.ndenumerate(values):
        heatmap.text(budgets[column], row, f"{value:.1f}", va="center", ha="center",
                     fontsize=7.4,
                     color="white" if luminance[row, column] < .179 else "black")
    scale = heatmap.inset_axes([1.028, 0, .026, 1])
    colorbar = fig.colorbar(image, cax=scale, ticks=np.arange(0, 101, 25))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=9, length=3)
    return fig


def draw_tradeoffs(summary: pd.DataFrame) -> plt.Figure:
    figure, (time_ax, features_ax) = plt.subplots(1, 2, sharey=True, figsize=(13.2, 6.1))
    figure.subplots_adjust(left=.085, right=.985, bottom=.25, top=.93, wspace=.12)
    time_metric = "mean_selection_seconds"
    # A linear segment around zero keeps the full-feature reference at its recorded time.
    time_ax.set_xscale("symlog", linthresh=.1, linscale=.8)
    time_ax.set_xlim(-.055, 2_500)
    time_ax.xaxis.set_major_locator(FixedLocator([0, .1, 1, 10, 100, 1_000]))
    features_ax.set_xlim(33, 106)
    features_ax.set_xticks(range(40, 101, 10))
    time_ax.set_ylim(14.55, 7.7)
    time_ax.set_xlabel("Mean recorded selection time (s)")
    time_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    time_ax.xaxis.set_minor_locator(NullLocator())
    time_ax.set_yticks(range(8, 15))
    time_ax.set_ylabel("Mean Test rank (lower is better)")
    features_ax.set_xlabel("Mean selected features (%)")
    time_ax.set_title("(a) Predictive performance and runtime", fontweight="bold", pad=10)
    features_ax.set_title("(b) Predictive performance and parsimony", fontweight="bold", pad=10)
    for ax, metric in ((time_ax, time_metric),
                       (features_ax, "mean_selected_feature_percent")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e0e5eb", linewidth=.7)
        for family, (color, _) in FAMILIES.items():
            subset = summary.loc[summary.family.eq(family) & (summary.index != TIDE)]
            ax.scatter(subset[metric], subset.mean_test_rank, color=color, s=36,
                       edgecolor="white", linewidth=.65, label=family, zorder=3)
        tide = summary.loc[TIDE]
        ax.scatter(tide[metric], tide.mean_test_rank, marker="D", s=85,
                   color=FAMILIES[tide.family][0], edgecolor="#262028", linewidth=1,
                   label="TiDE", zorder=5)
        coords = {method: (row[metric], row.mean_test_rank) for method, row in summary.iterrows()}
        plot_labels(ax, summary, coords)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=8, color=color, label=family)
        for family, (color, _) in FAMILIES.items()
    ]
    handles.append(Line2D([], [], linestyle="none", marker="D", markersize=8,
                          color=FAMILIES[summary.loc[TIDE, "family"]][0],
                          markeredgecolor="#262028", label="TiDE (DE family)"))
    legend = figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .027),
                           title="Method families", ncol=4, frameon=True, facecolor="white",
                           edgecolor="#e0e5eb", handletextpad=.5, columnspacing=1.7,
                           fontsize=10.5, title_fontsize=10.5, borderpad=.65)
    legend.get_title().set_fontweight("bold")
    return figure


def draw_ablations(ba: pd.DataFrame, rank: pd.DataFrame, curves: pd.DataFrame,
                   cv_ranks: pd.DataFrame, tradeoffs: pd.DataFrame) -> plt.Figure:
    methods, budgets = ABLATION_METHODS, CHECKPOINTS
    fig, panels = plt.subplots(3, 2, figsize=(11.6, 11.0))
    axes = panels.ravel()
    ticks = [budgets[0], *(value for value in budgets if value >= budgets[0] + 1_000 and value % 1_000 == 0)]
    for index, (axis, data, title, xlabel) in enumerate(zip(
        axes, (ba, rank), ("(a) Predictive performance", "(b) Relative performance"),
        ("Test BA difference (TiDE − variant, pp)", "Test rank difference (variant − TiDE)"),
    )):
        axis.axvline(0, color="#68727c", linestyle="--", linewidth=1)
        for row_idx, row in enumerate(data.itertuples(index=False)):
            color = methods[row.method][1]
            axis.errorbar(row.delta, row_idx,
                          xerr=[[row.delta - row.ci_low], [row.ci_high - row.delta]],
                          fmt="o", markersize=5, elinewidth=1.5, capsize=3, color=color)
        axis.set_yticks(range(len(data)), data.label if index == 0 else [])
        axis.set_ylim(len(data) - .55, -.55)
        axis.set_xlabel(xlabel)
        axis.set_title(title, fontsize=12, fontweight="bold", pad=10)
        axis.grid(axis="x", color="#e0e5eb", linewidth=.7)
    for axis, data, title, ylabel in (
        (axes[2], curves, "(c) Train-CV balanced accuracy", "Mean archived best Train-CV BA (%)"),
        (axes[3], cv_ranks, "(d) Train-CV rank", "Mean Train-CV rank (lower is better)"),
    ):
        for method in [*(method for method in methods if method != TIDE), TIDE]:
            label, color = methods[method]
            axis.plot(budgets, data[method], color=color, label=label,
                      linewidth=2.6 if method == TIDE else 1.45,
                      marker="D" if method == TIDE else None, markersize=4,
                      zorder=5 if method == TIDE else 2)
        axis.set_xticks(ticks, [f"{value / 1000:g}k" for value in ticks])
        axis.set_xlabel("Distinct subset evaluations")
        axis.set_ylabel(ylabel)
        axis.set_title(title, fontsize=12, fontweight="bold", pad=10)
        axis.grid(axis="y", color="#e0e5eb", linewidth=.7)
    axes[3].invert_yaxis()

    best_rank = tradeoffs.overall_mean_test_rank.min()
    worst_rank = tradeoffs.overall_mean_test_rank.max()
    rank_pad = max(0.1, 0.18 * (worst_rank - best_rank))
    for axis, metric, title, xlabel in (
        (axes[4], "mean_recorded_task_seconds", "(e) Predictive performance and runtime",
         "Mean recorded selection time (s)"),
        (axes[5], "mean_selected_features_pct", "(f) Predictive performance and parsimony",
         "Mean selected features (%)"),
    ):
        for method, (label, color) in methods.items():
            row = tradeoffs.loc[method]
            is_tide = method == TIDE
            x, y = row[metric], row.overall_mean_test_rank
            axis.scatter(x, y, color=color, label=label, s=78 if is_tide else 48,
                         marker="D" if is_tide else "o", edgecolor="white", linewidth=.8,
                         zorder=5 if is_tide else 3)
            label_on_left = method in ("tide_gamma0_anova_only", "tide_gamma0_no_entropy_restart")
            label_on_left |= axis is axes[5] and method == "tide_gamma0_no_anchors"
            offset = (-7, 0) if label_on_left else (8, 0)
            if axis is axes[4] and method == "tide_gamma0_uniform_crossover" and len(methods) == 8:
                offset = (8, 8)
            axis.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                          ha="right" if label_on_left else "left", va="center",
                          fontweight="bold" if is_tide else "normal",
                          color=color if is_tide else "#242a31", fontsize=9, zorder=6)
        axis.set_ylim(worst_rank + rank_pad, best_rank - rank_pad)
        axis.set_xlabel(xlabel)
        axis.set_title(title, fontsize=12, fontweight="bold", pad=10)
        axis.grid(color="#e0e5eb", linewidth=.7)
        axis.margins(x=.16)
    axes[4].set_ylabel("Mean Test rank (lower is better)")
    axes[5].tick_params(labelleft=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    handles, labels = axes[4].get_legend_handles_labels()
    fig.legend(handles, labels,
               ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(.5, .012))
    fig.subplots_adjust(left=.125, right=.985, bottom=.12, top=.95, wspace=.24, hspace=.46)
    return fig



def ablation_panels(analysis):
    archive = ARCHIVE / "ablations"
    paired = pd.read_csv(archive / "pairwise.csv")
    ba = paired.rename(columns={"delta_ba_pp":"delta", "ba_ci_low_pp":"ci_low", "ba_ci_high_pp":"ci_high"})
    rank = paired.rename(columns={"delta_rank":"delta", "rank_ci_low":"ci_low", "rank_ci_high":"ci_high"})
    tasks = pd.read_csv(archive / "task_results.csv")
    leaderboard = pd.read_csv(archive / "summary-overall.csv").set_index("method")
    tradeoffs = tasks.groupby("method").agg(
        mean_recorded_task_seconds=("search_seconds", "mean"),
        mean_selected_features_pct=("selected_pct", "mean"),
    ).assign(overall_mean_test_rank=leaderboard.mean_test_rank)
    summary = pd.read_csv(analysis / "ablations" / "train_cv_convergence_summary.csv")
    overall = summary[summary.scope.eq("Overall")]
    curves = 100 * overall.pivot(index="evaluation_budget", columns="method", values="mean_train_cv_ba")
    cv_ranks = overall.pivot(index="evaluation_budget", columns="method", values="mean_train_cv_rank")
    return draw_ablations(ba, rank, curves, cv_ranks, tradeoffs)


def save(figure, output, stem, **kwargs):
    for extension in ("pdf", "png", "svg"):
        figure.savefig(output / f"{stem}.{extension}", dpi=300, bbox_inches="tight", **kwargs)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=ANALYSIS)
    parser.add_argument("--output", type=Path, default=RUNS / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.analysis

    main_archive = ARCHIVE / "main"
    heatmap = rank_heatmap_table(
        pd.read_csv(main_archive / "ranking-overall.csv"),
        pd.read_csv(main_archive / "ranking-by-learner.csv"),
    )
    save(draw_rank_heatmap(heatmap), args.output, "figure-2", facecolor="white")
    search = pd.read_csv(source / "search" / "train_cv_convergence_summary.csv")
    save(draw_search(search), args.output, "figure-3", facecolor="white")
    budget = pd.read_csv(source / "budget" / "budget_gain_summary.csv")
    save(draw_budget(budget), args.output, "figure-4", facecolor="white")
    tradeoffs = pd.read_csv(source / "tradeoffs" / "method_summary.csv").set_index("method")
    with plt.rc_context({"font.size":9.5, "axes.titlesize":12, "axes.labelsize":10,
                         "xtick.labelsize":8.5, "ytick.labelsize":8.5, "legend.fontsize":8.5}):
        save(draw_tradeoffs(tradeoffs), args.output, "figure-5", facecolor="white", pad_inches=.18)
    save(ablation_panels(source), args.output, "figure-6")
    print(f"Figures 2–6 written to {args.output}")


if __name__ == "__main__":
    main()

"""Format the revised statistical results for the manuscript."""

from pathlib import Path


TEMPLATES = Path(__file__).with_name("latex")


def table_row(*columns):
    return " & ".join(columns) + r" \\"


def signed(value, decimals):
    return "$" + f"{value:+.{decimals}f}" + "$"


def interval(low, high, decimals):
    return rf"$[{low:+.{decimals}f},\,{high:+.{decimals}f}]$"


def p_value(value, bold=False):
    if value < 0.001:
        return r"$\mathbf{<0.001}$" if bold else "$<0.001$"
    label = f"{value:.3f}"
    return rf"\textbf{{{label}}}" if bold and value < 0.05 else label


def benchmark_rows(tasks, ranking, *, ablation):
    times = tasks.groupby("method").search_seconds.mean()
    return [
        table_row(
            "TiDE (full)" if ablation and row.method_label == "TiDE" else row.method_label,
            f"{row.mean_test_ba_pct:.2f}", f"{row.mean_test_rank:.2f}",
            f"{row.mean_selected_pct:.2f}", f"{times[row.method]:.2f}",
        )
        for row in ranking.itertuples(index=False)
    ]


def paired_rows(paired, *, decimals):
    return [
        table_row(
            row.method_label, signed(row.delta_ba_pp, decimals),
            interval(row.ba_ci_low_pp, row.ba_ci_high_pp, decimals),
            p_value(row.p_ba_holm, bold=True), signed(row.delta_rank, 2),
            interval(row.rank_ci_low, row.rank_ci_high, 2), p_value(row.p_rank_holm, bold=True),
            f"{row.wins}/{row.ties}/{row.losses}",
        )
        for row in paired.itertuples(index=False)
    ]


def regression_rows(frame, *, contrasts):
    labels = {
        "log2(n)": r"$\log_2(n_d)$", "log2(p)": r"$\log_2(p_d)$",
        "Imbalance": "Class imbalance $I_d$",
    }
    rows = []
    for row in frame.itertuples(index=False):
        if contrasts:
            label = row.contrast.replace(" minus ", " $-$ ")
            adjusted_p = [p_value(row.p_holm)]
        else:
            label = labels.get(row.term, row.term.removeprefix("Learner: "))
            adjusted_p = []
        rows.append(table_row(
            label, signed(row.estimate_ba, 3), f"{row.robust_se:.3f}",
            interval(row.ci95_low, row.ci95_high, 3), p_value(row.p_value), *adjusted_p,
        ))
    return rows


def write_latex(output, main_tasks, ablation_tasks, tables, model):
    output.mkdir(parents=True, exist_ok=True)

    def render(stem, **replacements):
        name = f"{stem}.tex"
        source = (TEMPLATES / name).read_text(encoding="utf-8")
        for marker, value in replacements.items():
            source = source.replace(f"@{marker}@", value)
        (output / name).write_text(source, encoding="utf-8")

    render("appendix-main-benchmark-summary", ROWS="\n".join(
        benchmark_rows(main_tasks, tables["main/ranking-overall.csv"], ablation=False),
    ))
    render("appendix-tide-ablation-summary", ROWS="\n".join(
        benchmark_rows(ablation_tasks, tables["ablations/summary-overall.csv"], ablation=True),
    ))
    render("tide-statistical-comparison", ROWS="\n\n".join(
        paired_rows(tables["main/pairwise.csv"], decimals=2),
    ))
    render("tide-ablation-statistical-comparison", ROWS="\n\n".join(
        paired_rows(tables["ablations/pairwise.csv"].rename(columns={"label": "method_label"}), decimals=3),
    ))
    p = model["global_learner_p"]
    render(
        "tide-exploratory-regression-appendix",
        WALD_F=f"{model['global_learner_F']:.2f}", WALD_P="p<0.001" if p < 0.001 else f"p={p:.3f}",
        COEFFICIENTS="\n".join(regression_rows(tables["main/learner-regression.csv"], contrasts=False)),
        CONTRASTS="\n".join(regression_rows(tables["main/learner-contrasts.csv"], contrasts=True)),
    )

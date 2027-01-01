import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qt import NavigationToolbar2QT

from shiboken6 import isValid

from visuals.analysis.uncertainty import GROUPS, STATES, participant_state_values

COHORT_METRICS = (
    ("cov", "Robust CoV (IQR / median)"),
    ("skew", "Bowley-Galton Skewness"),
    ("mag", "Acceleration Magnitude"),
    ("vel", "Estimated Velocity"),
)
COHORT_COLORS = {"HR": "#d95f02", "LR": "#1b9e77"}
COHORT_NAMES = {"HR": "High Risk", "LR": "Low Risk"}
STATE_LABELS = ("Wake", "Sleep")
STATE_COLORS = ("#327fbd", "#8a4c98")
METRIC_AXIS_LABELS = {
    "cov": "CoV (unitless)",
    "skew": "Skewness (unitless)",
    "mag": "Acceleration magnitude\n(source units)",
    "vel": "Estimated velocity\n(source acceleration units × s)",
}


class PlotCanvas(FigureCanvasQTAgg):
    def _draw_idle(self):
        # Matplotlib's queued redraw can outlive a window deleted by Qt.
        if isValid(self):
            super()._draw_idle()


def _plot_points_and_mean(ax, position, values, mean, sem, color, rng, label=None):
    if len(values):
        jitter = rng.uniform(-0.04, 0.04, size=len(values))
        ax.scatter(position + jitter, values, color=color, alpha=0.45, s=24, zorder=2)
    if np.isfinite(mean):
        ax.errorbar(
            position, mean, yerr=sem if np.isfinite(sem) else None, fmt="o",
            color=color, markersize=7, capsize=4, linewidth=1.8, label=label, zorder=3,
        )


def plot_group_means(figure, results_df, summaries, comparisons):
    if results_df is None or summaries is None or comparisons is None:
        return
    offsets = {"HR": -0.15, "LR": 0.15}
    rng = np.random.default_rng(0)

    summary_lookup = summaries.set_index(["metric_state", "group"])
    comp_lookup = comparisons.set_index("metric_state")
    results_df = results_df.reindex(columns=["group", *comp_lookup.index])

    axes = figure.subplots(2, 2)
    for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
        for state_idx, state in enumerate(STATES):
            col = f"{prefix}_{state.lower()}"
            for group in GROUPS:
                x_pos = state_idx + offsets[group]
                vals = (
                    results_df.loc[results_df["group"].eq(group), col]
                    .dropna()
                    .to_numpy(dtype=float)
                )
                vals = vals[np.isfinite(vals)]
                row = summary_lookup.loc[(col, group)]
                _plot_points_and_mean(
                    ax, x_pos, vals, row["mean"], row["sem"], COHORT_COLORS[group],
                    rng, label=group if state_idx == 0 else None,
                )

            comp = comp_lookup.loc[col]
            if comp["status"] == "ok":
                p_txt = f"p={comp['p_value']:.3g}"
                bf_txt = (
                    f"BF10={comp['bf10_pooled']:.2g}"
                    if np.isfinite(comp["bf10_pooled"])
                    else "BF10=n/a"
                )
                ax.text(
                    state_idx,
                    0.97,
                    f"{p_txt}\n{bf_txt}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "fc": "white",
                        "alpha": 0.75,
                    },
                )

        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(STATES)))
        ax.set_xticklabels(STATES)
        ax.set_xlim(-0.5, len(STATES) - 0.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.margins(y=0.22)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper right", frameon=True)


def plot_within_group(figures, results_df, within_group):
    """Plot paired Wake and Sleep values with a common y scale per measure."""
    lookup = within_group.set_index(["group", "metric"])
    for group in GROUPS:
        figure = figures[group]
        figure.clear()
        figure.set_layout_engine("constrained")
        figure.suptitle(f"{COHORT_NAMES[group]} — Wake vs. Sleep", fontsize=14)
        axes = figure.subplots(2, 2)
        rng = np.random.default_rng(0)

        for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
            paired = participant_state_values(results_df, group, prefix).dropna()
            row = lookup.loc[(group, prefix)]

            for position, (column, label, color) in enumerate(
                zip(paired.columns, STATE_LABELS, STATE_COLORS)
            ):
                state = label.lower()
                _plot_points_and_mean(
                    ax, position, paired[column].to_numpy(), row[f"{state}_mean"],
                    row[f"{state}_sem"], color, rng,
                )

            p_value, bf = row["p_value"], row["bf10_paired"]
            p_text = f"{p_value:.3g}" if np.isfinite(p_value) else "n/a"
            bf_text = f"{bf:.2g}" if np.isfinite(bf) else "n/a"
            n_pairs = int(row["n_pairs"])
            if row["status"] == "zero_variance_differences":
                sample_text = f"n={n_pairs}, constant differences"
            else:
                sample_text = f"n={n_pairs} paired"
            ax.set_title(
                f"{title}\nPaired p={p_text}   BF10={bf_text}   {sample_text}", fontsize=10,
            )
            if not n_pairs:
                ax.text(0.5, 0.5, "No complete pairs", ha="center", transform=ax.transAxes)

            ax.set_xticks(range(len(STATE_LABELS)), STATE_LABELS)
            ax.set_xlim(-0.5, len(STATE_LABELS) - 0.5)
            ax.set_ylabel(METRIC_AXIS_LABELS[prefix])
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.margins(y=0.15)

    for matching_axes in zip(*(figures[group].axes for group in GROUPS)):
        limits = [ax.get_ylim() for ax in matching_axes if ax.has_data()]
        if limits:
            bottom, top = zip(*limits)
            for ax in matching_axes:
                ax.set_ylim(min(bottom), max(top))


def plot_correlations(figure, results_df, correlations):
    if results_df is None or correlations is None:
        return
    corr_lookup = correlations.set_index(["group", "metric"])

    axes = figure.subplots(2, 2)
    for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
        awake_col = f"{prefix}_awake"
        sleep_col = f"{prefix}_sleep"
        for group in GROUPS:
            paired = participant_state_values(results_df, group, prefix).dropna()
            c_row = corr_lookup.loc[(group, prefix)]
            rho = c_row["spearman_rho"]
            p_val = c_row["p_value"]
            stat_txt = (
                f"ρ={rho:.2f}, p={p_val:.3g}"
                if np.isfinite(rho)
                else "insufficient pairs"
            )
            label = f"{group} (n={int(c_row['n_pairs'])}, {stat_txt})"
            ax.scatter(
                paired[awake_col],
                paired[sleep_col],
                color=COHORT_COLORS[group],
                alpha=0.8,
                s=36,
                label=label,
            )

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Awake")
        ax.set_ylabel("Sleep")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

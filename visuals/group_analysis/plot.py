import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qt import NavigationToolbar2QT

from shiboken6 import isValid

from visuals.analysis.uncertainty import GROUPS, STATES, mean_confidence_interval

COHORT_METRICS = (
    ("cov", "Robust CoV (IQR / median)"),
    ("skew", "Bowley-Galton Skewness"),
    ("mag", "Acceleration Magnitude"),
    ("vel", "Estimated Velocity"),
)

class PlotCanvas(FigureCanvasQTAgg):
    def _draw_idle(self):
        # Matplotlib's queued redraw can outlive a window deleted by Qt.
        if isValid(self):
            super()._draw_idle()


def plot_group_means(figure, results_df, summaries, comparisons):
    if results_df is None or summaries is None or comparisons is None:
        return
    colors = {"HR": "#d95f02", "LR": "#1b9e77"}
    offsets = {"HR": -0.15, "LR": 0.15}
    rng = np.random.default_rng(0)

    summary_lookup = summaries.set_index(["metric_state", "group"])
    comp_lookup = comparisons.set_index("metric_state")

    axes = figure.subplots(2, 2)
    for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
        for state_idx, state in enumerate(STATES):
            col = f"{prefix}_{state.lower()}"
            for group in GROUPS:
                x_pos = state_idx + offsets[group]
                vals = (
                    results_df.loc[results_df["group"].eq(group), col]
                    .dropna()
                    .to_numpy()
                )
                if len(vals):
                    jitter = rng.uniform(-0.04, 0.04, size=len(vals))
                    ax.scatter(
                        x_pos + jitter,
                        vals,
                        color=colors[group],
                        alpha=0.45,
                        s=24,
                        zorder=2,
                    )

                row = summary_lookup.loc[(col, group)]
                mean = row["mean"]
                if np.isfinite(mean):
                    yerr = row["sem"] if np.isfinite(row["sem"]) else 0.0
                    ax.errorbar(
                        x_pos,
                        mean,
                        yerr=yerr,
                        fmt="o",
                        color=colors[group],
                        markersize=7,
                        capsize=4,
                        linewidth=1.8,
                        label=group if state_idx == 0 else None,
                        zorder=3,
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


def plot_within_group(figure, results_df, within_group):
    if results_df is None or within_group is None:
        return
    colors = {"HR": "#d95f02", "LR": "#1b9e77"}
    lookup = within_group.set_index(["group", "metric"])
    axes = figure.subplots(2, 2)

    for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
        columns = [f"{prefix}_{state.lower()}" for state in STATES]

        for group_idx, group in enumerate(GROUPS):
            # Match the complete patient pairs used by the paired test.
            paired = results_df.loc[
                results_df["group"].eq(group), columns
            ].dropna()

            positions = np.array([0, 1]) + group_idx * 3
            color = colors[group]

            # Connect each patient's Awake and Sleep measurements.
            for values in paired.to_numpy():
                ax.plot(
                    positions,
                    values,
                    color=color,
                    alpha=0.18,
                    linewidth=0.8,
                )

            centers, margins = mean_confidence_interval(paired.to_numpy(dtype=float))
            for state_idx, column in enumerate(columns):
                values = paired[column]
                if values.empty:
                    continue

                x_pos = positions[state_idx]
                ax.scatter(
                    np.full(len(values), x_pos),
                    values,
                    color=color,
                    alpha=0.45,
                    s=24,
                    zorder=2,
                )

                margin = float(margins[state_idx]) if len(values) >= 2 else None

                ax.errorbar(
                    x_pos,
                    centers[state_idx],
                    yerr=margin,
                    fmt="o",
                    color=color,
                    markersize=7,
                    capsize=4,
                    linewidth=1.8,
                    zorder=3,
                )

            row = lookup.loc[(group, prefix)]

            if row["status"] == "ok":
                bf = row["bf10_paired"]
                bf_text = f"BF10={bf:.2g}" if np.isfinite(bf) else "BF10=n/a"
                stats_text = f"paired p={row['p_value']:.3g}\n{bf_text}"
            elif row["status"] == "zero_variance_differences":
                stats_text = "constant differences\npaired test undefined"
            else:
                stats_text = "insufficient pairs"

            ax.text(
                positions.mean(),
                0.97,
                f"{group} (n={int(row['n_pairs'])})\n{stats_text}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "fc": "white",
                    "alpha": 0.8,
                },
            )

        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1, 3, 4])
        ax.set_xticklabels(
            [f"{group}\n{state}" for group in GROUPS for state in STATES]
        )
        ax.set_xlim(-0.5, 4.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.margins(y=0.3)


def plot_correlations(figure, results_df, correlations):
    if results_df is None or correlations is None:
        return
    colors = {"HR": "#d95f02", "LR": "#1b9e77"}
    corr_lookup = correlations.set_index(["group", "metric"])

    axes = figure.subplots(2, 2)
    for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
        awake_col = f"{prefix}_awake"
        sleep_col = f"{prefix}_sleep"
        for group in GROUPS:
            paired = results_df.loc[
                results_df["group"].eq(group), [awake_col, sleep_col]
            ].dropna()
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
                color=colors[group],
                alpha=0.8,
                s=36,
                label=label,
            )

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Awake")
        ax.set_ylabel("Sleep")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

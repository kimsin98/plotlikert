"""
Likert scale stacked bar chart plotting.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Sequence


def plot_likert(
    data: pd.DataFrame,
    conditions: Sequence[str],
    rating_col: str = "rating",
    levels: Sequence | None = None,
    colors: Sequence | None = None,
    legend_labels: tuple[str, str] = ("low", "high"),
    bar_height: float = 0.2,
    show_percentages: bool = True,
    figsize: tuple[float, float] = (10, 8),
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a hierarchical diverging bars plot for Likert scale rating data.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format DataFrame with one rating per row.
    conditions : Sequence[str]
        Column names defining the grouping hierarchy (outer to inner).
    rating_col : str
        Column name containing the Likert ratings.
    levels : Sequence, optional
        The rating levels in order (e.g., [1, 2, 3, 4, 5]).
        If None, derived from data as integers in [min, max] inclusive.
    colors : Sequence, optional
        Color palette for the bars. If None, uses seaborn coolwarm.
    legend_labels : tuple[str, str]
        Labels for the left (low) and right (high) extremes in the legend.
    bar_height : float
        Vertical thickness of each bar.
    show_percentages : bool
        Whether to show percentage labels on bars.
    figsize : tuple[float, float]
        Figure size (width, height).
    ax : plt.Axes, optional
        Existing axes to plot on. If None, creates new figure.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    # Derive levels from data if not provided
    if levels is None:
        levels = list(range(int(data[rating_col].min()), int(data[rating_col].max()) + 1))
    else:
        levels = list(levels)
    n_levels = len(levels)

    if colors is None:
        colors = sns.color_palette("coolwarm", n_levels)
    colors = list(colors)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Parse hierarchy
    outer_col = conditions[0]  # y-axis categories
    inner_cols = list(conditions[1:]) if len(conditions) > 1 else []

    outer_categories = data[outer_col].unique()
    n_outer = len(outer_categories)

    # Count ratings for each group
    group_cols = list(conditions)
    counts = (
        data.groupby(group_cols)[rating_col]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=levels, fill_value=0)
    )

    # Calculate the center level (index-based)
    mid_idx = n_levels // 2
    mid_level = levels[mid_idx]
    left_levels = levels[:mid_idx]
    right_levels = levels[mid_idx + 1:]

    # Determine inner groupings
    if inner_cols:
        inner_groups = counts.index.droplevel(0).unique()
        n_inner = len(inner_groups)
    else:
        inner_groups = [None]
        n_inner = 1

    # Track y positions and labels
    y_positions = []
    y_labels = []

    # Find maximum offset for x-axis centering and rightmost bar end
    max_left_sum = 0
    max_right_sum = 0
    for outer_cat in outer_categories:
        if inner_cols:
            for inner_val in inner_groups:
                try:
                    row = counts.loc[(outer_cat, *inner_val)
                                     if isinstance(inner_val, tuple)
                                     else (outer_cat, inner_val)]
                    left_sum = row[left_levels].sum() + row[mid_level] * 0.5
                    right_sum = row[right_levels].sum() + row[mid_level] * 0.5
                    max_left_sum = max(max_left_sum, left_sum)
                    max_right_sum = max(max_right_sum, right_sum)
                except KeyError:
                    pass
        else:
            row = counts.loc[outer_cat]
            left_sum = row[left_levels].sum() + row[mid_level] * 0.5
            right_sum = row[right_levels].sum() + row[mid_level] * 0.5
            max_left_sum = max(max_left_sum, left_sum)
            max_right_sum = max(max_right_sum, right_sum)

    # Get sample size for percentage calculation
    if inner_cols:
        sample_sizes = data.groupby(conditions).size()
    else:
        sample_sizes = data.groupby(outer_col).size()

    # Calculate shift for positioning bars within each group
    def calc_shift(n_groups: int, idx: int) -> float:
        return idx * bar_height - (n_groups - 1) * bar_height / 2

    # Calculate N column position
    max_bar_end = max_left_sum + max_right_sum
    n_col_x = max_bar_end + 2

    # Plot bars
    for outer_idx, outer_cat in enumerate(outer_categories):
        y_base = outer_idx
        y_positions.append(y_base)
        y_labels.append(outer_cat)

        for inner_idx, inner_val in enumerate(inner_groups):
            y_shift = calc_shift(n_inner, inner_idx)
            y = y_base + y_shift

            # Get counts for this group
            try:
                if inner_cols:
                    key = ((outer_cat, *inner_val)
                           if isinstance(inner_val, tuple)
                           else (outer_cat, inner_val))
                    row = counts.loc[key]
                    n_responses = sample_sizes.loc[key]
                else:
                    row = counts.loc[outer_cat]
                    n_responses = sample_sizes.loc[outer_cat]
            except KeyError:
                continue

            # Calculate offset to center around midpoint
            left_sum = row[left_levels].sum() + row[mid_level] * 0.5
            x_offset = max_left_sum - left_sum

            # Draw stacked bars
            x_pos = x_offset
            for i, level in enumerate(levels):
                width = row[level]
                if width > 0:
                    ax.barh(
                        y, width, left=x_pos, height=bar_height,
                        color=colors[i], edgecolor="white", linewidth=0.5
                    )
                    # Show percentage label
                    if show_percentages and width > 1:
                        pct = width / n_responses * 100
                        ax.text(
                            x_pos + width / 2, y, f"{pct:.0f}%",
                            ha="center", va="center",
                            fontsize=9, color="white", fontweight="normal"
                        )
                    x_pos += width

            # Add inner group label on left side of bars
            if inner_cols:
                label_text = inner_val if not isinstance(inner_val, tuple) else " / ".join(map(str, inner_val))
                ax.text(
                    -1, y, label_text,
                    ha="right", va="center",
                    fontsize=8, color="grey"
                )

            # Add dotted line from label area to bar start
            ax.plot(
                [0, x_offset], [y, y],
                linestyle=":", color="grey", alpha=0.3, linewidth=1, zorder=0
            )

            # Add N label and dotted line on right
            ax.plot(
                [x_pos, n_col_x - 1], [y, y],
                linestyle=":", color="grey", alpha=0.3, linewidth=1, zorder=0
            )
            ax.text(
                n_col_x, y, str(n_responses),
                ha="center", va="center",
                fontsize=8, color="grey"
            )

    # Add center line
    ax.axvline(max_left_sum, linestyle="-", color="black", alpha=0.5, linewidth=1, zorder=0)

    # Set axis limits
    x_max = n_col_x + 3
    x_min = -5 if inner_cols else 0
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.5, n_outer - 0.5)

    # Set y ticks (hide tick marks, keep labels)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=12)
    ax.tick_params(axis="y", length=0)

    # Hide x ticks but show "Percentage" and "N" labels
    ax.set_xticks([])
    # Add both labels using text
    ax.text(max_left_sum, -0.02, "Percentage", fontsize=12, ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(n_col_x, -0.02, "N", fontsize=12, ha="center", va="top", transform=ax.get_xaxis_transform())

    # Style
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    # Apply tight_layout first, then add legend in remaining space
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    # Create legend with extreme labels and color boxes, centered on the center line
    _add_likert_legend(ax, colors, legend_labels, n_levels, max_left_sum)

    return fig, ax


def _add_likert_legend(
    ax: plt.Axes,
    colors: Sequence,
    labels: tuple[str, str],
    n_levels: int,
    center_x: float,
) -> None:
    """Add a single Likert scale legend at the top: minibar with extreme labels."""
    from matplotlib.patches import Rectangle

    fig = ax.figure

    # Convert center_x from data coordinates to figure coordinates
    # Get the axes position in figure coordinates
    ax_bbox = ax.get_position()

    # Get data limits
    x_min, x_max = ax.get_xlim()

    # Calculate where center_x falls in figure coordinates
    x_frac = (center_x - x_min) / (x_max - x_min)
    center_fig_x = ax_bbox.x0 + x_frac * ax_bbox.width

    # Minibar dimensions (narrower)
    bar_width = 0.12
    bar_height = 0.02
    bar_left = center_fig_x - bar_width / 2

    # Create a small axes for the legend minibar
    legend_ax = fig.add_axes([bar_left, 0.93, bar_width, bar_height])

    # Draw colored rectangles for each level
    box_width = 1.0 / n_levels
    for i, color in enumerate(colors):
        rect = Rectangle((i * box_width, 0), box_width, 1, facecolor=color, edgecolor="none")
        legend_ax.add_patch(rect)

    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.axis("off")

    # Add text labels outside the minibar
    legend_ax.text(-0.03, 0.5, labels[0], ha="right", va="center", fontsize=9, transform=legend_ax.transAxes)
    legend_ax.text(1.03, 0.5, labels[1], ha="left", va="center", fontsize=9, transform=legend_ax.transAxes)

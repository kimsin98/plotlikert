"""
Likert scale stacked bar chart plotting.
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns
from typing import Sequence, cast


def plot_divergingbars(
    data: pd.DataFrame,
    condition_cols: Sequence[str],
    rating_col: str,
    levels: Sequence | None = None,
    colors: Sequence | None = None,
    legend_labels: tuple[str, str] = ("low", "high"),
    bar_height: float = 0.2,
    outer_padding: float = 0.3,
    show_percentages: bool = True,
    figsize: tuple[float, float] = (10, 8),
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """
    Create a hierarchical diverging bars plot for Likert scale rating data.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format DataFrame with one rating per row.
    condition_cols : Sequence[str]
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
    outer_padding : float
        Vertical padding between outer category groups.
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
        levels = list(
            range(int(data[rating_col].min()), int(data[rating_col].max()) + 1)
        )
    else:
        levels = list(levels)
    n_levels = len(levels)

    if colors is None:
        colors = sns.color_palette("coolwarm", n_levels)
    colors = list(colors)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = cast(Figure, ax.get_figure())  # Not tested for subfigures

    # Parse hierarchy
    outer_col = condition_cols[0]  # y-axis categories
    inner_cols = list(condition_cols[1:]) if len(condition_cols) > 1 else []

    outer_categories = data[outer_col].unique()
    n_outer = len(outer_categories)

    # Count ratings for each group
    group_cols = list(condition_cols)
    counts = (
        data.groupby(group_cols, observed=False)[rating_col]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=levels, fill_value=0)
    )

    # Calculate the center level (index-based)
    mid_idx = n_levels // 2
    mid_level = levels[mid_idx]
    left_levels = levels[:mid_idx]
    right_levels = levels[mid_idx + 1 :]

    # Determine inner groupings
    if inner_cols:
        inner_groups = counts.index.droplevel(0).unique()
    else:
        inner_groups = [None]

    # Calculate vertical spacing between outer categories
    y_spacing = len(inner_groups) * bar_height + outer_padding

    def make_key(outer, inner):
        """Build index key for counts/sample_sizes lookup."""
        if inner is None:
            return outer
        elif isinstance(inner, tuple):
            return (outer, *inner)
        else:
            return (outer, inner)

    # Track y positions and labels
    y_positions = []
    y_labels = []

    # Find maximum offset for x-axis centering and rightmost bar end
    max_left_sum = 0
    max_right_sum = 0
    for outer_cat in outer_categories:
        for inner_val in inner_groups:
            row = cast(pd.Series, counts.loc[make_key(outer_cat, inner_val)])
            left_sum = row[left_levels].sum() + row[mid_level] * 0.5
            right_sum = row[right_levels].sum() + row[mid_level] * 0.5
            max_left_sum = max(max_left_sum, left_sum)
            max_right_sum = max(max_right_sum, right_sum)

    # Get sample size for percentage calculation
    sample_sizes = data.groupby(
        list(condition_cols) if inner_cols else [outer_col], observed=False
    ).size()

    # Calculate shift for positioning bars within each group
    def calc_shift(n_groups: int, idx: int) -> float:
        return idx * bar_height - (n_groups - 1) * bar_height / 2

    # Calculate N column position
    max_bar_end = max_left_sum + max_right_sum
    n_col_x = max_bar_end + 2

    # Collect text objects for measuring width later
    inner_label_texts: list = []
    pct_label_texts: list = []  # (text_obj, bar_left, bar_right)

    # Plot bars
    for outer_idx, outer_cat in enumerate(outer_categories):
        y_base = outer_idx * y_spacing
        y_positions.append(y_base)
        y_labels.append(outer_cat)

        for inner_idx, inner_val in enumerate(inner_groups):
            y_shift = calc_shift(len(inner_groups), inner_idx)
            y = y_base + y_shift

            # Get counts for this group
            key = make_key(outer_cat, inner_val)
            row: pd.Series = cast(pd.Series, counts.loc[key])
            n_responses: int = sample_sizes.loc[key]

            # Calculate offset to center around midpoint
            left_sum = row[left_levels].sum() + row[mid_level] * 0.5
            x_offset = max_left_sum - left_sum

            # Draw stacked bars
            x_pos = x_offset
            for i, level in enumerate(levels):
                width = row[level]
                if width > 0:
                    ax.barh(
                        y,
                        width,
                        left=x_pos,
                        height=bar_height,
                        color=colors[i],
                        edgecolor="white",
                        linewidth=0.5,
                    )
                    # Show percentage label (will remove if doesn't fit after draw)
                    if show_percentages:
                        pct = width / n_responses * 100
                        # Use black text on light colors
                        r, g, b = colors[i][:3]
                        text_color = "black" if r + g + b > 1.5 else "white"
                        txt = ax.text(
                            x_pos + width / 2,
                            y,
                            f"{pct:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color=text_color,
                            fontweight="normal",
                        )
                        pct_label_texts.append((txt, x_pos, x_pos + width))
                    x_pos += width

            # Add inner group label on left side of bars
            if inner_cols:
                label_str = (
                    str(inner_val)
                    if not isinstance(inner_val, tuple)
                    else " / ".join(map(str, inner_val))
                )
                txt = ax.text(
                    -1,
                    y,
                    label_str,
                    ha="right",
                    va="center",
                    fontsize=8,
                    color="grey",
                )
                inner_label_texts.append(txt)

            # Add dotted line from label area to bar start
            ax.plot(
                [-1, x_offset],
                [y, y],
                linestyle=":",
                color="grey",
                alpha=0.3,
                linewidth=1,
                zorder=0,
            )

            # Add N label and dotted line on right
            ax.plot(
                [x_pos, n_col_x - 1],
                [y, y],
                linestyle=":",
                color="grey",
                alpha=0.3,
                linewidth=1,
                zorder=0,
            )
            ax.text(
                n_col_x,
                y,
                str(n_responses),
                ha="center",
                va="center",
                fontsize=8,
                color="grey",
            )

    # Add center line
    ax.axvline(
        max_left_sum,
        linestyle="-",
        color="black",
        alpha=0.5,
        linewidth=1,
        zorder=0,
    )

    # Draw to measure text extents
    fig.canvas.draw()

    # Remove percentage labels that don't fit in their bars
    for txt, bar_left, bar_right in pct_label_texts:
        bbox = txt.get_window_extent()
        # Convert text bounds to data coordinates
        txt_left, txt_right = ax.transData.inverted().transform(
            [[bbox.x0, 0], [bbox.x1, 0]]
        )[:, 0]
        if txt_left < bar_left or txt_right > bar_right:
            txt.remove()

    # Calculate x_min based on inner label widths
    if inner_label_texts:
        min_x_data = min(
            ax.transData.inverted().transform(t.get_window_extent())[0, 0]
            for t in inner_label_texts
        )
        x_min = min_x_data - 1  # margin
    else:
        x_min = -1

    # Set axis limits
    x_max = n_col_x + 3
    ax.set_xlim(x_min, x_max)
    y_max = (n_outer - 1) * y_spacing + y_spacing / 2
    ax.set_ylim(-y_spacing / 2, y_max)
    ax.invert_yaxis()

    # Set y ticks (hide tick marks, keep labels)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=12)
    ax.tick_params(axis="y", length=0)

    # Hide x ticks but show "Percentage" and "N" labels at top
    ax.set_xticks([])
    ax.xaxis.tick_top()
    ax.text(
        max_left_sum,
        1.01,
        "Percentage",
        fontsize=12,
        ha="center",
        va="bottom",
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        n_col_x,
        1.01,
        "N",
        fontsize=12,
        ha="center",
        va="bottom",
        transform=ax.get_xaxis_transform(),
    )

    # Style
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(False)

    # Apply tight_layout first, then add legend in remaining space at bottom
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    # Create legend with extreme labels and color boxes, centered on the center line
    _add_likert_legend(
        ax, colors, legend_labels, n_levels, max_left_sum, outer_padding
    )

    return fig, ax


def _add_likert_legend(
    ax: Axes,
    colors: Sequence,
    labels: tuple[str, str],
    n_levels: int,
    center_x: float,
    outer_padding: float,
) -> None:
    """Add a single Likert scale legend at the bottom: minibar with extreme labels."""
    from matplotlib.patches import Rectangle

    fig = ax.figure

    # Get the axes position in figure coordinates
    ax_bbox = ax.get_position()

    # Get data limits
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    # Calculate where center_x falls in figure coordinates
    x_frac = (center_x - x_min) / (x_max - x_min)
    center_fig_x = ax_bbox.x0 + x_frac * ax_bbox.width

    # Convert outer_padding from data to figure coordinates for vertical spacing
    padding_fig = outer_padding / abs(y_max - y_min) * ax_bbox.height

    # Minibar dimensions
    bar_width = 0.12
    bar_height = 0.02
    bar_left = center_fig_x - bar_width / 2
    bar_bottom = ax_bbox.y0 - padding_fig - bar_height

    # Create a small axes for the legend minibar
    legend_ax = fig.add_axes((bar_left, bar_bottom, bar_width, bar_height))

    # Draw colored rectangles for each level
    box_width = 1.0 / n_levels
    for i, color in enumerate(colors):
        rect = Rectangle(
            (i * box_width, 0), box_width, 1, facecolor=color, edgecolor="none"
        )
        legend_ax.add_patch(rect)

    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.axis("off")

    # Add text labels outside the minibar
    legend_ax.text(
        -0.03,
        0.5,
        labels[0],
        ha="right",
        va="center",
        fontsize=9,
        transform=legend_ax.transAxes,
    )
    legend_ax.text(
        1.03,
        0.5,
        labels[1],
        ha="left",
        va="center",
        fontsize=9,
        transform=legend_ax.transAxes,
    )

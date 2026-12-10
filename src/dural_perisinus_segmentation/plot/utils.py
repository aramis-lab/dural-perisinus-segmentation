from __future__ import annotations

from enum import Enum
from itertools import combinations
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from scipy.stats import bootstrap, pearsonr, ttest_ind, ttest_rel
from seaborn.palettes import _ColorPalette

from ..stat.conf import compute_t_conf
from ..stat.pvalues import pval_to_stars

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

plt.style.use("ggplot")
PALETTE = sns.color_palette("colorblind")

HIGHLIGHTED_EDGE = 1.3
UNHIGHLIGHTED_EDGE = 0.3


def get_mean_and_conf(series: pd.Series, conf_format: str = ".3f") -> str:
    """
    Compute mean and 95% confidence interval (with Student's t distribution) and
    format the results in a string.
    """
    mean = series.mean()
    conf = compute_t_conf(series)
    return f"{mean:.2f} [{conf[0]:{conf_format}}, {conf[1]:{conf_format}}]"


def bland_altman_plots(
    df: pd.DataFrame,
    plots: Sequence[tuple[str, str]],
    quantity: str,
    unit: str,
    hue: Optional[str] = None,
    hue_order: Optional[Sequence[str]] = None,
    highlight_points: Optional[np.ndarray | pd.Series] = None,
    points_legend: Optional[Sequence[str]] = None,
    stats_x_pos: Optional[Sequence[float]] = None,
    titles: Optional[Sequence[str]] = None,
    figsize: Optional[tuple[float, float]] = None,
    grid_spacing: Optional[float] = None,
    sharey: bool = True,
    **kwargs,
) -> tuple[Figure, Axes]:
    """
    Multiple Bland-Altman plots (https://en.wikipedia.org/wiki/Bland%E2%80%93Altman_plot).

    Parameters
    ----------
    df : pd.DataFrame
        The data.
    plots : Sequence[tuple[str, str]]
        The two distributions to compare for each plot.
    quantity : str
        A name for the quantity.
    unit : str
        A unit for the quantity.
    hue : Optional[str], default=None
        To plot points of different color depending on a category.
    hue_order : Optional[Sequence[str]], default=None
        The order the categories.
    highlight_points : Optional[np.ndarray | pd.Series], default=None
        Points to highlight. A series/array of booleans, whose length must be equal
        to the length of ``df``.
    points_legend : Optional[Sequence[str]], default=None
        A sequence of two strings: the legend for the highlighted points and
        and the legend for the others.
    stats_x_pos : Optional[Sequence[float]], default=None
        Position where the mean value and limits of agreements are printed for each plot.
        If ``None``, they are not printed.
    titles : Optional[Sequence[str]], default=None
        A title for each plot.
    figsize : Optional[tuple[float, float]], default=None
        The size of the figure.
    grid_spacing : Optional[float], default=None
        The spacing for the x-axis and y-axis grid lines.
    sharey : bool, default=True
        If all the plots must share the same y axis.

    Returns
    -------
    tuple[Figure, Axes]
    """
    f, ax = plt.subplots(1, len(plots), figsize=figsize, sharey=sharey)

    if not stats_x_pos:
        stats_x_pos = [None] * len(plots)

    for i, ((x, y), title, pos) in enumerate(zip(plots, titles, stats_x_pos)):
        _bland_altman_plot(
            df,
            x,
            y,
            quantity=quantity,
            unit=unit,
            ax=ax[i],
            hue=hue,
            hue_order=hue_order,
            highlight_points=highlight_points,
            points_legend=points_legend,
            stats_x_pos=pos,
            legend=(i == 1),
            y_label=(i == 1),
            title=title,
            grid_spacing=grid_spacing,
            **kwargs,
        )

    return f, ax


def _bland_altman_plot(
    df: pd.DataFrame,
    x: str,
    y: str,
    quantity: str,
    unit: str,
    ax: Optional[Axes] = None,
    hue: Optional[str] = None,
    hue_order: Optional[Sequence[str]] = None,
    highlight_points: Optional[np.ndarray | pd.Series] = None,
    points_legend: Optional[Sequence[str]] = None,
    stats_x_pos: Optional[float] = None,
    legend: bool = True,
    y_label: bool = True,
    title: str = None,
    grid_spacing: Optional[float] = None,
    **kwargs,
) -> None:
    """
    Bland-Altman plot with confidence interval for the mean and limits of agreements
    (CIs computed with bootstrap).
    """
    average = np.mean([df[x], df[y]], axis=0)
    diff = df[y] - df[x]
    dict_ = {"diff": diff, "avg": average}

    if highlight_points is None:
        highlight_points = np.array([True] * len(df))

    has_highlighted = highlight_points.sum() != len(df)

    if hue is not None:
        dict_[hue] = df[hue]

    markersize = 50

    df = pd.DataFrame(dict_)

    bs = bootstrap(
        data=(diff.dropna(),),
        statistic=lambda x: (
            np.mean(x),
            np.mean(x) - 1.96 * np.std(x),
            np.mean(x) + 1.96 * np.std(x),
        ),
        paired=True,
        vectorized=False,
        n_resamples=9999,
        method="percentile",
        confidence_level=0.95,
    )

    mean = bs.bootstrap_distribution[0].mean()
    mean_ci = (
        bs.confidence_interval.low[0],
        bs.confidence_interval.high[0],
    )
    loa_low = bs.bootstrap_distribution[1].mean()
    loa_low_ci = (
        bs.confidence_interval.low[1],
        bs.confidence_interval.high[1],
    )
    loa_high = bs.bootstrap_distribution[2].mean()
    loa_high_ci = (
        bs.confidence_interval.low[2],
        bs.confidence_interval.high[2],
    )

    ax = sns.scatterplot(
        df[highlight_points],
        x="avg",
        y="diff",
        hue=hue,
        hue_order=hue_order,
        ax=ax,
        s=markersize,
        palette=PALETTE,
        edgecolors="black",
        linewidth=HIGHLIGHTED_EDGE if has_highlighted else UNHIGHLIGHTED_EDGE,
        **kwargs,
    )

    if has_highlighted:
        sns.scatterplot(
            df[~highlight_points],
            x="avg",
            y="diff",
            hue=hue,
            hue_order=hue_order,
            ax=ax,
            palette=PALETTE,
            edgecolors="black",
            s=markersize,
            linewidth=UNHIGHLIGHTED_EDGE,
            legend=False,
            **kwargs,
        )

        # Modify the legend to add highlighting
        fig_legend = ax.legend()

        for handle in fig_legend.legend_handles:
            if hasattr(handle, "set_markeredgewidth"):
                handle.set_markeredgewidth(0)
            if hasattr(handle, "set_markeredgecolor"):
                handle.set_markeredgecolor("none")

        handles = fig_legend.legend_handles
        labels = [text.get_text() for text in fig_legend.texts]

        handles.extend(
            [
                Line2D(
                    [],
                    [],
                    marker="o",
                    markersize=np.sqrt(markersize),
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=HIGHLIGHTED_EDGE,
                    linestyle="none",
                ),
                Line2D(
                    [],
                    [],
                    marker="o",
                    markersize=np.sqrt(markersize),
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=UNHIGHLIGHTED_EDGE,
                    linestyle="none",
                ),
            ]
        )

        labels.extend([points_legend[0], points_legend[1]])

        fig_legend.remove()
        fig_legend = ax.legend(handles=handles, labels=labels, title=None)
    else:
        fig_legend = ax.legend(title=None)

    ax.axhline(mean, color=PALETTE[2], linestyle="--")
    ax.axhspan(mean_ci[0], mean_ci[1], color=PALETTE[2], alpha=0.1)
    ax.axhline(loa_low, color=PALETTE[3], linestyle="--")
    ax.axhspan(loa_low_ci[0], loa_low_ci[1], color=PALETTE[3], alpha=0.1)
    ax.axhline(loa_high, color=PALETTE[3], linestyle="--")
    ax.axhspan(loa_high_ci[0], loa_high_ci[1], color=PALETTE[3], alpha=0.1)
    ax.set_xlabel(f"Average {quantity} ({unit})")
    ax.set_ylabel(f"{quantity.capitalize()} difference ({unit})")

    if title:
        ax.set_title(title, fontsize=10)

    if stats_x_pos is not None:
        ax.text(
            x=stats_x_pos, y=mean, s=f"mean: {mean:.2f}", color=PALETTE[2], va="center"
        )
        ax.text(
            x=stats_x_pos,
            y=loa_low,
            s=f"-1.96 SD: {loa_low:.2f}",
            color=PALETTE[3],
            va="center",  # vertically align with the line
        )
        ax.text(
            x=stats_x_pos,
            y=loa_high,
            s=f"+1.96 SD: {loa_high:.2f}",
            color=PALETTE[3],
            va="center",
        )

    if not legend:
        fig_legend.remove()

    if not y_label:
        ax.set_ylabel("")

    if grid_spacing is not None:
        ax.xaxis.set_major_locator(MultipleLocator(grid_spacing))
        ax.yaxis.set_major_locator(MultipleLocator(grid_spacing))


def scatterplots(
    df: pd.DataFrame,
    plots: Sequence[tuple[str, str]],
    hue: Optional[str] = None,
    hue_order: Optional[Sequence[str]] = None,
    min_: Optional[float] = None,
    max_: Optional[float] = None,
    highlight_points: Optional[np.ndarray | pd.Series] = None,
    points_legend: Optional[Sequence[str]] = None,
    print_metrics: bool = True,
    figsize: Optional[tuple[float, float]] = None,
    grid_spacing: Optional[float] = None,
) -> tuple[Figure, Axes]:
    """
    Multiple x-y plot.

    Parameters
    ----------
    df : pd.DataFrame
        The data.
    plots : Sequence[tuple[str, str]]
        The x and the y variables for each plot.
    hue : Optional[str], default=None
        The categories to plot points of different colors.
    hue_order : Optional[Sequence[str]], default=None
        Th order of the. categories.
    min_ : Optional[float], default=None
        The lower value of the x- adn y-axis. If ``None``,
        it will be automatically set.
    max_ : Optional[float], default=None
        The upper value of the x- adn y-axis. If ``None``,
        it will be automatically set.
    highlight_points : Optional[np.ndarray | pd.Series], default=None
        Points to highlight. A series/array of booleans, whose length must be equal
        to the length of ``df``.
    points_legend : Optional[Sequence[str]], default=None
        A sequence of two strings: the legend for the highlighted points and
        and the legend for the others.
    print_metrics : bool, default=True
        Whether to print VER, AVER and Pearson r.
    figsize : Optional[tuple[float, float]], default=None
        The size of the figure.
    grid_spacing : Optional[float], default=None
        Spacing between two grid lines.

    Returns
    -------
    tuple[Figure, Axes]
    """
    f, ax = plt.subplots(1, len(plots), figsize=figsize)
    for i, (x, y) in enumerate(plots):
        _scatterplot(
            df,
            x,
            y,
            hue=hue,
            hue_order=hue_order,
            min_=min_,
            max_=max_,
            highlight_points=highlight_points,
            points_legend=points_legend,
            print_metrics=print_metrics,
            ax=ax[i],
            grid_spacing=grid_spacing,
            legend=(i == 0),
        )

    return f, ax


def _scatterplot(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str] = None,
    hue_order: Optional[Sequence[str]] = None,
    min_: Optional[float] = None,
    max_: Optional[float] = None,
    highlight_points: Optional[np.ndarray | pd.Series] = None,
    points_legend: Optional[Sequence[str]] = None,
    print_metrics: bool = True,
    ax: Optional[Axes] = None,
    grid_spacing: Optional[float] = None,
    legend: bool = True,
) -> Axes:
    """
    A scatter plot with metrics.
    """
    if min_ is None:
        min_ = min(df[x].min(), df[y].min())
    if max_ is None:
        max_ = max(df[x].max(), df[y].max())

    markersize = 75

    if highlight_points is None:
        highlight_points = np.array([True] * len(df))

    has_highlighted = highlight_points.sum() != len(df)

    ax = sns.scatterplot(
        df[highlight_points],
        x=x,
        y=y,
        ax=ax,
        hue=hue,
        hue_order=hue_order,
        s=markersize,
        palette=PALETTE,
        edgecolors="black",
        linewidth=HIGHLIGHTED_EDGE if has_highlighted else UNHIGHLIGHTED_EDGE,
    )
    seaborn_legend = ax.legend()
    ax.set_aspect("equal", adjustable="box")
    ax.plot(
        np.linspace(min_, max_), np.linspace(min_, max_), c=PALETTE[2], linestyle="--"
    )

    if has_highlighted:
        sns.scatterplot(
            df[~highlight_points],
            x=x,
            y=y,
            ax=ax,
            hue=hue,
            hue_order=hue_order,
            s=markersize,
            palette=PALETTE,
            edgecolors="black",
            linewidth=UNHIGHLIGHTED_EDGE,
        )

        # Modify the legend to add highlighting
        for handle in seaborn_legend.legend_handles:
            if hasattr(handle, "set_markeredgewidth"):
                handle.set_markeredgewidth(0)
            if hasattr(handle, "set_markeredgecolor"):
                handle.set_markeredgecolor("none")

        handles = seaborn_legend.legend_handles
        labels = [text.get_text() for text in seaborn_legend.texts]

        handles.extend(
            [
                Line2D(
                    [],
                    [],
                    marker="o",
                    markersize=np.sqrt(markersize),
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=HIGHLIGHTED_EDGE,
                    linestyle="none",
                ),
                Line2D(
                    [],
                    [],
                    marker="o",
                    markersize=np.sqrt(markersize),
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=UNHIGHLIGHTED_EDGE,
                    linestyle="none",
                ),
            ]
        )

        labels.extend([points_legend[0], points_legend[1]])

        seaborn_legend.remove()
        seaborn_legend = ax.legend(handles=handles, labels=labels)

    if grid_spacing is not None:
        ax.xaxis.set_major_locator(MultipleLocator(grid_spacing))
        ax.yaxis.set_major_locator(MultipleLocator(grid_spacing))

    if print_metrics:
        ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color="none",
                    label=r"$\bf{{VER}}$: {}".format(
                        get_ver(df, x, y, conf_format=".2f")[0]
                    ),
                ),
                Line2D(
                    [],
                    [],
                    color="none",
                    label=r"$\bf{{AVER}}$: {}".format(
                        get_aver(df, x, y, conf_format=".2f")[0]
                    ),
                ),
                Line2D(
                    [],
                    [],
                    color="none",
                    label=r"$\bf{{Pearson \ r}}$: {}".format(
                        _get_pearson_str(df, x, y)
                    ),
                ),
            ],
            loc="lower right",
            handlelength=0,
        )
    ax.add_artist(seaborn_legend)

    if not legend:
        seaborn_legend.remove()

    return ax


def get_volume_pvalues(
    df: pd.DataFrame,
    comparisons: Sequence[tuple[tuple[str, str], tuple[str, str]]],
    quantity: str,
    mode: Optional[str | TtestMode] = "independent",
) -> None:
    """
    Compute p-values of t-test comparing AVER and VER distributions.

    Compute also p-values of the individual distributions.

    Parameters
    ----------
    df : pd.DataFrame
        The data.
    comparisons : Sequence[tuple[tuple[str, str], tuple[str, str]]]
        Name of the columns to compare. If [((a, b), (c, d)), ...] is passed,
        VER(a, b) and VER(c, d) will be computed and the resulting distributions
        compared via a t-test. The individual distributions a, b, c, and d will also be compared
        with one another.
    quantity : str
        A name for the quantity (e.g. 'volume').
    mode : Optional[str  |  TtestMode], default=independent
        Type of t-test. "related" or "independent"
    """
    mode = TtestMode(mode)
    print("P-values:")
    for pair1, pair2 in comparisons:
        print("-" * 5)
        print(
            f"VER{pair1} vs VER{pair2}: {mode.get_test()(get_ver(df, pair1[0], pair1[1])[1], get_ver(df, pair2[0], pair2[1])[1])[1]}"
        )
        print(
            f"AVER{pair1} vs AVER{pair2}: {mode.get_test()(get_aver(df, pair1[0], pair1[1])[1], get_aver(df, pair2[0], pair2[1])[1])[1]}"
        )

    print("=" * 5)
    individual_elem = set([x for z in comparisons for y in z for x in y])
    for x, y in combinations(individual_elem, 2):
        print(
            f"{quantity}('{x}') vs {quantity}('{y}'): {mode.get_test()(df[x], df[y])[1]}"
        )


def get_subgroup_pvalues(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> None:
    """
    Compute p-values of t-test comparing a distribution for two groups.

    Parameters
    ----------
    df : pd.DataFrame
        The data.
    group_col : str
        The column containing the group to which each line is associated.
    value_col : str
        The column containing the distribution.
    """
    mode = TtestMode.INDEP
    for (
        group1,
        group2,
    ) in combinations(df[group_col].unique(), 2):
        values_g1 = df[df[group_col] == group1][value_col]
        values_g2 = df[df[group_col] == group2][value_col]
        print(
            f"'{group1}' ({get_mean_and_conf(values_g1)}) vs '{group2}' ({get_mean_and_conf(values_g2)}): {mode.get_test()(values_g1, values_g2)[1]}"
        )


def get_ver(
    df: pd.DataFrame, x: str, y: str, conf_format: str = ".3f"
) -> tuple[str, np.ndarray]:
    """
    Compute VER, confidence interval (95% with Student's t) and format the result.
    """
    ver = 2 * (df[y] - df[x]) / (df[x] + df[y])
    return get_mean_and_conf(ver, conf_format), ver.to_numpy()


def get_aver(
    df: pd.DataFrame, x: str, y: str, conf_format: str = ".3f"
) -> tuple[str, np.ndarray]:
    """
    Compute AVER, confidence interval (95% with Student's t) and format the result.
    """
    aver = 2 * (df[y] - df[x]).abs() / (df[x] + df[y])
    return (
        get_mean_and_conf(aver, conf_format),
        aver.to_numpy(),
    )


def _get_pearson_str(df: pd.DataFrame, x: str, y: str) -> str:
    """
    Compute pearson correlation and format the result.
    """
    df = df[[x, y]].dropna().sort_values("participant_id")
    pearson = pearsonr(df[x], df[y])
    return f"{pearson.statistic:.2f} [{pearson.confidence_interval().low:.2f}, {pearson.confidence_interval().high:.2f}]"


def boxplot(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str] = None,
    order: Optional[Sequence[str]] = None,
    hue_order: Optional[Sequence[str]] = None,
    plot_points: bool = True,
    point_size: float = 5,
    highlight_points: Optional[np.ndarray | pd.Series] = None,
    points_legend: Optional[Sequence[str]] = None,
    plot_tests: bool = True,
    test_mode: str | TtestMode = "independent",
    y_space_above_last_value: float = 0.01,
    y_space_between_bars: float = 0.03,
    y_space_above_bar: float = 0.01,
    bar_h: float = 0.01,
    pairs_test: Optional[Sequence[tuple[int, int]]] = None,
    test_font_size: float = 11,
    figsize: Optional[tuple[float, float]] = None,
    ax: Optional[Axes] = None,
    legend_loc: Optional[str] = None,
    bbox_to_anchor: tuple[float, float] = None,
) -> Axes:
    """
    Boxplot with seaborn.

    Parameters
    ----------
    df : pd.DataFrame
        The data.
    x : str
        Variable in ``df`` for the x axis.
    y : str
        Variable in ``df`` for the y axis.
    hue : Optional[str], default=None
        Variable in ``df`` for plotting distributions of different categories.
    order : Optional[Sequence[str]], default=None
        Order for the x axis.
    hue_order : Optional[Sequence[str]], default=None
        Order for the distributions.
    plot_points : bool, default=True
        Whether to plot the points of the distributions.
    point_size : float, default=5.0
        Size of the points.
    highlight_points : Optional[np.ndarray | pd.Series], default=None
        Points to highlight. A series/array of booleans, whose length must be equal
        to the length of ``df``.
    points_legend : Optional[Sequence[str]], default=None
        A sequence of two strings: the legend for the highlighted points and
        and the legend for the others.
    plot_tests : bool, default=True
        Whether to perform t-tests and plot the p-values significance.
    test_mode : str | TtestMode, default="independent"
        Type of test to perform. Either "related" or "independent".
    y_space_above_last_value : float, default=0.01
        The space between the last y value and the comparison bar.
    y_space_between_bars : float, default=0.03
        The space between comparison bars.
    y_space_above_bar : float, default=0.01
        The space above the highest comparison bar.
    bar_h : float, default=0.01
        The height of the comparison bar.
    pairs_test : Optional[Sequence[tuple[int, int]]], default=None
        Pairs on which the t-tests must be performed.
    test_font_size : float, default=11.0
        The font of the asterisks for the p-values.
    figsize : Optional[tuple[float, float]], default=None
        The size of the figure.
    legend_loc : Optional[str], default=None
        The localisation of the legend.
    bbox_to_anchor : tuple[float, float], default=None
        To precisely set the localisation of the legend.

    Returns
    -------
    Axes
    """
    ax = _boxplot(
        df,
        x,
        y,
        hue=hue,
        order=order,
        hue_order=hue_order,
        figsize=figsize,
        legend_loc=legend_loc,
        bbox_to_anchor=bbox_to_anchor,
        point_size=point_size,
        ax=ax,
    )
    if plot_points:
        if highlight_points is None:
            highlight_points = np.array([True] * len(df))

        has_highlighted = highlight_points.sum() != len(df)

        _swarmplot(
            ax,
            df[highlight_points],
            x,
            y,
            hue=hue,
            order=order,
            hue_order=hue_order,
            legend_loc=legend_loc,
            bbox_to_anchor=bbox_to_anchor,
            point_border=HIGHLIGHTED_EDGE if has_highlighted else UNHIGHLIGHTED_EDGE,
            point_size=point_size,
        )
        if has_highlighted:
            _swarmplot(
                ax,
                df[~highlight_points],
                x,
                y,
                hue=hue,
                order=order,
                hue_order=hue_order,
                legend_loc=legend_loc,
                bbox_to_anchor=bbox_to_anchor,
                point_border=UNHIGHLIGHTED_EDGE,
                point_size=point_size,
            )

            # Rebuild the legend from the artists currently on the Axes
            handles, labels = ax.get_legend_handles_labels()

            n_hues = len(hue_order) if hue_order else 0

            # Keep only the boxplot handles
            hue_handles = handles[:n_hues]
            hue_labels = labels[:n_hues]

            # Add the extra legend entry
            hue_handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="",
                    color="black",
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=HIGHLIGHTED_EDGE,
                    markersize=6,
                )
            )
            hue_labels.append(points_legend[0])
            hue_handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="",
                    color="black",
                    markerfacecolor="none",
                    markeredgecolor="black",
                    markeredgewidth=UNHIGHLIGHTED_EDGE,
                    markersize=6,
                ),
            )
            hue_labels.append(points_legend[1])

            ax.legend(
                handles=hue_handles,
                labels=hue_labels,
                handler_map={tuple: HandlerTuple(ndivide=None)},
                handlelength=4,
                loc=legend_loc,
                bbox_to_anchor=bbox_to_anchor,
            )

    if plot_tests:
        _plot_p_values(
            ax,
            df,
            x,
            y,
            hue=hue,
            order=order,
            hue_order=hue_order,
            mode=test_mode,
            pairs_test=pairs_test,
            y_space_above_last_value=y_space_above_last_value,
            y_space_between_bars=y_space_between_bars,
            y_space_above_bar=y_space_above_bar,
            bar_h=bar_h,
            fontsize=test_font_size,
        )

    return ax


def _boxplot(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
    order: Optional[Sequence[str]],
    hue_order: Optional[Sequence[str]],
    figsize: Optional[tuple[float, float]],
    ax: Optional[Axes],
    legend_loc: Optional[str],
    bbox_to_anchor: tuple[float, float],
    point_size: float,
    palette: _ColorPalette = PALETTE,
    **kwargs,
) -> Axes:
    """
    A boxplot with seaborn.

    'order' is the order of the values on the x-axis.
    """
    if not ax:
        _, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        order=order,
        hue_order=hue_order,
        ax=ax,
        showmeans=True,
        boxprops={"alpha": 0.4},
        palette=palette,
        meanprops={
            "marker": "o",
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markersize": point_size,
        },
        flierprops={
            "markersize": point_size,
        },
        **kwargs,
    )
    ax.legend(loc=legend_loc, title=None, bbox_to_anchor=bbox_to_anchor)

    return ax


def _swarmplot(
    ax: Axes,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
    order: Optional[Sequence[str]],
    hue_order: Optional[Sequence[str]],
    legend_loc: Optional[str],
    bbox_to_anchor: tuple[float, float],
    point_border: Optional[float],
    point_size: float,
    palette: _ColorPalette = PALETTE,
    **kwargs,
):
    """
    Swarmplot with seaborn to add points to a boxplot.

    'bbox_to_anchor' enables to control the exact localisation of the legend.
    """
    sns.swarmplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        order=order,
        hue_order=hue_order,
        ax=ax,
        alpha=0.8,
        palette=palette,
        dodge=(hue is not None),
        linewidth=point_border,
        size=point_size,
        **kwargs,
    )
    if hue is not None:
        handles, labels = ax.get_legend_handles_labels()

        n_hues = len(hue_order) if hue_order else 0

        ax.legend(
            handles=[
                (handles[i], handles[j])
                for i, j in zip(range(0, n_hues), range(n_hues, 2 * n_hues))
            ],
            labels=labels,
            loc=legend_loc,
            handlelength=4,
            bbox_to_anchor=bbox_to_anchor,
            handler_map={tuple: HandlerTuple(ndivide=None)},
        )


class TtestMode(str, Enum):
    """
    Kind of t-test.
    """

    REL = "related"
    INDEP = "independent"

    def get_test(self) -> Callable:
        if self.value == TtestMode.INDEP:
            test = ttest_ind
        else:
            test = ttest_rel

        return lambda a, b: test(a, b, nan_policy="omit")


def _plot_p_values(
    ax: Axes,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
    order: Optional[Sequence[str]],
    hue_order: Optional[Sequence[str]],
    mode: TtestMode,
    pairs_test: Optional[Sequence[tuple[int, int]]],
    y_space_above_last_value: float,
    y_space_between_bars: float,
    y_space_above_bar: float,
    bar_h: float,
    fontsize: float,
) -> None:
    """
    Add p-values significance on a boxplot.

    mode can be either "related" t-test on related samples, or "independent" for independent
    samples.
    pairs_test defines on which pairs the t-test should be performed.
    y_space_above_last_value defines the space between the last value and the comparison bar.
    """
    mode = TtestMode(mode)

    y_top = df[y].max() + y_space_above_last_value

    variable_order = order if order else sorted(df[x].unique())
    n_vars = len(variable_order)

    if not pairs_test:
        pairs_test = list(
            combinations(
                range(
                    n_vars
                    if not hue
                    else (hue_order if hue_order else sorted(df[hue].unique()))
                ),
                2,
            )
        )

    print("P-values")
    if not hue:
        # Case 1: Compare x groups directly
        for k, (i, j) in enumerate(pairs_test):
            vals1 = (
                df[df[x] == variable_order[i]].sort_values("participant_id")[y].values
            )
            vals2 = (
                df[df[x] == variable_order[j]].sort_values("participant_id")[y].values
            )

            _, p = mode.get_test()(vals1, vals2)
            print(f"{variable_order[i]} vs {variable_order[j]} {x}: ", p)

            _draw_bar(
                ax,
                x1=i,
                x2=j,
                y=y_top + k * y_space_between_bars,
                label=pval_to_stars(p),
                bar_h=bar_h,
                fontsize=fontsize,
            )
    else:
        # Case 2: Compare hue groups within each x category
        n_hues = len(hue_order) if hue_order else 0

        for i, x_value in enumerate(variable_order):
            sub = df[df[x] == x_value].sort_values("participant_id")

            for k, (hi, hj) in enumerate(pairs_test):
                vals1 = sub[sub[hue] == hue_order[hi]][y].values
                vals2 = sub[sub[hue] == hue_order[hj]][y].values

                _, p = mode.get_test()(vals1, vals2)
                print(f"{hue_order[hi]} vs {hue_order[hj]} {x_value}: ", p)

                _draw_bar(
                    ax,
                    x1=_box_x(i, hi, n_hues),
                    x2=_box_x(i, hj, n_hues),
                    y=y_top + k * y_space_between_bars,
                    label=pval_to_stars(p),
                    bar_h=bar_h,
                    fontsize=fontsize,
                )

    # Common y-axis limit adjustment
    ax.set_ylim(
        top=y_top + len(pairs_test) * y_space_between_bars + bar_h + y_space_above_bar
    )


def _box_x(x_idx: int, hue_idx: int, n_hues: int) -> float:
    """
    Compute the x-axis position of a box given its metric and hue indices.
    """
    total_width = 0.8  # seaborn default
    box_width = total_width / n_hues
    offset = -total_width / 2 + box_width / 2 + hue_idx * box_width

    return x_idx + offset


def _draw_bar(
    ax: Axes,
    x1: float,
    x2: float,
    y: float,
    label: str,
    bar_h: float = 0.01,
    fontsize: float = 11,
) -> None:
    """
    Draw a significance bar between x1 and x2 at height y, whose height is bar_h.
    Add a label above the bar.
    """
    ax.plot([x1, x1, x2, x2], [y, y + bar_h, y + bar_h, y], lw=1.5, color="k")
    ax.text(
        (x1 + x2) / 2, y + bar_h, label, ha="center", va="bottom", fontsize=fontsize
    )


def plot_table(
    df: pd.DataFrame,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    font_size: float = 10,
    scale: float = 1,
) -> None:
    """
    To print a DataFrame as a table.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame with the data. The index and the columns of the DataFrame
        will be the index and the columns of the table, respectively.
    title : Optional[str], default=None
        A title to give to the table.
    ax : Optional[Axes], default=None
        A potential axe on which to plot the table.
    font_size : float, default=10
        The font size in the table.
    scale : float, default=1
        To scale column widths and row heights.

    Returns
    -------
    Axes
    """
    if not ax:
        ax = plt.subplot()

    ax.axis("off")

    table = ax.table(
        cellText=df.reset_index(names=[""]).values,
        colLabels=df.reset_index(names=[""]).columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(scale, scale)

    cells_to_bold = [(0, i) for i in range(df.shape[1] + 1)] + [
        (i, 0) for i in range(1, df.shape[0] + 1)
    ]
    for row, col in cells_to_bold:
        cell = table[row, col]
        cell.get_text().set_fontweight("bold")

    ax.set_title(
        title,
        loc="left",
        fontsize=font_size,
        fontweight="bold",
        pad=1,
    )

    return ax

"""
plots.py
Plotly figure builders matching the notebook style:
  - Teal #17B1BF for forecast intervals
  - Alpha: 0.5*(1-interval_range) + 0.1
  - Intervals: (0.01,0.99), (0.05,0.95), (0.25,0.75)
  - Observed: black line+dots; post-forecast obs: open circles
  - WIS: 2×2 subplot grid by horizon, teal boxes, model names as text inside
  - Coverage: PI numbers (10–98) on x-axis, Set2-like palette
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Design constants ───────────────────────────────────────────────────────────

TEAL = "#17B1BF"
# Four highlight groups on the WIS tab. Teal is the existing accent; red marks
# the primary Epistorm submissions, dark blue the hub ensemble and green the
# baselines — the two kinds of reference everything else is read against.
HIGHLIGHT_RED   = "#C44E52"  # muted brick; #D62728 read as harsh beside the teal
HIGHLIGHT_TEAL  = TEAL
HIGHLIGHT_BLUE  = "#1F4E99"
# Kept well off the teal in hue (137 vs 185) and dark enough to stay readable
# as small bold label text on white, which #55A868 was not.
HIGHLIGHT_GREEN = "#2E8B57"

# WIS decomposition. Deliberately muted and outside the highlight trio above,
# which colours the model labels on the same chart.
WIS_DISPERSION_COLOR = "#78B7A2"
# Charcoal so the pairwise overlay reads as an annotation on the boxes
# rather than a second category competing with the teal.
PAIRWISE_COLOR       = "#333333"
WIS_UNDER_COLOR      = "#0072B2"
WIS_OVER_COLOR       = "#D55E00"

# The "as of forecast date" observed line. Deliberately not in SET2_PALETTE,
# so it can never be confused with a model median, and not black, so it reads
# as a sibling of the current observed line rather than as the same series.
VINTAGE_COLOR = "#E8590C"  # burnt orange: darker/more saturated than SET2's #fc8d62

# Fan chart intervals: (q_lo, q_hi) — widest first so bands layer correctly
FAN_INTERVALS = [
    (0.01, 0.99),
    (0.05, 0.95),
    (0.25, 0.75),
]

def _clip_for_log(df: pd.DataFrame, floor: float) -> pd.DataFrame:
    """Raise non-positive values to `floor` so a log axis can show them.

    A log axis has no position for 0, and plotly silently drops those points,
    which leaves gaps that read as missing data rather than as zero weeks.
    Clipping to 1 puts them at log(1) = 0, the natural baseline for counts.
    """
    if df is None or df.empty or "value" not in df.columns:
        return df
    out = df.copy()
    out["value"] = out["value"].clip(lower=floor)
    return out


def _intervals_for(levels: list[int] | None) -> list[tuple[float, float]]:
    """The (low, high) quantile pairs for the interval levels a caller wants.

    None means every band, which keeps existing callers unchanged; an empty
    list means median only. Order is preserved from FAN_INTERVALS so the widest
    band is still drawn first and the narrower ones sit on top of it.
    """
    if levels is None:
        return FAN_INTERVALS
    wanted = set(levels)
    return [(lo, hi) for lo, hi in FAN_INTERVALS
            if int(round((hi - lo) * 100)) in wanted]


def _fan_alpha(q_lo: float, q_hi: float) -> float:
    """Notebook formula: 0.5*(1-interval_range) + 0.1"""
    interval_range = q_hi - q_lo
    return 0.5 * (1 - interval_range) + 0.1

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.3f})"

# Set2-like palette for coverage plot (8 colors + extra)
SET2_PALETTE = [
    "#66c2a5",  # teal-green
    "#fc8d62",  # orange
    "#8da0cb",  # blue
    "#e78ac3",  # pink
    "#a6d854",  # yellow-green
    "#ffd92f",  # yellow
    "#e5c494",  # tan
    "#b3b3b3",  # gray
    "#8B5A7C",  # purple
    "#e41a1c",  # red
    "#377eb8",  # dark blue
    "#4daf4a",  # green
]

_BASE_LAYOUT = dict(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(family="'Source Sans Pro', 'Helvetica Neue', Arial, sans-serif",
              color="#333333", size=13),
    title_font=dict(family="'Playfair Display', Georgia, serif", size=17, color="#111111"),
)


# ── Tab 1: Fan Chart ───────────────────────────────────────────────────────────

def build_fan_chart(
    forecasts: pd.DataFrame,
    observed: pd.DataFrame,
    location: str,
    location_name: str,
    selected_models: list[str],
    ref_date: str,
    obs_weeks: int = 13,
    y_label: str = "Weekly Admissions",
    asof_observed: pd.DataFrame | None = None,
    asof_label: str = "",
    pi_levels: list[int] | None = None,
    log_y: bool = False,
    log_floor: float = 1.0,
) -> go.Figure:
    """
    Single-location fan chart for one reference date.
    Shows the requested PI bands (98/90/50 by default) plus the median.
    pi_levels=[] draws medians only.
    Observed data: black line+dots up to ref_date, dashed line+open circles after.
    obs_weeks: how many weeks of history to show before ref_date (default 13 = ~3 months).
    """
    fig = go.Figure()

    if log_y:
        observed      = _clip_for_log(observed, log_floor)
        forecasts     = _clip_for_log(forecasts, log_floor)
        asof_observed = _clip_for_log(asof_observed, log_floor)

    ref_ts = pd.Timestamp(ref_date)

    obs_start = max(ref_ts - pd.Timedelta(weeks=obs_weeks), pd.Timestamp("2022-10-01"))
    obs_end   = (
        forecasts["target_end_date"].max() + pd.Timedelta(weeks=1)
        if not forecasts.empty and "target_end_date" in forecasts.columns
        else ref_ts + pd.Timedelta(weeks=5)
    )

    obs_loc = (
        observed[
            (observed["location"] == location) &
            (observed["date"] >= obs_start) &
            (observed["date"] <= obs_end)
        ]
        .sort_values("date")
    )

    obs_hist = obs_loc[obs_loc["date"] < ref_ts]
    obs_post = obs_loc[obs_loc["date"] >= ref_ts]

    # Observed data as it stood when the forecast was made. Added first so the
    # current (black) series draws on top of it: where nothing was revised the two
    # coincide, and the gap between them is exactly the revision.
    if asof_observed is not None and not asof_observed.empty:
        asof_loc = (
            asof_observed[
                (asof_observed["location"] == location) &
                (asof_observed["date"] >= obs_start) &
                (asof_observed["date"] <= ref_ts)
            ]
            .sort_values("date")
        )
        if not asof_loc.empty:
            asof_name = f"Observed as of {asof_label}" if asof_label else "Observed (as of forecast)"
            fig.add_trace(go.Scatter(
                x=asof_loc["date"], y=asof_loc["value"],
                mode="lines+markers",
                name=asof_name,
                line=dict(color=VINTAGE_COLOR, width=1.8),
                marker=dict(size=4, color=VINTAGE_COLOR),
                legendgroup="observed_asof",
                hovertemplate=f"<b>{asof_name}</b><br>%{{x|%b %d, %Y}}: %{{y:,.3g}}<extra></extra>",
            ))

    # Solid line + filled markers for historical portion only
    if not obs_hist.empty:
        fig.add_trace(go.Scatter(
            x=obs_hist["date"], y=obs_hist["value"],
            mode="lines+markers",
            name="Observed",
            line=dict(color="#111111", width=1.8),
            marker=dict(size=4, color="#111111"),
            legendgroup="observed",
            hovertemplate="<b>Observed</b><br>%{x|%b %d, %Y}: %{y:,}<extra></extra>",
        ))

    # Dashed line anchored to last historical point + open circle markers for post-forecast
    if not obs_post.empty:
        # Bridge point: last historical obs so dashed line starts from solid line end
        bridge = obs_hist.iloc[[-1]] if not obs_hist.empty else pd.DataFrame()
        dashed_x = pd.concat([bridge, obs_post])["date"].tolist()
        dashed_y = pd.concat([bridge, obs_post])["value"].tolist()
        # Line only (no markers) — creates the dashed segment from last solid point
        fig.add_trace(go.Scatter(
            x=dashed_x, y=dashed_y,
            mode="lines",
            name="Observed (post-forecast)",
            line=dict(color="#111111", width=1.8, dash="dash"),
            showlegend=True,
            legendgroup="observed_post",
            hovertemplate="<b>Observed (post-forecast)</b><br>%{x|%b %d, %Y}: %{y:,}<extra></extra>",
        ))
        # Open circle markers only on actual post-forecast points (not the junction)
        fig.add_trace(go.Scatter(
            x=obs_post["date"].tolist(), y=obs_post["value"].tolist(),
            mode="markers",
            marker=dict(size=6, color="white",
                        line=dict(color="#111111", width=1.8),
                        symbol="circle"),
            showlegend=False,
            legendgroup="observed_post",
            hoverinfo="skip",
        ))

    intervals = _intervals_for(pi_levels)

    # Legend entries for PI bands (neutral gray, shown once)
    for q_lo, q_hi in intervals:
        interval_pct = int(round((q_hi - q_lo) * 100))
        alpha = _fan_alpha(q_lo, q_hi)
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(size=12, symbol="square", color=f"rgba(100,100,100,{alpha:.2f})"),
            name=f"{interval_pct}% PI",
            legendgroup=f"pi_legend_{interval_pct}",
            showlegend=True,
        ))

    # Forecast fan per model — each model gets its own color
    fc_loc = forecasts[forecasts["location"] == location]
    for m_idx, model in enumerate(selected_models):
        color = SET2_PALETTE[m_idx % len(SET2_PALETTE)]
        m_fc = fc_loc[
            (fc_loc["model"] == model) &
            (fc_loc["reference_date"] == ref_ts) &
            (fc_loc["horizon"].between(0, 3))
        ].sort_values("target_end_date")

        if m_fc.empty:
            continue

        wide = m_fc.pivot_table(
            index="target_end_date",
            columns="output_type_id",
            values="value",
            aggfunc="first",
        )
        dates_x = wide.index.tolist()

        for q_lo, q_hi in intervals:
            if q_lo not in wide.columns or q_hi not in wide.columns:
                continue
            lo = wide[q_lo].values
            hi = wide[q_hi].values
            alpha = _fan_alpha(q_lo, q_hi)
            interval_pct = int(round((q_hi - q_lo) * 100))
            fig.add_trace(go.Scatter(
                x=dates_x + dates_x[::-1],
                y=list(hi) + list(lo[::-1]),
                fill="toself",
                fillcolor=_hex_to_rgba(color, alpha),
                line=dict(width=0),
                mode="lines",
                showlegend=False,
                name=f"{model} {interval_pct}% PI",
                legendgroup=model,
                hoverinfo="skip",
            ))

        if 0.5 in wide.columns:
            lo90 = wide[0.05].values if 0.05 in wide.columns else [float("nan")] * len(dates_x)
            hi90 = wide[0.95].values if 0.95 in wide.columns else [float("nan")] * len(dates_x)
            customdata = list(zip(lo90, hi90))
            fig.add_trace(go.Scatter(
                x=dates_x,
                y=wide[0.5].values,
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=5, color=color),
                name=model,
                showlegend=True,
                legendgroup=model,
                customdata=customdata,
                hovertemplate=(
                    f"<b>{model}</b><br>"
                    "%{x|%b %d}<br>"
                    "Median: %{y:,}<br>"
                    "90% PI: %{customdata[0]:,.0f} – %{customdata[1]:,.0f}"
                    "<extra></extra>"
                ),
            ))

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=f"{y_label} — {location_name}", x=0.0, xanchor="left"),
        xaxis=dict(title="Date", showgrid=False, linecolor="#cccccc", ticks="outside"),
        # type="log" plots log10 of the value. Plotly drops non-positive points
        # on a log axis, which is the right behaviour here: a zero-admission
        # week has no position on it, and forcing one would invent data.
        yaxis=dict(title=y_label, showgrid=True, gridcolor="#eeeeee",
                   linecolor="#cccccc", type="log" if log_y else "linear"),
        # "closest" rather than "x unified": with several models plotted, the
        # unified box stacked every series at that date into one tall tooltip.
        # Each median trace already carries its own model name, median and 90%
        # PI, so snapping to the hovered line shows just that model.
        hovermode="closest",
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#dddddd", borderwidth=1),
        margin=dict(l=65, r=30, t=70, b=55),
        height=480,
    )
    return fig


def build_observed_chart(
    observed: pd.DataFrame,
    location: str,
    location_name: str,
    obs_weeks: int = 13,
    y_label: str = "Weekly Admissions",
    asof_observed: pd.DataFrame | None = None,
    asof_label: str = "",
    log_y: bool = False,
    log_floor: float = 1.0,
) -> go.Figure:
    """Observed data only — no forecasts."""
    fig = go.Figure()
    if log_y:
        observed      = _clip_for_log(observed, log_floor)
        asof_observed = _clip_for_log(asof_observed, log_floor)
    # Window back from the most recent observation rather than from today, so the
    # view always lands on the latest available data. Anchoring to today meant a
    # target whose reporting lags — flu and metrocast both trail by over a month
    # out of season — rendered an empty chart on the shorter windows.
    obs_all = observed[observed["location"] == location]
    anchor  = obs_all["date"].max() if not obs_all.empty else pd.Timestamp.now()
    obs_start = max(anchor - pd.Timedelta(weeks=obs_weeks), pd.Timestamp("2022-10-01"))
    obs_loc = obs_all[obs_all["date"] >= obs_start].sort_values("date")

    # Vintage series, added first so the current data draws over it — see
    # build_fan_chart. Here the window is anchored to the latest observation
    # rather than to a forecast date, so the vintage is simply clipped to it.
    if asof_observed is not None and not asof_observed.empty:
        asof_loc = (
            asof_observed[
                (asof_observed["location"] == location) &
                (asof_observed["date"] >= obs_start)
            ]
            .sort_values("date")
        )
        if not asof_loc.empty:
            asof_name = f"Observed as of {asof_label}" if asof_label else "Observed (as of forecast)"
            fig.add_trace(go.Scatter(
                x=asof_loc["date"], y=asof_loc["value"],
                mode="lines+markers",
                name=asof_name,
                line=dict(color=VINTAGE_COLOR, width=1.8),
                marker=dict(size=4, color=VINTAGE_COLOR),
                hovertemplate=f"<b>{asof_name}</b><br>%{{x|%b %d, %Y}}: %{{y:,.3g}}<extra></extra>",
            ))
    if not obs_loc.empty:
        fig.add_trace(go.Scatter(
            x=obs_loc["date"], y=obs_loc["value"],
            mode="lines+markers",
            name="Observed",
            line=dict(color="#111111", width=1.8),
            marker=dict(size=4, color="#111111"),
            hovertemplate="<b>Observed</b><br>%{x|%b %d, %Y}: %{y:,}<extra></extra>",
        ))
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=f"{y_label} — {location_name}", x=0.0, xanchor="left"),
        xaxis=dict(title="Date", showgrid=False, linecolor="#cccccc", ticks="outside"),
        # type="log" plots log10 of the value. Plotly drops non-positive points
        # on a log axis, which is the right behaviour here: a zero-admission
        # week has no position on it, and forcing one would invent data.
        yaxis=dict(title=y_label, showgrid=True, gridcolor="#eeeeee",
                   linecolor="#cccccc", type="log" if log_y else "linear"),
        hovermode="x unified",
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#dddddd", borderwidth=1),
        margin=dict(l=65, r=30, t=70, b=55),
        height=480,
    )
    return fig


def _panel_date_axis(fig, n_panels: int, ncols: int) -> None:
    """Date labels on the bottom-most panel of each column of a small-multiple grid.

    Ticks on all 53 panels would be unreadable, and the last grid row is only
    partly filled, so each column hands its labels to its lowest occupied panel.
    Axes are numbered row-major by make_subplots, so panel i is xaxis{i+1}.
    """
    for col in range(ncols):
        idxs = [i for i in range(n_panels) if i % ncols == col]
        if not idxs:
            continue
        last = max(idxs)
        key = "xaxis" if last == 0 else f"xaxis{last + 1}"
        if key in fig.layout:
            fig.layout[key].update(
                showticklabels=True,
                tickfont=dict(size=11, color="#666666"),
                tickformat="%b %d",
                # Two ticks, not three: at this size the panels are narrow
                # enough that three labels ran into the next column's first one.
                nticks=2,
                tickangle=0,
            )


def _panel_geometry(n_panels: int, ncols: int, row_px: int, gap_px: int):
    """Rows, pixel height and a legal vertical_spacing for a small-multiple grid.

    plotly caps vertical_spacing at 1/(rows-1), so the hard-coded 0.06 raised a
    ValueError once a hub passed 19 rows — metrocast, at 110 sub-state
    locations, did exactly that and the all-locations view stopped rendering.
    Expressing the gap in pixels and converting keeps it constant as the grid
    grows, and the clamp keeps it legal however many locations arrive next.
    """
    nrows = max(1, math.ceil(n_panels / ncols))
    height = max(row_px * nrows, 600)
    if nrows == 1:
        return nrows, height, 0.0
    spacing = min(gap_px / height, 0.9 / (nrows - 1))
    return nrows, height, spacing


def build_all_states_observed(
    observed: pd.DataFrame,
    locations_df: pd.DataFrame,
    obs_weeks: int = 13,
    panel_cols: int = 6,
    panel_row_px: int = 160,
    panel_gap_px: int = 28,
) -> go.Figure:
    """Small-multiple observed-only charts for all locations."""
    us_row     = locations_df[locations_df["location"] == "US"]
    non_us     = locations_df[locations_df["location"] != "US"]
    if "state_abb" in non_us.columns:
        state_rows = non_us.sort_values(["state_abb", "location_name"])
    elif "abbreviation" in non_us.columns:
        state_rows = non_us.sort_values("abbreviation")
    else:
        state_rows = non_us.sort_values("location_name")
    all_rows   = pd.concat([us_row, state_rows], ignore_index=True)
    locs       = list(zip(all_rows["location"], all_rows["location_name"]))

    ncols = panel_cols
    nrows, _panel_height, _panel_vspace = _panel_geometry(
        len(locs), ncols, panel_row_px, panel_gap_px)
    # Anchored to the latest observation, as in build_observed_chart. Deliberately
    # a single global anchor rather than per-panel, so every small multiple shares
    # the same x window and stays comparable.
    anchor = observed["date"].max() if not observed.empty else pd.Timestamp.now()
    obs_start = max(anchor - pd.Timedelta(weeks=obs_weeks), pd.Timestamp("2022-10-01"))

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[name for _, name in locs],
        shared_xaxes=False, shared_yaxes=False,
        horizontal_spacing=0.025,
        vertical_spacing=_panel_vspace,
    )

    for idx, (fips, name) in enumerate(locs):
        row = idx // ncols + 1
        col = idx % ncols + 1
        obs_loc = (
            observed[
                (observed["location"] == fips) &
                (observed["date"] >= obs_start)
            ]
            .sort_values("date")
        )
        if not obs_loc.empty:
            fig.add_trace(go.Scatter(
                x=obs_loc["date"], y=obs_loc["value"],
                mode="lines+markers",
                name="Observed",
                line=dict(color="#111111", width=1.2),
                marker=dict(size=2, color="#111111"),
                showlegend=False,
                # The panels carry no axis labels, so the hover has to name the
                # location itself. The "," format keeps counts readable (1,964)
                # without mangling proportions (0.0031); a "g" precision would
                # flip to exponential once the exponent reached it (9.35e+3).
                hovertemplate=(f"<b>{name}</b><br>%{{x|%b %d, %Y}}"
                               "<br>%{y:,}<extra></extra>"),
            ), row=row, col=col)

    fig.update_xaxes(showticklabels=False, showgrid=False, linecolor="#dddddd", showline=True)
    fig.update_yaxes(showticklabels=False, showgrid=False, linecolor="#dddddd", showline=True)
    _panel_date_axis(fig, len(locs), ncols)
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="All Locations", x=0.0, xanchor="left"),
        margin=dict(l=10, r=30, t=55, b=40),
        height=_panel_height,
        showlegend=False,
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color="#333333")
    return fig


def build_all_states_panel(
    forecasts: pd.DataFrame,
    observed: pd.DataFrame,
    locations_df: pd.DataFrame,
    selected_models: list[str],
    ref_date: str,
    obs_weeks: int = 13,
    pi_levels: list[int] | None = None,
    panel_cols: int = 6,
    panel_row_px: int = 160,
    panel_gap_px: int = 28,
) -> go.Figure:
    """
    Small-multiple fan charts for all locations. US first, then locations sorted by state/name.
    6-column grid. Returns the figure.
    """
    _label_col = "abbreviation" if "abbreviation" in locations_df.columns else "location_name"
    us_row     = locations_df[locations_df["location"] == "US"]
    non_us     = locations_df[locations_df["location"] != "US"]
    if "state_abb" in non_us.columns:
        state_rows = non_us.sort_values(["state_abb", "location_name"])
    elif "abbreviation" in non_us.columns:
        state_rows = non_us.sort_values("abbreviation")
    else:
        state_rows = non_us.sort_values("location_name")
    all_rows   = pd.concat([us_row, state_rows], ignore_index=True)
    locs       = list(zip(all_rows["location"], all_rows[_label_col], all_rows["location_name"]))

    ncols = panel_cols
    nrows, _panel_height, _panel_vspace = _panel_geometry(
        len(locs), ncols, panel_row_px, panel_gap_px)

    ref_ts    = pd.Timestamp(ref_date)
    obs_start = max(ref_ts - pd.Timedelta(weeks=obs_weeks), pd.Timestamp("2022-10-01"))
    obs_end   = (
        forecasts["target_end_date"].max() + pd.Timedelta(weeks=1)
        if not forecasts.empty and "target_end_date" in forecasts.columns
        else ref_ts + pd.Timedelta(weeks=5)
    )

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[name for _, _, name in locs],
        shared_xaxes=False, shared_yaxes=False,
        horizontal_spacing=0.025,
        vertical_spacing=_panel_vspace,
    )

    legend_added: set[str] = set()

    for idx, (fips, abbr, panel_name) in enumerate(locs):
        row = idx // ncols + 1
        col = idx % ncols + 1
        rc  = dict(row=row, col=col)

        obs_loc = (
            observed[
                (observed["location"] == fips) &
                (observed["date"] >= obs_start) &
                (observed["date"] <= obs_end)
            ]
            .sort_values("date")
        )

        obs_hist = obs_loc[obs_loc["date"] < ref_ts]
        obs_post = obs_loc[obs_loc["date"] >= ref_ts]

        if not obs_hist.empty:
            fig.add_trace(go.Scatter(
                x=obs_hist["date"], y=obs_hist["value"],
                mode="lines+markers",
                name="Observed",
                line=dict(color="#111111", width=1.2),
                marker=dict(size=2, color="#111111"),
                showlegend=False,
                legendgroup="observed",
                hovertemplate=(f"<b>{panel_name}</b><br>%{{x|%b %d, %Y}}"
                               "<br>Observed %{y:,}<extra></extra>"),
            ), **rc)

        if not obs_post.empty:
            bridge = obs_hist.iloc[[-1]] if not obs_hist.empty else pd.DataFrame()
            dashed_x = pd.concat([bridge, obs_post])["date"].tolist()
            dashed_y = pd.concat([bridge, obs_post])["value"].tolist()
            fig.add_trace(go.Scatter(
                x=dashed_x, y=dashed_y,
                mode="lines",
                line=dict(color="#111111", width=1.2, dash="dash"),
                showlegend=False,
                name="Observed (post)",
                legendgroup="observed_post",
            ), **rc)
            fig.add_trace(go.Scatter(
                x=obs_post["date"].tolist(), y=obs_post["value"].tolist(),
                mode="markers",
                marker=dict(size=3, color="white",
                            line=dict(color="#111111", width=1),
                            symbol="circle"),
                showlegend=False,
                legendgroup="observed_post",
                hovertemplate=(f"<b>{panel_name}</b><br>%{{x|%b %d, %Y}}"
                               "<br>Observed %{y:,} (after forecast)<extra></extra>"),
            ), **rc)

        fc_loc = forecasts[
            (forecasts["location"] == fips) &
            (forecasts["reference_date"] == ref_ts)
        ]
        for m_idx, model in enumerate(selected_models):
            color = SET2_PALETTE[m_idx % len(SET2_PALETTE)]
            m_fc = fc_loc[(fc_loc["model"] == model) & (fc_loc["horizon"].between(0, 3))].sort_values("target_end_date")
            if m_fc.empty:
                continue

            wide = m_fc.pivot_table(
                index="target_end_date",
                columns="output_type_id",
                values="value",
                aggfunc="first",
            )
            dates_x = wide.index.tolist()

            for q_lo, q_hi in _intervals_for(pi_levels):
                if q_lo not in wide.columns or q_hi not in wide.columns:
                    continue
                alpha = _fan_alpha(q_lo, q_hi)
                interval_pct = int(round((q_hi - q_lo) * 100))
                fig.add_trace(go.Scatter(
                    x=dates_x + dates_x[::-1],
                    y=list(wide[q_hi].values) + list(wide[q_lo].values[::-1]),
                    fill="toself",
                    fillcolor=_hex_to_rgba(color, alpha),
                    line=dict(width=0),
                    mode="lines",
                    showlegend=False,
                    name=f"{model} {interval_pct}% PI",
                    legendgroup=model,
                    hoverinfo="skip",
                ), **rc)

            if 0.5 in wide.columns:
                show_leg = model not in legend_added
                if show_leg:
                    legend_added.add(model)
                fig.add_trace(go.Scatter(
                    x=dates_x, y=wide[0.5].values,
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    name=model,
                    showlegend=show_leg,
                    legendgroup=model,
                    hovertemplate=(f"<b>{panel_name}</b><br>%{{x|%b %d, %Y}}"
                                   f"<br>{model} median %{{y:,}}<extra></extra>"),
                ), **rc)

    fig.update_xaxes(showticklabels=False, showgrid=False, linecolor="#dddddd", showline=True)
    fig.update_yaxes(showticklabels=False, showgrid=False, linecolor="#dddddd", showline=True)
    _panel_date_axis(fig, len(locs), ncols)

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="All Locations", x=0.0, xanchor="left"),
        margin=dict(l=10, r=140, t=55, b=40),
        legend=dict(x=1.01, y=1.0, xanchor="left",
                    bgcolor="rgba(255,255,255,0.85)", bordercolor="#dddddd", borderwidth=1,
                    font=dict(size=11)),
        height=_panel_height,
        showlegend=True,
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=11, color="#333333")

    return fig


# ── Tab 2: WIS Box Plots ───────────────────────────────────────────────────────

def build_wis_boxplots(
    wis_df: pd.DataFrame,
    highlight_colors: dict[str, str] | None = None,
    log_scale: bool = False,
    by_horizon: bool = True,
    baseline_label: str = "baseline",
    location_names: dict[str, str] | None = None,
    show_points: bool = False,
    point_budget: int = 25_000,
    pairwise_fn=None,
    show_pairwise: bool = False,
    order_by: str = "median",
) -> go.Figure:
    """
    When by_horizon=True: 2×2 subplot grid, one panel per horizon.
    When by_horizon=False: single panel aggregated across all horizons.
    Matches notebook: teal boxes at 0.1 alpha, model names as y-axis labels,
    no y-axis labels, dashed darksalmon reference line at x=1.
    All hub models shown. highlight_colors maps a model to the colour its
    axis label is drawn in, bold and italic; anything absent stays grey.

    With show_points, individual observations are overlaid as a hoverable layer
    naming the location and week. The caller turns this on only for a single
    forecast date, where each box holds at most one point per location and a
    reader can actually pick one out. Over a season the same layer would be
    ~271k points and 14MB — a smear rather than something hoverable, and a
    return of the payload the summary-based boxes exist to avoid. point_budget
    is a backstop against a selection far larger than expected.

    pairwise_fn, when given, is called with each panel's own rows and returns a
    model -> pairwise relative WIS Series. It is computed per panel rather than
    once for the whole selection because each panel is a different horizon, and
    a single figure for all of them would sit against boxes it was not derived
    from. Both quantities are ratios against the same baseline, so they share
    the x-axis.

    show_pairwise draws that Series as a circle on each model's row. order_by
    chooses the vertical sort: "median" uses each box's own median WIS ratio,
    "pairwise" uses the pairwise figure. The two are separate switches because
    ordering by pairwise is useful whether or not the circles are drawn; both
    need pairwise_fn, and either falls back to the median sort without it.
    """
    if wis_df.empty:
        return go.Figure()

    highlight_colors = dict(highlight_colors or {})
    location_names = dict(location_names or {})

    def _add_points(fig, df, row, col):
        if not show_points:
            return
        cols = {"wis_ratio", "model", "location", "reference_date"}
        if not cols.issubset(df.columns):
            return
        pts = df.dropna(subset=["wis_ratio"])
        if pts.empty or len(pts) > point_budget:
            return
        names = pts["location"].astype(str).map(lambda l: location_names.get(l, l))
        when = pd.to_datetime(pts["reference_date"]).dt.strftime("%b %d, %Y")
        fig.add_trace(go.Scatter(
            x=pts["wis_ratio"], y=pts["model"].astype(str),
            mode="markers",
            marker=dict(size=4, color=TEAL, opacity=0.35, line=dict(width=0)),
            showlegend=False,
            customdata=list(zip(names, when)),
            # %{y} is the model: it is already the point's category, so naming
            # it costs nothing extra in the payload.
            hovertemplate=("<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]}"
                           "<br>WIS ratio: %{x:,.3f}<extra></extra>"),
        ), row=row, col=col)

    def _make_ticktext(model_order):
        return [
            f"<b><i><span style='color:{highlight_colors[m]}'>{m}</span></i></b>"
            if m in highlight_colors
            else f"<span style='color:#aaaaaa'>{m}</span>"
            for m in model_order
        ]

    def _box_stats(df):
        """Five-number summary per model, the way plotly would compute it.

        Passing raw arrays made every box carry one float *and* one repeated
        copy of the model name per observation — 265k of each on the flu hub —
        even though boxpoints=False and hoverinfo="skip" mean no individual
        point is ever drawn or hovered. Plotly only ever used them to derive
        these five numbers, so deriving them here sends five instead.

        Quantiles use pandas' linear interpolation, which is plotly's default
        quartilemethod, and the fences are Tukey: the most extreme observations
        still within 1.5 IQR of the quartiles, which is what plotly draws.
        """
        d = df.dropna(subset=["wis_ratio"])
        if d.empty:
            return None
        g = d.groupby("model", observed=True)["wis_ratio"]
        st_ = g.quantile([0.25, 0.5, 0.75]).unstack()
        st_.columns = ["q1", "med", "q3"]
        iqr = st_["q3"] - st_["q1"]
        st_["lo_cut"] = st_["q1"] - 1.5 * iqr
        st_["hi_cut"] = st_["q3"] + 1.5 * iqr

        j = d.join(st_[["lo_cut", "hi_cut"]], on="model")
        inl = j[(j["wis_ratio"] >= j["lo_cut"]) & (j["wis_ratio"] <= j["hi_cut"])]
        f = inl.groupby("model", observed=True)["wis_ratio"].agg(["min", "max"])
        st_["lowerfence"] = f["min"].reindex(st_.index).fillna(st_["q1"])
        st_["upperfence"] = f["max"].reindex(st_.index).fillna(st_["q3"])
        return st_.sort_values("med", ascending=False)

    def _panel_pairwise(df):
        """Pairwise relative WIS over one panel's rows, or None.

        Computed at most once per panel and shared by the ordering and the
        marker layer, so turning both on does not pay for it twice.
        """
        if pairwise_fn is None:
            return None
        pw = pairwise_fn(df)
        return pw if pw is not None and len(pw) else None

    def _order_models(stats, pw):
        """Vertical order, worst first.

        Plotly stacks the first category it sees at the bottom, so a descending
        sort puts the best model at the top of the panel — the same convention
        the median sort in _box_stats already uses. Models the pairwise
        computation could not place (no task shared with any opponent) sort to
        the bottom rather than dropping out of the axis.
        """
        if order_by != "pairwise" or pw is None:
            return stats.index.tolist()
        vals = [pw.get(str(m), float("nan")) for m in stats.index]
        return (stats.assign(_pw=vals)
                     .sort_values("_pw", ascending=False, na_position="first")
                     .index.tolist())

    def _add_pairwise(fig, df, row, col, model_order, pw):
        if not show_pairwise or pw is None or not model_order:
            return
        # model_order holds the axis categories; the Series is keyed by plain
        # strings, so look up by str() and plot against the original value.
        pts = [(m, float(pw[str(m)])) for m in model_order
               if str(m) in pw.index and pd.notna(pw[str(m)])]
        if not pts:
            return
        ms, xs = zip(*pts)
        fig.add_trace(go.Scatter(
            x=list(xs), y=list(ms), mode="markers",
            marker=dict(symbol="circle", size=5, color=PAIRWISE_COLOR,
                        line=dict(width=1, color="white")),
            showlegend=False,
            hovertemplate=("<b>%{y}</b><br>Pairwise relative WIS: "
                           "%{x:,.3f}<extra></extra>"),
        ), row=row, col=col)

    def _add_boxes(fig, df, row, col):
        stats = _box_stats(df)
        if stats is None:
            fig.add_vline(x=1.0, line=dict(color="#aaaaaa", width=1, dash="dot"),
                          row=row, col=col)
            return []
        pw = (_panel_pairwise(df)
              if (show_pairwise or order_by == "pairwise") else None)
        model_order = _order_models(stats, pw)
        for model in model_order:
            r = stats.loc[model]
            median_val = float(r["med"])
            fig.add_trace(go.Box(
                y=[model], orientation="h", name=model,
                q1=[r["q1"]], median=[r["med"]], q3=[r["q3"]],
                lowerfence=[r["lowerfence"]], upperfence=[r["upperfence"]],
                marker_color=TEAL, fillcolor=_hex_to_rgba(TEAL, 0.1),
                line=dict(color=TEAL, width=1.2),
                showlegend=False, boxmean=False, boxpoints=False,
                hoverinfo="skip",
            ), row=row, col=col)
            # Invisible point at median for clean custom hover
            fig.add_trace(go.Scatter(
                x=[median_val], y=[model],
                mode="markers",
                marker=dict(size=8, color="rgba(0,0,0,0)"),
                showlegend=False,
                hovertemplate=f"<b>{model}</b><br>Median WIS ratio: {median_val:.2f}<extra></extra>",
            ), row=row, col=col)
        _add_points(fig, df, row, col)
        _add_pairwise(fig, df, row, col, model_order, pw)
        fig.add_vline(x=1.0, line=dict(color="#aaaaaa", width=1, dash="dot"), row=row, col=col)
        return model_order

    def _set_yaxis(fig, axis_key, model_order):
        fig.layout[axis_key].update(
            tickmode="array", tickvals=model_order,
            ticktext=_make_ticktext(model_order),
            tickfont=dict(size=11, color="dimgray"),
            showticklabels=True, showgrid=False, linecolor="#cccccc",
        )

    n_models = wis_df["model"].nunique()

    # Vertical room per model name. The 2x2 layout stacks every model twice —
    # once per panel row — so the figure has to be tall enough for 2 * n_models
    # labels, not n_models. Budgeting for one pass is what squashed the names.
    per_model_px = 22

    if by_horizon:
        # Only horizons with scored forecasts get a panel, and the grid is
        # sized to them. A fixed 2x2 reserved two titled but empty cells early
        # in a season, when the longer horizons have no observed week yet, and
        # the height reserved two full rows of models to go with them.
        horizons = [h for h in range(4)
                    if not wis_df[wis_df["horizon"] == h].empty] or [0]
        n_cols = 1 if len(horizons) == 1 else 2
        panel_rows = math.ceil(len(horizons) / n_cols)
        height = max(per_model_px * n_models * panel_rows + 220,
                     300 * panel_rows)
        # vertical_spacing is a fraction of total height, so a fixed 0.18 turns
        # into a several-hundred-pixel gap once the figure is tall. Hold the gap
        # near 90px instead, and never exceed the original fraction.
        v_spacing = (min(0.18, 90 / height, 0.9 / (panel_rows - 1))
                     if panel_rows > 1 else 0)

        fig = make_subplots(
            rows=panel_rows, cols=n_cols,
            subplot_titles=[f"Horizon: {h} week{'s' if h != 1 else ''}" for h in horizons],
            horizontal_spacing=0.10, vertical_spacing=v_spacing,
        )
        for idx, horizon in enumerate(horizons):
            row, col = idx // n_cols + 1, idx % n_cols + 1
            h_df = wis_df[wis_df["horizon"] == horizon]
            if h_df.empty:
                continue
            model_order = _add_boxes(fig, h_df, row, col)
            axis_key = "yaxis" if idx == 0 else f"yaxis{idx + 1}"
            _set_yaxis(fig, axis_key, model_order)
    else:
        height = max(per_model_px * n_models + 180, 400)
        fig = make_subplots(rows=1, cols=1)
        model_order = _add_boxes(fig, wis_df, 1, 1)
        _set_yaxis(fig, "yaxis", model_order)

    fig.update_xaxes(
        title_text=f"WIS Ratio (Model / {baseline_label})",
        title_standoff=12,
        showgrid=True, gridcolor="#eeeeee", linecolor="#cccccc",
        type="log" if log_scale else "linear",
        rangemode="tozero" if not log_scale else None,
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        # _BASE_LAYOUT sets title_font, which leaves a title object with no text —
        # plotly then renders the string "undefined". Blank it explicitly.
        title_text="",
        hovermode="closest",
        height=height,
        # No in-figure title: it is rendered as a page heading instead, so the
        # teal accent rule applies. Top margin trimmed to reclaim its space,
        # while leaving room for the per-horizon subplot titles.
        margin=dict(l=220, r=30, t=50, b=70),
        boxmode="overlay",
    )
    return fig


# ── Tab 3: Coverage Calibration ────────────────────────────────────────────────

_PI_LEVELS   = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98]
_PI_IDEAL    = [p / 100 for p in _PI_LEVELS]
_COV_COLS    = [f"{p}_cov" for p in _PI_LEVELS]


def build_coverage_calibration(
    cov_df: pd.DataFrame,
    selected_models: list[str],
    by_horizon: bool = False,
) -> go.Figure:
    """
    Coverage calibration plot.
    by_horizon=False: single panel averaged across all horizons.
    by_horizon=True: 2×2 grid, one panel per horizon (0–3).
    """
    if cov_df.empty or not selected_models:
        return go.Figure()

    df_filt = cov_df[cov_df["model"].isin(selected_models)]

    # PI levels that have actual data across the full filtered df
    _df_mean_all = df_filt.groupby("model")[_COV_COLS].mean().reset_index()
    _valid_levels = [pi for pi, c in zip(_PI_LEVELS, _COV_COLS) if _df_mean_all[c].notna().any()]

    def _add_lines(fig, df, row, col, show_legend):
        rc = dict(row=row, col=col)
        df_mean = df.groupby("model")[_COV_COLS].mean().reset_index()

        # Only show PI levels where at least one selected model has valid data
        valid_levels = [
            pi for pi, col in zip(_PI_LEVELS, _COV_COLS)
            if df_mean[col].notna().any()
        ]
        if not valid_levels:
            return
        valid_ideal = [pi / 100 for pi in valid_levels]
        valid_cols  = [f"{pi}_cov" for pi in valid_levels]

        # Diagonal
        fig.add_trace(go.Scatter(
            x=valid_levels, y=valid_ideal, mode="lines",
            line=dict(color="#111111", width=2, dash="dash"),
            name="y = x", showlegend=show_legend, legendgroup="diag",
        ), **rc)
        for i, model in enumerate(selected_models):
            mrow = df_mean[df_mean["model"] == model]
            if mrow.empty:
                continue
            covs = [float(mrow[c].iloc[0]) for c in valid_cols]
            # Drop any remaining NaN points for this model
            xs, ys, custom = [], [], []
            for pi, cov in zip(valid_levels, covs):
                if not pd.isna(cov):
                    ideal = pi / 100
                    diff  = cov - ideal
                    if abs(diff) < 0.05:
                        label = "Well calibrated"
                    elif diff > 0:
                        label = f"Underconfident (+{diff:.1%})"
                    else:
                        label = f"Overconfident ({diff:.1%})"
                    xs.append(pi)
                    ys.append(cov)
                    custom.append([ideal, diff, label])
            if not xs:
                continue
            color = SET2_PALETTE[i % len(SET2_PALETTE)]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines+markers",
                name=model, showlegend=show_legend, legendgroup=model,
                line=dict(color=color, width=2),
                marker=dict(size=6, color=color),
                customdata=custom,
                hovertemplate=(
                    f"<b>{model}</b><br>"
                    "PI: %{x}%<br>"
                    "Coverage: %{y:.1%}<br>"
                    "%{customdata[2]}"
                    "<extra></extra>"
                ),
            ), **rc)

    axis_style = dict(
        showgrid=True, gridcolor="#eeeeee", linecolor="#cccccc",
    )

    if by_horizon:
        horizons = [0, 1, 2, 3]
        positions = {0: (1, 1), 1: (1, 2), 2: (2, 1), 3: (2, 2)}
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"Horizon: {h} week{'s' if h != 1 else ''}" for h in horizons],
            horizontal_spacing=0.1, vertical_spacing=0.12,
        )
        for h in horizons:
            row, col = positions[h]
            h_df = df_filt[df_filt["horizon"] == h]
            _add_lines(fig, h_df, row, col, show_legend=(h == 0))
        fig.update_xaxes(title_text="PI (%)", tickvals=_valid_levels, **axis_style)
        fig.update_yaxes(title_text="Coverage", tickformat=".0%", range=[-0.02, 1.08], **axis_style)
        height, width = 800, 850
    else:
        fig = make_subplots(rows=1, cols=1)
        _add_lines(fig, df_filt, 1, 1, show_legend=True)
        fig.update_xaxes(title_text="Prediction Interval (%)", tickvals=_valid_levels, **axis_style)
        fig.update_yaxes(title_text="Coverage", tickformat=".0%", range=[-0.02, 1.08], **axis_style)
        height, width = 800, 850

    fig.update_layout(
        **_BASE_LAYOUT,
        title_text="",   # see build_wis_boxplots
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#dddddd", borderwidth=1, font=dict(size=11)),
        # Title rendered as a page heading — see build_wis_boxplots.
        margin=dict(l=65, r=30, t=50, b=60),
        height=height,
        width=width,
    )
    return fig


_WIS_PARTS = [
    ("wis_dispersion",      "Dispersion",      WIS_DISPERSION_COLOR),
    ("wis_underprediction", "Underprediction", WIS_UNDER_COLOR),
    ("wis_overprediction",  "Overprediction",  WIS_OVER_COLOR),
]

WIS_DECOMP_COLS = [c for c, _, _ in _WIS_PARTS]


def build_wis_decomposition(
    wis_df: pd.DataFrame,
    highlight_colors: dict[str, str] | None = None,
    by_horizon: bool = True,
    value_label: str = "Mean WIS",
    group_col: str = "model",
    label_map: dict[str, str] | None = None,
    normalize: bool = False,
) -> go.Figure:
    """Stacked bars splitting mean WIS into its three terms, one bar per group.

    WIS is a sum of a spread penalty and the two ways a forecast can miss, so
    two models with the same score can be wrong in opposite ways: one too wide,
    one confidently off. The stack shows which, and the segments add back to the
    total because the components are scaled by the same 1/11.5 as the score.

    Horizons stack vertically, one per row, each sorted by its own WIS with
    best at the top.

    `group_col` picks what a bar stands for: models compared at one location,
    or locations compared for one model. `label_map` renames the raw values for
    display, which is how FIPS codes become place names. `normalize` scales each
    bar to its own total so the bars show composition instead of magnitude —
    the only way a 50-state view is readable, since WIS carries the units of the
    outcome and California would otherwise dwarf Wyoming.
    """
    if wis_df.empty or not set(WIS_DECOMP_COLS).issubset(wis_df.columns):
        return go.Figure()

    highlight_colors = dict(highlight_colors or {})
    label_map = dict(label_map or {})

    def _panel(fig, df, row, show_legend):
        means = (df.groupby(group_col, observed=True)[WIS_DECOMP_COLS]
                   .mean().dropna(how="all"))
        if means.empty:
            return []
        # Each panel sorts itself. A single order taken from the overall
        # totals left the short horizons visibly out of order, because the
        # long ones score several times higher and dominated the average.
        totals = means.sum(axis=1)
        order = totals.sort_values(ascending=False).index.tolist()
        means = means.reindex(order)
        totals = totals.reindex(order)
        # The order stays on the raw totals even when normalized: shares all
        # sum to 1, so sorting by them would be arbitrary, and this keeps the
        # worst-scoring places together at the bottom.
        shown = means.div(totals.replace(0, np.nan), axis=0) if normalize else means
        labels = [label_map.get(g, str(g)) for g in order]
        for key, label, colour in _WIS_PARTS:
            # Normalized bars lose the magnitude, so the hover carries the
            # group's raw total alongside the share.
            hover = ("<b>%{y}</b><br>" + label +
                     (": %{x:.1%} of %{customdata:,.3f}<extra></extra>"
                      if normalize else ": %{x:,.3f}<extra></extra>"))
            fig.add_trace(go.Bar(
                x=shown[key].fillna(0).values, y=labels,
                orientation="h",
                name=label,
                marker=dict(color=colour, line=dict(width=0)),
                legendgroup=label,
                showlegend=show_legend,
                customdata=totals.values if normalize else None,
                hovertemplate=hover,
            ), row=row, col=1)
        return labels

    # The pale grey means "not one of the highlighted models". With nothing
    # highlighted — every by-location view — it would fade the whole axis for
    # no reason, so the labels stay readable instead.
    _plain = "#aaaaaa" if highlight_colors else "#555555"

    def _ticktext(order):
        return [
            f"<b><i><span style='color:{highlight_colors[m]}'>{m}</span></i></b>"
            if m in highlight_colors
            else f"<span style='color:{_plain}'>{m}</span>"
            for m in order
        ]

    def _style_y(idx, order):
        axis = "yaxis" if idx == 0 else f"yaxis{idx + 1}"
        fig.layout[axis].update(
            tickmode="array", tickvals=order, ticktext=_ticktext(order),
            tickfont=dict(size=11, color="dimgray"),
            showgrid=False, linecolor="#cccccc",
        )

    n_models = wis_df[group_col].nunique()
    per_model_px = 22
    margin_t, margin_b = 86, 60
    # Height follows the content. A fixed floor per row padded a one-model,
    # one-horizon chart out to a screenful of white around a single bar.
    row_px = max(per_model_px * n_models, 60)
    title_px = 26

    if by_horizon:
        # Only horizons with scored forecasts get a row. Early in a season the
        # longer ones have no observed week yet, and reserving their cells left
        # titled but empty boxes and a screen of white space.
        horizons = [h for h in range(4)
                    if not wis_df[wis_df["horizon"] == h].empty]
        if not horizons:
            return go.Figure()
        n_rows = len(horizons)
        gap_px = 68 if n_rows > 1 else 0
        height = (n_rows * (row_px + title_px) + (n_rows - 1) * gap_px
                  + margin_t + margin_b)
        plot_px = height - margin_t - margin_b
        v_spacing = (min(gap_px / plot_px, 0.9 / (n_rows - 1))
                     if n_rows > 1 else 0)
        fig = make_subplots(
            rows=n_rows, cols=1,
            subplot_titles=[f"Horizon: {h} week{'s' if h != 1 else ''}"
                            for h in horizons],
            vertical_spacing=v_spacing,
        )
        first = True
        for idx, horizon in enumerate(horizons):
            order = _panel(fig, wis_df[wis_df["horizon"] == horizon],
                           idx + 1, show_legend=first)
            if not order:
                continue
            first = False
            _style_y(idx, order)
    else:
        n_rows = 1
        height = row_px + title_px + margin_t + margin_b
        plot_px = height - margin_t - margin_b
        fig = make_subplots(rows=1, cols=1)
        order = _panel(fig, wis_df, 1, show_legend=True)
        _style_y(0, order)

    fig.update_xaxes(title_text=value_label, title_standoff=12,
                     showgrid=True, gridcolor="#eeeeee", linecolor="#cccccc",
                     rangemode="tozero",
                     **(dict(tickformat=".0%", range=[0, 1]) if normalize else {}))
    fig.update_layout(
        **_BASE_LAYOUT,
        title_text="",
        barmode="stack",
        hovermode="closest",
        height=height,
        margin=dict(l=220, r=30, t=margin_t, b=margin_b),
        # Offset in pixels, not a fixed fraction: the chart's height varies
        # with the number of models, and a constant 1.10 either collided with
        # the subplot title or sailed off the top of the margin.
        legend=dict(orientation="h", yanchor="bottom", y=1 + 34 / plot_px,
                    x=0, bgcolor="rgba(0,0,0,0)"),
    )
    # One axis title, under the bottom row. Repeating it on every panel put the
    # title directly beneath each upper panel, colliding with the subplot title
    # of the row below.
    for idx in range(n_rows - 1):
        axis = "xaxis" if idx == 0 else f"xaxis{idx + 1}"
        if axis in fig.layout:
            fig.layout[axis].update(title_text="")
    return fig


# ── Tab 4: Forecast Skill ──────────────────────────────────────────────────────

# Positive skill beats the reference, negative loses to it. Two colours rather
# than one so the sign reads before any axis is consulted; the red is the
# highlight brick at low alpha so it sits with the palette instead of shouting.
SKILL_POS_COLOR = TEAL
SKILL_NEG_COLOR = HIGHLIGHT_RED


def _skill_ticktext(model_order, highlight_colors):
    """Axis labels coloured by highlight group, matching the WIS tab."""
    return [
        f"<b><i><span style='color:{highlight_colors[m]}'>{m}</span></i></b>"
        if m in highlight_colors
        else f"<span style='color:#aaaaaa'>{m}</span>"
        for m in model_order
    ]


def _skill_zero_line(fig, reference_label, **kw):
    """The reference's own skill, which is 0 everywhere by construction."""
    fig.add_vline(x=0.0, line=dict(color="#aaaaaa", width=1, dash="dot"), **kw)


def build_skill_bars(
    skill_df: pd.DataFrame,
    highlight_colors: dict[str, str] | None = None,
    reference_label: str = "baseline",
) -> go.Figure:
    """
    One bar per model, best skill at the top, zero marking the reference.

    Expects the output of compute_skill with no grouping: columns model, skill,
    n. Bars are coloured by sign so a model that loses to the reference is
    obvious without reading the axis.
    """
    if skill_df.empty or "skill" not in skill_df.columns:
        return go.Figure()

    d = skill_df.dropna(subset=["skill"]).copy()
    if d.empty:
        return go.Figure()
    d["model"] = d["model"].astype(str)
    # Ascending, because plotly stacks the first category at the bottom.
    d = d.sort_values("skill", ascending=True, kind="mergesort")
    highlight_colors = dict(highlight_colors or {})

    n = d["n"] if "n" in d.columns else pd.Series([0] * len(d), index=d.index)
    fig = go.Figure(go.Bar(
        x=d["skill"], y=d["model"], orientation="h",
        marker=dict(color=[SKILL_POS_COLOR if v >= 0 else SKILL_NEG_COLOR
                           for v in d["skill"]],
                    line=dict(width=0)),
        customdata=list(n),
        hovertemplate=("<b>%{y}</b><br>Skill score: %{x:,.3f}"
                       "<br>%{customdata:,} forecasts<extra></extra>"),
        showlegend=False,
    ))
    _skill_zero_line(fig, reference_label)

    order = d["model"].tolist()
    fig.update_yaxes(tickmode="array", tickvals=order,
                     ticktext=_skill_ticktext(order, highlight_colors),
                     tickfont=dict(size=11, color="dimgray"),
                     showgrid=False, linecolor="#cccccc")
    fig.update_xaxes(title_text=f"Skill score vs {reference_label}",
                     title_standoff=12, showgrid=True, gridcolor="#eeeeee",
                     linecolor="#cccccc", zeroline=False)
    fig.update_layout(
        **_BASE_LAYOUT, title_text="", hovermode="closest",
        height=max(20 * len(order) + 140, 320),
        margin=dict(l=220, r=30, t=20, b=60),
    )
    return fig


def build_skill_by_horizon(
    skill_df: pd.DataFrame,
    highlight_colors: dict[str, str] | None = None,
    reference_label: str = "baseline",
) -> go.Figure:
    """
    Skill against horizon, one line per model.

    Expects compute_skill grouped by ("horizon",). Lines are coloured from the
    coverage tab's palette, one colour per model with a legend, rather than by
    highlight group: the groups put five Epistorm models on the same red and
    made them impossible to tell apart. `highlight_colors` is still used, but
    only to bold the group's entries in the legend, so the colour carries the
    identity and the weight carries the group.

    Best-first, so the legend reads as a ranking at the longest horizon. The
    caller is expected to pass a short selection; every model at once is a
    thicket whatever the palette.
    """
    if skill_df.empty or "horizon" not in skill_df.columns:
        return go.Figure()

    d = skill_df.dropna(subset=["skill"]).copy()
    if d.empty:
        return go.Figure()
    d["model"] = d["model"].astype(str)
    highlight_colors = dict(highlight_colors or {})

    order = (d.groupby("model", observed=True)["skill"].mean()
             .sort_values(ascending=False).index.tolist())

    # The palette runs out at twelve, and the default selection can be larger,
    # so each time round it the dash changes: a repeated colour is then still
    # unambiguous rather than two indistinguishable lines in the legend.
    dashes = ["solid", "dash", "dot", "dashdot"]

    fig = go.Figure()
    for i, model in enumerate(order):
        g = d[d["model"] == model].sort_values("horizon")
        colour = SET2_PALETTE[i % len(SET2_PALETTE)]
        dash = dashes[(i // len(SET2_PALETTE)) % len(dashes)]
        label = f"<b>{model}</b>" if model in highlight_colors else model
        fig.add_trace(go.Scatter(
            x=g["horizon"], y=g["skill"], mode="lines+markers", name=label,
            legendgroup=model,
            line=dict(color=colour, width=2, dash=dash),
            marker=dict(size=6, color=colour),
            hovertemplate=(f"<b>{model}</b><br>Horizon %{{x}}"
                           "<br>Skill score: %{y:,.3f}<extra></extra>"),
        ))

    fig.add_hline(y=0.0, line=dict(color="#aaaaaa", width=1, dash="dot"))
    fig.update_xaxes(title_text="Horizon (weeks ahead)", title_standoff=12,
                     dtick=1, showgrid=True, gridcolor="#eeeeee",
                     linecolor="#cccccc")
    fig.update_yaxes(title_text=f"Skill score vs {reference_label}",
                     title_standoff=12, showgrid=True, gridcolor="#eeeeee",
                     linecolor="#cccccc", zeroline=False)
    fig.update_layout(
        **_BASE_LAYOUT, title_text="", hovermode="closest",
        height=max(460, 22 * len(order) + 120),
        margin=dict(l=70, r=30, t=20, b=60),
        showlegend=True,
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left",
                    x=1.01, font=dict(size=11), itemsizing="constant",
                    bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# Diverging red-grey-teal, with the neutral stop at the exact middle so zero —
# the reference's own skill — always sits at the centre of the colour bar. Grey
# rather than white there, so a cell on the reference reads as "on the line"
# instead of as a hole in the grid.
SKILL_DIVERGING = [
    [0.0, SKILL_NEG_COLOR],
    [0.5, "#f2f2f2"],
    [1.0, SKILL_POS_COLOR],
]


def build_skill_heatmap(
    skill_df: pd.DataFrame,
    highlight_colors: dict[str, str] | None = None,
    reference_label: str = "baseline",
    location_names: dict[str, str] | None = None,
) -> go.Figure:
    """
    Model-by-location grid of skill scores, red below the reference and teal above.

    Expects compute_skill grouped by ("location",). Rows are ordered by median
    skill so the ranking still reads top to bottom, and columns by mean skill
    across models, which puts the locations everybody finds easy on one side and
    the hard ones on the other — the band structure is the point of the grid.

    The colour range is symmetric about zero and clipped to a robust limit, so
    the reference sits at the centre of the colour bar whatever is on the chart.
    """
    if skill_df.empty or "location" not in skill_df.columns:
        return go.Figure()

    d = skill_df.dropna(subset=["skill"]).copy()
    if d.empty:
        return go.Figure()
    d["model"] = d["model"].astype(str)
    highlight_colors = dict(highlight_colors or {})
    location_names = dict(location_names or {})
    d["loc_name"] = d["location"].astype(str).map(lambda l: location_names.get(l, l))

    # Worst first on the y-axis: plotly stacks the first category at the bottom.
    model_order = (d.groupby("model", observed=True)["skill"].median()
                   .sort_values(ascending=True).index.tolist())
    loc_order = (d.groupby("loc_name", observed=True)["skill"].mean()
                 .sort_values(ascending=False).index.tolist())

    grid = (d.pivot_table(index="model", columns="loc_name", values="skill",
                          aggfunc="mean")
             .reindex(index=model_order, columns=loc_order))

    # Symmetric about zero, so the colour bar is centred on the reference and a
    # cell's distance from grey means the same thing either side of it.
    #
    # The limit is the 95th percentile of |skill|, not the data's extremes:
    # skill is capped at 1 above but has no floor, and a few cells run to -90
    # where a model's mean error is two orders of magnitude over the
    # reference's. Scaling to those would flatten every other cell to one shade.
    # The percentile lands near 0.78 on every hub and selection, so the view
    # stays comparable as the picker changes. Clipping only affects colour, and
    # hover still reports the true value.
    _vals = d["skill"].to_numpy(dtype=float)
    lim = float(np.nanpercentile(np.abs(_vals), 95))
    lim = max(lim, 0.05)

    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy(dtype=float),
        x=loc_order, y=model_order,
        colorscale=SKILL_DIVERGING, zmid=0.0, zmin=-lim, zmax=lim,
        xgap=1, ygap=1,
        hovertemplate=("<b>%{y}</b><br>%{x}"
                       "<br>Skill score: %{z:,.3f}<extra></extra>"),
        colorbar=dict(
            title=dict(text=f"Skill vs<br>{reference_label}", side="right",
                       font=dict(size=11)),
            thickness=12, len=0.5, yanchor="top", y=1.0,
            tickfont=dict(size=10, color="dimgray"),
            outlinewidth=0,
        ),
    ))

    fig.update_yaxes(tickmode="array", tickvals=model_order,
                     ticktext=_skill_ticktext(model_order, highlight_colors),
                     tickfont=dict(size=11, color="dimgray"),
                     showgrid=False, linecolor="#cccccc")
    fig.update_xaxes(tickfont=dict(size=10, color="dimgray"), tickangle=-60,
                     showgrid=False, linecolor="#cccccc", side="bottom")
    fig.update_layout(**_BASE_LAYOUT, title_text="", hovermode="closest",
                      height=max(18 * len(model_order) + 200, 360),
                      margin=dict(l=220, r=30, t=20, b=130))
    return fig

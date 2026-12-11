"""
app.py
Forecast Evaluation Dashboard

Run with:  streamlit run app.py
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import streamlit as st
import pandas as pd

from data_loader import (
    HUB_CONFIGS,
    HUB_LABELS,
    check_github_rate_limit,
    fetch_forecast,
    filter_scores,
    hub_ensemble_model,
    hub_ensemble_models,
    get_all_available_dates,
    get_model_list,
    load_forecasts_for_selection,
    load_locations,
    load_precomputed,
    DELPHI_MIN_SNAPSHOT,
    delphi_snapshot_date,
    delphi_last_error,
    load_truth_data,
    observed_last_updated,
    load_versioned_truth,
    token_rejected,
)
from scoring import (WIS_DEFAULT_SORT, WIS_SORT_ASCENDING, compute_coverage,
                     compute_skill, compute_wis, pairwise_relative_wis,
                     rebaseline, summarize_coverage, summarize_skill,
                     summarize_wis)

# The columns identifying one forecast task, used for counting how much a
# chosen baseline covers.
_TASK_KEYS = ["location", "horizon", "reference_date", "target_end_date"]
from plots import (
    build_skill_bars,
    build_skill_by_horizon,
    build_skill_heatmap,
    WIS_DECOMP_COLS,
    HIGHLIGHT_BLUE,
    HIGHLIGHT_GREEN,
    HIGHLIGHT_RED,
    HIGHLIGHT_TEAL,
    TEAL,
    build_all_states_observed,
    build_all_states_panel,
    build_coverage_calibration,
    build_fan_chart,
    build_observed_chart,
    build_wis_boxplots,
    build_wis_decomposition,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Forecast Evaluation Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600&family=Source+Sans+Pro:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Source Sans Pro', 'Helvetica Neue', Arial, sans-serif;
    color: #333333;
}
h1 {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-weight: 600 !important;
    color: #111111 !important;
    font-size: 2rem !important;
    border-bottom: 2px solid #111111;
    padding-bottom: 0.3rem;
    margin-bottom: 0.2rem;
}
h2, h3, h4, h5, h6 {
    font-family: 'Playfair Display', Georgia, serif !important;
    color: #111111 !important;
}
/* Section headings above tables get a teal tick to tie them to the accent */
h5 {
    font-size: 1.05rem !important;
    border-left: 3px solid #17B1BF;
    padding-left: 10px !important;
    margin-bottom: 0.4rem !important;
}
/* No styling on the plotly or dataframe containers. Both measure their own
   container and resize to it, so borders, padding or overflow rules there feed
   back into the resize and the figures either misalign or grow without bound. */

/* Expanders — "Models to include" and the About panels */
[data-testid="stExpander"] {
    border: 1px solid #e4e4e0 !important;
    border-radius: 6px !important;
    background: #ffffff;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
}
[data-testid="stExpander"] summary:hover {
    background: #f8f8f6;
}
/* Tab lists */
[data-baseweb="tab-list"] {
    gap: 0px !important;
    border-bottom: 2px solid #dddddd !important;
    margin-top: 0.5rem !important;
}
/* Outer hub tabs — large bold */
[data-baseweb="tab"] {
    font-family: 'Source Sans Pro', sans-serif !important;
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    color: #666666 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    padding: 12px 32px !important;
    letter-spacing: 0.01em !important;
    text-transform: none !important;
}
[data-baseweb="tab"] p,
[data-baseweb="tab"] span {
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    text-transform: none !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #111111 !important;
    border-bottom: 3px solid #17B1BF !important;
    background: transparent !important;
}
/* Inner content tabs — small uppercase */
[role="tabpanel"] [data-baseweb="tab"] {
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    padding: 8px 22px !important;
    letter-spacing: 0.03em !important;
    text-transform: uppercase !important;
}
[role="tabpanel"] [data-baseweb="tab"] p,
[role="tabpanel"] [data-baseweb="tab"] span {
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
}
/* Summary note box — used above the WIS and coverage plots */
.note-box {
    background: #f8f8f6;
    border: 1px solid #e4e4e0;
    border-left: 3px solid #17B1BF;
    border-radius: 4px;
    padding: 14px 18px;
    font-size: 0.95rem;
    line-height: 1.6;
    color: #444444;
}
.note-box code {
    background: #ecece9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 0.95em;
}
.note-box .note-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: #111111;
    margin-bottom: 8px;
}
.note-box p { margin: 0 !important; }
/* Second paragraph is the evaluation results — split off from the description
   with a hairline so the two are not read as one block of prose. */
.note-box p + p {
    margin-top: 11px !important;
    padding-top: 11px;
    border-top: 1px solid #e0e0dc;
}
/* Acknowledgements footer */
.ack-rule {
    border: none;
    border-top: 1px solid #e4e4e0;
    margin: 40px 0 20px;
}
.ack {
    font-size: 0.82rem;
    line-height: 1.65;
    color: #6a6a6a;
}
/* Two separate statements rather than one run-on line: the funding and
   contact details, then the AI-use declaration. Spaced, not ruled — a
   hairline here would read as a second footer. */
.ack p { margin: 0; }
.ack p + p { margin-top: 9px; }
.ack b {
    display: block;
    margin-bottom: 5px;
    font-size: 0.85rem;
    color: #333333;
    letter-spacing: 0.02em;
}
.ack a { color: #17B1BF; text-decoration: none; }
.ack a:hover { text-decoration: underline; }
.ack-logos { margin-top: 12px; }
/* Group label for the checkbox row that replaced the interval multiselect.
   Matches Streamlit's own widget labels, which a bare markdown line does not. */
.ctrl-label {
    font-size: 0.875rem;
    color: rgb(49, 51, 63);
    margin-bottom: -6px;
}
/* Interval checkboxes: size each column to its label rather than to an equal
   share of the row, so they pack like the horizontal radio above them. */
div[class*="st-key-pirow_"] [data-testid="stHorizontalBlock"] {
    gap: 0.9rem;
    flex-wrap: nowrap;
}
div[class*="st-key-pirow_"] [data-testid="stColumn"] {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("Forecast Evaluation Dashboard")

# ── Hub descriptions ───────────────────────────────────────────────────────────
_hub_descriptions = {
    "Flu Hospitalizations": (
        "This target tracks weekly incident influenza hospitalizations as reported through NHSN, "
        "evaluated at the national and state level with forecast horizons of 0–3 weeks ahead. "
        "Forecasts are submitted by modeling teams to the "
        "<a href='https://github.com/cdcepi/FluSight-forecast-hub' "
        "target='_blank' style='color:#17B1BF;'>CDC FluSight Forecast Hub</a>."
    ),
    "Flu ED Visits": (
        "This target tracks the weekly proportion of emergency department visits attributed to influenza, "
        "evaluated at the national and state level with forecast horizons of 0–3 weeks ahead. "
        "Forecasts are submitted by modeling teams to the "
        "<a href='https://github.com/cdcepi/FluSight-forecast-hub' "
        "target='_blank' style='color:#17B1BF;'>CDC FluSight Forecast Hub</a>."
    ),
    "COVID Hospitalizations": (
        "This target tracks weekly incident COVID-19 hospitalizations as reported through NHSN, "
        "evaluated at the national and state level with forecast horizons of 0–3 weeks ahead. "
        "Forecasts are submitted by modeling teams to the "
        "<a href='https://github.com/CDCgov/covid19-forecast-hub' "
        "target='_blank' style='color:#17B1BF;'>CDC COVID-19 Forecast Hub</a>."
    ),
    "Metrocast": (
        "This target tracks the percentage of emergency department visits attributed to influenza "
        "at the Health Service Area (HSA) level, providing sub-state geographic resolution "
        "with forecast horizons of 0–3 weeks ahead. "
        "Forecasts are submitted by modeling teams to the "
        "<a href='https://github.com/reichlab/flu-metrocast' "
        "target='_blank' style='color:#17B1BF;'>Reich Lab Flu Metrocast Hub</a>."
    ),
}


# ── Epistorm model filter ──────────────────────────────────────────────────────

# Which colour each model's label takes on the WIS tab. Presentation choices
# rather than facts about the models, so they live here and not in HubConfig:
# MIGHTE-Base is shown with the wider Epistorm set rather than the primary one,
# and MIGHTE-Linear joins that set without being an Epistorm submission.
_HIGHLIGHT_DEMOTE_TO_TEAL = {"MIGHTE-Base"}
# Teal models that are not Epistorm submissions. Empty now that MIGHTE-Linear
# is in the Epistorm list itself, but kept as the seam for the next one.
_HIGHLIGHT_TEAL_EXTRA     = []


def _highlight_groups(hub, all_models: list[str]) -> dict[str, str]:
    """Map model -> highlight colour for the WIS boxplot and table.

    Four groups, in precedence order so a model never lands in two:
      dark blue  the hub ensemble — the headline reference
      green      the baselines, including the one the WIS ratio divides by,
                 which sits at 1.0 by construction
      red        the hub's primary models, minus the above and the demoted
      teal       the remaining Epistorm models, plus the extras above

    References outrank entries: a baseline listed in default_models reads as a
    baseline, not as a primary model, which is why green comes before red.

    Intersected with all_models throughout, so a name that is configured but
    not yet submitting is simply absent rather than colouring a row that is
    not there.
    """
    available = set(all_models)
    blue = [m for m in hub_ensemble_models(hub) if m and m in available]
    blue_set = set(blue)

    # hub.baseline is included explicitly: it is what every ratio is taken
    # against, so it belongs here even if a hub's list were to omit it.
    green = [m for m in dict.fromkeys([*hub.baseline_models, hub.baseline])
             if m and m in available and m not in blue_set]
    green_set = set(green)

    red = [
        m for m in hub.default_models
        if m in available and m not in blue_set and m not in green_set
        and m not in _HIGHLIGHT_DEMOTE_TO_TEAL
    ]
    red_set = set(red)

    teal_candidates = list(dict.fromkeys(list(hub.epistorm_models) + _HIGHLIGHT_TEAL_EXTRA))
    teal = [
        m for m in teal_candidates
        if m in available and m not in red_set and m not in blue_set
        and m not in green_set
    ]

    colors = {m: HIGHLIGHT_RED for m in red}
    colors.update({m: HIGHLIGHT_TEAL for m in teal})
    colors.update({m: HIGHLIGHT_GREEN for m in green})
    colors.update({m: HIGHLIGHT_BLUE for m in blue})
    return colors


# Legend wording for each highlight colour, in the order a reader meets them:
# the two references first, then the two Epistorm tiers.
_HIGHLIGHT_LEGEND = [
    (HIGHLIGHT_BLUE,  "Hub ensemble"),
    (HIGHLIGHT_GREEN, "Baseline"),
    (HIGHLIGHT_RED,   "Epistorm primary"),
    (HIGHLIGHT_TEAL,  "Epistorm other"),
]


def _highlight_legend_html(colors: dict[str, str], models) -> str:
    """Key to the model-name colours, covering only the groups actually drawn.

    Keyed off the colours of the models in view rather than off the hub config:
    narrowing the selection, or the minimum-forecasts filter dropping a whole
    group, would otherwise leave a legend entry pointing at rows that are not
    on the chart. Returns "" when nothing is highlighted at all.

    Styled to match the axis labels it explains — bold italic for a highlighted
    group, plain grey for everything else.
    """
    drawn = [str(m) for m in models]
    shown = {colors.get(m) for m in drawn}
    parts = [
        f"<span style='color:{c};font-weight:700;font-style:italic'>{label}</span>"
        for c, label in _HIGHLIGHT_LEGEND if c in shown
    ]
    if not parts:
        return ""
    if any(colors.get(m) is None for m in drawn):
        parts.append("<span style='color:#aaaaaa'>all others</span>")
    sep = "<span style='color:#cccccc'> &nbsp;·&nbsp; </span>"
    return ("<div style='font-size:0.8rem;line-height:1.6;margin:-0.25rem 0 0.35rem'>"
            + sep.join(parts) + "</div>")


def _baseline_options(hub, available) -> list[str]:
    """Models offered as the reference baseline, hub's own first.

    Restricted to the models tagged as baselines, so the menu stays short and
    every entry is defensible as a reference. Intersected with what is actually
    scored in the current selection — a baseline that did not submit cannot be
    divided by.
    """
    seen = {str(m) for m in available}
    return [m for m in dict.fromkeys([hub.baseline, *hub.baseline_models])
            if m and m in seen]


def _epistorm_available(hub, all_models: list[str]) -> list[str]:
    """
    Epistorm models for this hub that actually appear in its model list.

    The lists are per-target and are intersected rather than used directly: the
    flu names do not exist in the COVID hub, and only a couple of them submit
    the flu ED-visits target at all.
    """
    available = set(all_models)
    return [m for m in hub.epistorm_models if m in available]


def _apply_epistorm(prefix: str, hub_label: str, options: list[str], epistorm: list[str]) -> None:
    """
    Tick exactly the Epistorm models when checked, clear everything when not.

    Runs as a checkbox callback, which Streamlit executes before the script
    reruns, so writing the widget keys here means the per-model checkboxes pick
    the new state up when they are created. Driving the real checkboxes rather
    than overriding the resulting list keeps the expander an honest view of what
    is plotted, and leaves the selection editable afterwards.
    """
    on = st.session_state.get(f"{prefix}_epistorm_{hub_label}", False)
    wanted = set(epistorm) if on else set()
    for model in options:
        st.session_state[f"{prefix}_chk_{hub_label}_{model}"] = model in wanted
    # The selection is no longer "all", so don't leave that box claiming it is.
    st.session_state[f"{prefix}_select_all_{hub_label}"] = False


def _apply_select_all(prefix: str, hub_label: str, options: list[str]) -> None:
    """
    Tick or clear every per-model checkbox to match 'Select all / none'.

    Needed because passing value=select_all to the per-model checkboxes does not
    work: Streamlit ignores a widget's value once its key holds state, so the
    control silently stopped doing anything after the first interaction. Writing
    the keys from a callback is what actually moves them.
    """
    on = st.session_state.get(f"{prefix}_select_all_{hub_label}", False)
    for model in options:
        st.session_state[f"{prefix}_chk_{hub_label}_{model}"] = on
    # Selecting all (or none) is not the Epistorm subset either.
    st.session_state[f"{prefix}_epistorm_{hub_label}"] = False


def _select_all_checkbox(prefix: str, hub_label: str, options: list[str], default: bool) -> bool:
    """'Select all / none' that actually drives the per-model checkboxes."""
    return st.checkbox(
        "Select all / none",
        value=default,
        key=f"{prefix}_select_all_{hub_label}",
        on_change=_apply_select_all,
        args=(prefix, hub_label, options),
    )


def _epistorm_checkbox(prefix: str, hub_label: str, options: list[str], epistorm: list[str]) -> None:
    """Checkbox restricting the selection to this hub's Epistorm models."""
    st.checkbox(
        "Select Epistorm models only" if epistorm
        else "Select Epistorm models only (none for this target)",
        value=False,
        key=f"{prefix}_epistorm_{hub_label}",
        on_change=_apply_epistorm,
        args=(prefix, hub_label, options, epistorm),
        disabled=not epistorm,
    )


def _apply_decomp_epistorm(key: str, options: list[str], epistorm: list[str],
                           fallback: list[str]) -> None:
    """
    Point the WIS-decomposition picker at the Epistorm models, or back.

    Runs as a checkbox callback, which Streamlit executes before the rerun, so
    writing the multiselect's key here is what the widget actually picks up.
    Unticking restores the default model rather than clearing: this picker
    drives a single chart, and an empty one leaves nothing on screen.
    """
    on = st.session_state.get(f"{key}_epistorm", False)
    st.session_state[key] = ([m for m in epistorm if m in options] if on
                             else list(fallback))


def _chart_model_picker(prefix: str, hub_label: str, options: list[str],
                        default: list[str], epistorm: list[str],
                        label: str = "Models to include") -> list[str]:
    """
    A 'Models to include' expander scoped to one chart rather than one tab.

    Same three controls and same layout as the tab-wide expanders — Epistorm
    only, select all / none, then a three-column grid of per-model boxes — so
    the two skill charts that carry their own picker are operated the same way
    as everything else on the page. They need one because neither is legible
    with ninety models on it, while the ranking and the overview table beside
    it still want the full set.

    Opens on `default` rather than on all or none. As in the coverage tab, the
    per-model `value` only applies on the first render: once a key holds state
    Streamlit ignores it, and the two checkboxes above drive the boxes through
    callbacks instead. Options that disappear when the scope or reference
    changes simply stop being drawn, so no selection has to be pruned.
    """
    options = list(options)
    default_set = {m for m in default if m in options}
    epi = [m for m in epistorm if m in options]
    with st.expander(label, expanded=False):
        _epistorm_checkbox(prefix, hub_label, options, epi)
        select_all = _select_all_checkbox(prefix, hub_label, options, False)
        cols = st.columns(3)
        picked = [
            m for i, m in enumerate(options)
            if cols[i % 3].checkbox(
                m,
                value=select_all or (not select_all and m in default_set),
                key=f"{prefix}_chk_{hub_label}_{m}",
            )
        ]
    return picked or [m for m in options if m in default_set] or options


def _mirror_to_top(echo_key: str, target_key: str) -> None:
    """
    Copy a duplicated picker's value onto the real control at the top of the tab.

    The WIS table sits several screens below the scope and date pickers, so the
    same two controls are repeated beside it. Streamlit will not take two
    widgets on one key, so the copy carries its own and hands the value back
    here; callbacks run before the rerun, which is why the control at the top
    picks it up on the next pass rather than a pass later.
    """
    st.session_state[target_key] = st.session_state[echo_key]


# ── Findings sentences for the note boxes ──────────────────────────────────────

def _note_box(description: str, findings: str = "") -> str:
    """The bordered note box: title, description, then the evaluation results."""
    body = f"<div class='note-title'>Summary</div><p>{description}</p>"
    if findings:
        body += f"<p>{findings}</p>"
    return f"<div class='note-box'>{body}</div>"


def _selection_label(scope: str, ref_dates: list[str], all_locations: bool, loc_name: str) -> str:
    """
    'the 2025-26 season (all locations)' — what the findings below actually cover.

    Named explicitly rather than left as "this selection" so a screenshot of the
    box still says which period and geography the numbers came from.
    """
    if scope == "Selected forecast date":
        when = f"forecast date {ref_dates[0]}" if ref_dates else "the selected forecast date"
    else:
        when = f"the {scope}"
    where = "all locations" if all_locations else loc_name
    return f"{when} ({where})"


def _fmt_value(v: float) -> str:
    """Counts and proportions share these tables, so pick decimals by magnitude."""
    if v is None or pd.isna(v):
        return "—"
    return f"{v:,.0f}" if abs(v) >= 10 else f"{v:,.3g}"


def _observed_findings(
    truth: pd.DataFrame,
    location: str,
    loc_name: str,
    unit_noun: str,
    all_locations: bool,
) -> str:
    """One sentence describing the observed series shown in 'Data only'.

    The forecast wording does not apply here — there is no model, no reference
    date and no projection — so this reports the latest observation and how it
    has moved over the last four weeks instead.
    """
    if all_locations:
        return "Showing observed data for all locations."
    if truth is None or truth.empty:
        return f"No observed data available for <b>{loc_name}</b>."

    t = truth[truth["location"] == location].dropna(subset=["value"])
    if t.empty:
        return f"No observed data available for <b>{loc_name}</b>."
    t = t.sort_values("date")

    latest = t.iloc[-1]
    noun = f" {unit_noun}" if unit_noun else ""
    when = pd.Timestamp(latest["date"]).strftime("%b %d, %Y")
    sentence = (f"Showing observed{noun} for <b>{loc_name}</b>. "
                f"The most recent week (<b>{when}</b>) is "
                f"<b>{_fmt_value(latest['value'])}</b>")

    # Four weeks back where the history allows it, so the sentence says which
    # way the series is moving rather than reporting a bare number.
    prior_date = pd.Timestamp(latest["date"]) - pd.Timedelta(weeks=4)
    prior = t[t["date"] == prior_date]
    if not prior.empty:
        was = float(prior["value"].iloc[0])
        if was:
            pct = (float(latest["value"]) - was) / was * 100
            direction = "up" if pct >= 0 else "down"
            sentence += (f", {direction} {abs(pct):.0f}% from four weeks earlier "
                         f"({_fmt_value(was)})")
    return sentence + "."


def _forecast_findings(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    location: str,
    loc_name: str,
    models: list[str],
    ensemble_model: Optional[str],
    ref_date: Optional[str],
    unit_noun: str = "",
    asof_truth: Optional[pd.DataFrame] = None,
) -> str:
    """
    Prose describing the data and one representative forecast on the fan chart.

    One model at a time by design. With a single model selected it describes that
    model; with several it falls back to the hub's ensemble, rather than listing
    every model or aggregating them — the chart already shows the spread, and a
    per-model rundown would grow without bound as models are added.

    The anchor is the last observation from *before* the reference date — strictly
    before, because horizon 0 targets the reference date itself, so that week's
    value is something the forecast is predicting rather than something it could
    have seen. Anchoring on the newest observation in the data instead would
    compare a projection against values that postdate it entirely.
    """
    bits: list[str] = []
    obs = truth[truth["location"] == location].sort_values("date") if not truth.empty else truth
    ref_ts = pd.Timestamp(ref_date) if ref_date else None

    anchor_value = anchor_date = None
    if not obs.empty and ref_ts is not None:
        prior = obs[obs["date"] < ref_ts]
        if not prior.empty:
            anchor_value = float(prior["value"].iloc[-1])
            anchor_date = prior["date"].iloc[-1]

    if forecasts.empty:
        return ""

    single = len(models) == 1
    target = models[0] if single else ensemble_model
    if not target:
        return ""

    df = forecasts[(forecasts["location"] == location) &
                   (forecasts["model"].astype(str) == target)]
    if df.empty:
        if not single:
            bits.append(f"<b>{target}</b> has no forecast for this date.")
        return " ".join(bits)

    wide = df.pivot_table(index="horizon", columns="output_type_id", values="value",
                          aggfunc="first", observed=True)
    if 0.5 not in wide.columns or 3 not in wide.index:
        bits.append(f"<b>{target}</b> does not forecast three weeks ahead for this date.")
        return " ".join(bits)

    made_on = f" made on <b>{ref_date}</b>" if ref_date else ""
    bits.append(f"Showing the <b>{target}</b> forecast{made_on} for <b>{loc_name}</b>.")

    median = float(wide.loc[3, 0.5])
    unit = f" {unit_noun}" if unit_noun else ""
    sentence = f"It projects <b>{_fmt_value(median)}</b>{unit} in three weeks"

    if 0.025 in wide.columns and 0.975 in wide.columns:
        lo, hi = float(wide.loc[3, 0.025]), float(wide.loc[3, 0.975])
        sentence += f" (95% interval {_fmt_value(lo)} to {_fmt_value(hi)})"
    if anchor_value:
        pct = (median - anchor_value) / anchor_value * 100
        direction = "an increase" if pct >= 0 else "a decrease"
        sentence += (f", {direction} of {abs(pct):.0f}% from the last observation "
                     f"({_fmt_value(anchor_value)})")
    bits.append(sentence + ".")

    # How much the anchor week has been revised since the forecast was made. The
    # caller passes asof_truth only when the as-of toggle is on, so this sentence
    # appears exactly when the vintage line is drawn.
    if (asof_truth is not None and not asof_truth.empty
            and anchor_value is not None and anchor_date is not None):
        then = asof_truth[(asof_truth["location"] == location)
                          & (asof_truth["date"] == anchor_date)]
        if not then.empty:
            was = float(then["value"].iloc[0])
            revised = f"At the time of this forecast that week read <b>{_fmt_value(was)}</b>"
            if was:
                pct = (anchor_value - was) / was * 100
                if abs(pct) < 0.05:
                    revised += "; it has not been revised since."
                else:
                    revised += (f"; it has since been revised to "
                                f"<b>{_fmt_value(anchor_value)}</b> ({pct:+.1f}%).")
            else:
                revised += f"; it now reads <b>{_fmt_value(anchor_value)}</b>."
            bits.append(revised)

    return " ".join(bits)


def _wis_findings(table: pd.DataFrame, selection: str) -> str:
    """One sentence describing what the WIS results for this selection actually show."""
    if table.empty:
        return ""

    n = len(table)
    better = int((table["Median WIS ratio"] < 1).sum())
    # Looked up by value, not position: the table is sorted by whichever column
    # the reader picked, so iloc[0] is no longer the best median ratio.
    best = table.loc[table["Median WIS ratio"].idxmin()]
    bits = [
        f"For {selection}, <b>{better} of {n}</b> "
        f"{'model has' if n == 1 else 'models have'} a median WIS ratio below 1."
    ]

    # Three decimals throughout, matching the table — rounding to two would show
    # a value as 1.00 while the text describes it as below the baseline.
    lead = (f"<b>{best['Model']}</b> has the lowest median ratio "
            f"({best['Median WIS ratio']:.3f})")
    pw = table["Pairwise rel. WIS"]
    if pw.notna().any():
        best_pw = table.loc[pw.idxmin()]
        if best_pw["Model"] == best["Model"]:
            lead += (f" and also the best pairwise relative WIS "
                     f"({best_pw['Pairwise rel. WIS']:.3f}).")
        else:
            lead += (f", while <b>{best_pw['Model']}</b> leads on pairwise relative WIS "
                     f"({best_pw['Pairwise rel. WIS']:.3f}).")
    else:
        lead += "."
    bits.append(lead)

    return " ".join(bits)


def _skill_findings(table: pd.DataFrame, reference: str, selection: str) -> str:
    """One sentence describing what the skill results for this selection show."""
    if table.empty or "Skill score" not in table.columns:
        return ""

    # Split by horizon repeats every model once per panel, so count distinct
    # models rather than rows, and lead with the best single figure.
    scored = table.dropna(subset=["Skill score"])
    if scored.empty:
        return ""
    n = scored["Model"].nunique()
    better = scored.loc[scored["Skill score"] > 0, "Model"].nunique()
    best = scored.loc[scored["Skill score"].idxmax()]

    bits = [
        f"For {selection}, <b>{better} of {n}</b> "
        f"{'model beats' if n == 1 else 'models beat'} <b>{reference}</b>."
    ]
    where = (f" at horizon {int(best['Horizon'])}"
             if "Horizon" in table.columns and pd.notna(best.get("Horizon")) else "")
    bits.append(f"<b>{best['Model']}</b> has the highest skill score "
                f"({best['Skill score']:.3f}){where}.")
    return " ".join(bits)


def _coverage_findings(table: pd.DataFrame, selection: str) -> str:
    """One sentence describing what the coverage results for this selection actually show."""
    if table.empty or "95% Coverage" not in table.columns:
        return ""

    n = len(table)
    best = table.iloc[0]                      # table arrives sorted by calibration error
    # Three decimals, as in the table: at two, a 0.9455 reads as 0.95 and appears
    # to contradict the sentence counting it as below nominal.
    bits = [
        f"For {selection}, <b>{best['Model']}</b> is the best calibrated overall "
        f"({best['50% Coverage']:.3f} at the 50% level, {best['95% Coverage']:.3f} at 95%)."
    ]

    # Counted against a 10-point tolerance rather than any deviation at all: a
    # model landing on 0.945 is a rounding hair from nominal, not miscalibrated.
    deviation = table["95% Coverage"] - 0.95
    off = deviation.abs() > 0.10
    n_off = int(off.sum())

    if not n_off:
        bits.append(f"All {n} are within 10 percentage points of nominal at the 95% level.")
    else:
        bits.append(f"<b>{n_off} of {n}</b> {'is' if n_off == 1 else 'are'} more than 10 "
                    f"percentage points off nominal at the 95% level.")

    return " ".join(bits)


# ── Per-hub dashboard ──────────────────────────────────────────────────────────

def render_hub(selected_hub_label: str) -> None:
    hub = HUB_CONFIGS[selected_hub_label]

    st.markdown(
        f"<p style='color:#666; font-size:0.88rem; margin-top:4px; margin-bottom:4px;'>"
        f"{_hub_descriptions.get(selected_hub_label, '')}</p>",
        unsafe_allow_html=True,
    )
    # Filled once the data is loaded, a few lines below. Always created, so the
    # element count ahead of st.tabs stays fixed and the tab selection survives
    # a rerun.
    freshness_slot = st.empty()

    # ── Load reference data ────────────────────────────────────────────────────
    with st.spinner("Loading reference data…"):
        locations_df = load_locations(selected_hub_label)
        all_models   = get_model_list(selected_hub_label)
        truth_df     = load_truth_data(selected_hub_label)

    # ── Data freshness ─────────────────────────────────────────────────────────
    # When the source last republished, not the date of the last data point —
    # those differ by weeks, and only the former says whether this is stale.
    _updated = observed_last_updated(selected_hub_label)
    if _updated is not None:
        freshness_slot.markdown(
            "<p style='color:#999; font-size:0.78rem; margin-top:0; margin-bottom:18px;'>"
            "Observed data last updated: <b>"
            + pd.Timestamp(_updated).strftime("%b %d, %Y")
            + "</b></p>",
            unsafe_allow_html=True,
        )

    loc_df       = locations_df.sort_values("location_name")
    loc_names    = loc_df["location_name"].tolist()
    loc_fips     = loc_df["location"].tolist()
    name_to_fips = dict(zip(loc_names, loc_fips))
    fips_to_name = dict(zip(loc_fips, loc_names))

    with st.spinner(""):
        eval_dates_pool = get_all_available_dates(selected_hub_label, all_models)

    _min_date = getattr(hub, "min_forecast_date", None)
    if _min_date:
        eval_dates_pool = [d for d in eval_dates_pool if d >= _min_date]

    def _season_label(d: str) -> str:
        ts = pd.Timestamp(d)
        start_yr = ts.year if ts.month >= 10 else ts.year - 1
        return f"{start_yr}-{str(start_yr + 1)[-2:]} season"

    season_dates: dict[str, list[str]] = {}
    for d in eval_dates_pool:
        ts = pd.Timestamp(d)
        if ts.month >= 10 or ts.month <= 5:
            label = _season_label(d)
            season_dates.setdefault(label, []).append(d)

    season_options = sorted(season_dates.keys(), reverse=True)

    # Reserve a fixed slot for the rate-limit warning *before* st.tabs below.
    # st.tabs tracks its active tab by element position on the client, so if the
    # number of elements preceding it changes between reruns, the tab widget is
    # remounted and the selection snaps back to the first tab. This container is
    # always created — whether or not the warning ends up inside it — which keeps
    # that position stable.
    rate_limit_slot = st.container()
    rl = check_github_rate_limit()
    if token_rejected():
        # Otherwise a stale token fails silently: every API call 401s and the
        # model and date lists quietly fall back to their defaults.
        rate_limit_slot.warning(
            "`GITHUB_TOKEN` was rejected by GitHub (401 Bad credentials) — it has expired or "
            "been revoked. Running unauthenticated at 60 calls/hour; replace the token to "
            "restore the higher limit."
        )
    elif rl and rl["remaining"] < 10:
        rate_limit_slot.warning(
            f"GitHub API: **{rl['remaining']}** / {rl['limit']} calls remaining. "
            f"Resets {rl['reset_at'].strftime('%H:%M')}. Set `GITHUB_TOKEN` to raise limit."
        )

    # ── Inner tabs ─────────────────────────────────────────────────────────────
    tab_forecast, tab_wis, tab_coverage, tab_skill = st.tabs([
        "Forecast Plots",
        "WIS Evaluation",
        "Coverage Calibration",
        "Forecast Skill",
    ])

    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 1 — Forecast Fan Chart
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_forecast:
        # Note box on the right, as on the WIS and coverage tabs. The five controls
        # sit in two rows inside the left column: on one row they squeezed the date
        # select into an ellipsis and wrapped the radio labels onto three lines.
        fc_controls, fc_note = st.columns([6, 5])
        with fc_controls:
            ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.3, 2.0])

            with ctrl1:
                # Keyed on the location code, not the display name — metrocast's
                # names are long and set upstream. Without a configured default,
                # metrocast landed on whatever sorted first alphabetically.
                _code_to_name = {code: name for name, code in name_to_fips.items()}
                default_loc_name = (
                    _code_to_name.get(hub.default_location)
                    or ("US" if "US" in loc_names else loc_names[0])
                )
                selected_loc_name = st.selectbox(
                    "Location",
                    options=loc_names,
                    index=loc_names.index(default_loc_name) if default_loc_name in loc_names else 0,
                    key=f"fc_location_{selected_hub_label}",
                )
                selected_location = name_to_fips[selected_loc_name]

            with ctrl2:
                available_dates = get_all_available_dates(selected_hub_label, all_models)
                if _min_date:
                    available_dates = [d for d in available_dates if d >= _min_date]
                if available_dates:
                    selected_forecast_date = st.selectbox(
                        "Forecast date",
                        options=list(reversed(available_dates)),
                        index=0,
                        key=f"fc_date_{selected_hub_label}",
                    )
                else:
                    selected_forecast_date = None
                    st.caption("No dates found.")

            with ctrl3:
                obs_window_label = st.radio(
                    "Historical window",
                    options=["1 mo", "3 mo", "6 mo", "12 mo", "All"],
                    index=1,
                    horizontal=True,
                    key=f"fc_obs_window_{selected_hub_label}",
                )
                obs_weeks = {"1 mo": 4, "3 mo": 13, "6 mo": 26, "12 mo": 52, "All": 520}[obs_window_label]

            ctrl4, ctrl5, ctrl6 = st.columns([1, 1, 1.3])
            with ctrl4:
                # "Geographic scope" rather than "View": the options are about how
                # many locations are drawn, and it echoes "Evaluation scope" on the
                # other two tabs. Plain "Locations" would collide with the
                # Location select sitting right beside it.
                view_mode = st.radio(
                    "Geographic scope",
                    options=["Single location", "All locations"],
                    horizontal=False,
                    key=f"fc_view_{selected_hub_label}",
                )

            with ctrl5:
                show_mode = st.radio(
                    "Show",
                    options=["Forecasts + data", "Data only"],
                    index=0,
                    horizontal=False,
                    key=f"fc_show_mode_{selected_hub_label}",
                )

            with ctrl6:
                # Hidden entirely where the option does not apply at all: on hubs
                # with no Delphi signal, and in "Data only", where a vintage of the
                # observed series has nothing to be "as of". Disabled rather than
                # hidden when only the current selection makes it unavailable, so
                # its absence is never mistaken for the feature not existing.
                if hub.delphi_signal and show_mode == "Forecasts + data":
                    # Gate on the submission Wednesday, which is what actually
                    # gets fetched, so the disabled state matches the data.
                    _asof_ok = (
                        selected_forecast_date is not None
                        and delphi_snapshot_date(selected_forecast_date) >= DELPHI_MIN_SNAPSHOT
                        and view_mode == "Single location"
                    )
                    _asof_checked = st.checkbox(
                        "Data as of forecast date",
                        value=False,
                        key=f"fc_asof_{selected_hub_label}",
                        disabled=not _asof_ok,
                    )
                    # A disabled checkbox still reports its last value, so the gate
                    # has to be applied to the result as well as to the widget.
                    show_asof = bool(_asof_checked and _asof_ok)
                    # Say why it is greyed out, so it doesn't read as broken. Only
                    # the date floor needs explaining; the all-locations case is
                    # self-evident from the control the user just changed.
                    if (not _asof_ok and view_mode == "Single location"
                            and selected_forecast_date is not None):
                        st.caption("Vintage data starts Nov 2024.")
                else:
                    show_asof = False

                # Outside the branch above: metrocast has no vintage feed, so the
                # as-of checkbox never renders there, but log scale still applies.
                log_y = st.checkbox(
                    "Log scale (y-axis)",
                    value=False,
                    key=f"fc_logy_{selected_hub_label}",
                )

            # Checkboxes rather than a chip multiselect so this matches the rest
            # of the panel, which is radios and checkboxes throughout. One per
            # band because they nest: "50% and 98% but not 90%" is reasonable.
            # "Median only" stays a separate box because unticking three to get
            # there was the complaint that prompted it; it greys the three out
            # rather than clearing them, so unticking restores the selection.
            st.markdown("<div class='ctrl-label'>Prediction intervals</div>",
                        unsafe_allow_html=True)
            # Read from session state, not from the widget below, which has not
            # been rendered yet this run. Streamlit reruns on toggle, so the
            # value is never more than one run stale.
            _median_only = st.session_state.get(f"fc_median_only_{selected_hub_label}", False)
            # st.columns gives every column an equal share of the row, so the
            # boxes sat as far apart as the row is wide however the weights were
            # tuned. The CSS on .st-key-pirow (see the style block) makes these
            # columns shrink to their labels instead, which is how the
            # horizontal radio above packs its options.
            with st.container(key=f"pirow_{selected_hub_label}"):
                _pi_cols = st.columns(4, gap="small")
            pi_levels = [
                lvl for i, lvl in enumerate((50, 90, 98))
                if _pi_cols[i].checkbox(
                    f"{lvl}%",
                    value=True,
                    key=f"fc_pi{lvl}_{selected_hub_label}",
                    disabled=_median_only,
                )
            ]
            median_only = _pi_cols[3].checkbox(
                "Median only",
                value=False,
                key=f"fc_median_only_{selected_hub_label}",
                help="Hide every interval without clearing the selection.",
            )
            if median_only:
                pi_levels = []

        # Zeros have no place on a log axis, so they are raised to this floor.
        # For admission counts the smallest real value is 1, which is log(1)=0 —
        # the natural baseline. The ED-visit and metrocast targets are
        # proportions and percentages, where a floor of 1 would sit above the
        # whole series, so the smallest positive observation is used instead.
        _pos = truth_df.loc[truth_df["value"] > 0, "value"] if not truth_df.empty else None
        log_floor = 1.0 if _pos is None or _pos.empty else min(1.0, float(_pos.min()))

        asof_df, asof_label = pd.DataFrame(), ""
        if show_asof:
            with st.spinner("Loading data vintage…"):
                asof_df = load_versioned_truth(
                    selected_hub_label,
                    selected_forecast_date,
                    "nation" if selected_location == "US" else "state",
                )
            if not asof_df.empty:
                # Label with the vintage actually served, not the date asked for:
                # when a week has no publication the API resolves to an earlier
                # one, and naming the forecast date would misstate the chart.
                asof_label = asof_df["report_time"].max().strftime("%b %d, %Y")
                if asof_df[asof_df["location"] == selected_location].empty:
                    st.caption(f"The {asof_label} data vintage has no rows for "
                               f"{selected_loc_name}.")
            else:
                # Never fail silently here. The checkbox stays ticked, so without
                # this the only feedback is that the chart does not change.
                st.warning(
                    "Could not load the data vintage: "
                    f"{delphi_last_error() or 'no data returned'}."
                )

        if show_mode == "Data only":
            fc_note_intro = "Observed data as it currently stands."
        else:
            fc_note_intro = (
                "The solid line is observed data up to the forecast date and the dashed line after "
                "it. Shaded bands are each model's 50%, 90% and 98% prediction intervals around its "
                "median."
            )
        with fc_note:
            fc_note_slot = st.empty()
        fc_note_slot.markdown(_note_box(fc_note_intro), unsafe_allow_html=True)

        has_forecast_dates = selected_forecast_date is not None

        # Taken from the hub config rather than matched against a list of known
        # ensemble names: the metrocast repo also carries a FluSight-ensemble
        # directory, so name-matching picked the wrong one there.
        _fc_ens_name = hub_ensemble_model(hub, selected_forecast_date)
        fc_ensemble = _fc_ens_name if _fc_ens_name in all_models else None
        fc_default_models = [fc_ensemble] if fc_ensemble else all_models[:1]
        fc_epistorm = _epistorm_available(hub, all_models)
        with st.expander("Models to include", expanded=False):
            _epistorm_checkbox("fc", selected_hub_label, all_models, fc_epistorm)
            fc_select_all = _select_all_checkbox("fc", selected_hub_label, all_models, False)
            ncols_fc = 3
            fc_chk_cols = st.columns(ncols_fc)
            selected_models = [
                m for i, m in enumerate(all_models)
                if fc_chk_cols[i % ncols_fc].checkbox(
                    m,
                    value=True if (not fc_select_all and m in fc_default_models) else fc_select_all,
                    key=f"fc_chk_{selected_hub_label}_{m}",
                )
            ]
        if not selected_models:
            selected_models = fc_default_models

        if show_mode == "Data only":
            fc_note_slot.markdown(
                _note_box(fc_note_intro + " " + _observed_findings(
                    truth_df, selected_location, selected_loc_name,
                    hub.unit_noun, view_mode != "Single location",
                )),
                unsafe_allow_html=True,
            )
            if view_mode == "Single location":
                obs_fig = build_observed_chart(
                    observed=truth_df,
                    location=selected_location,
                    location_name=selected_loc_name,
                    obs_weeks=obs_weeks,
                    y_label=hub.y_label,
                    asof_observed=asof_df,
                    asof_label=asof_label,
                    log_y=log_y,
                    log_floor=log_floor,
                )
                st.plotly_chart(obs_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                with st.spinner("Building all-locations panel…"):
                    obs_panel_fig = build_all_states_observed(
                        observed=truth_df,
                        locations_df=locations_df,
                        obs_weeks=obs_weeks,
                        panel_cols=hub.panel_cols,
                        panel_row_px=hub.panel_row_px,
                        panel_gap_px=hub.panel_gap_px,
                    )
                st.plotly_chart(obs_panel_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            if not has_forecast_dates:
                st.info("No forecast dates found — showing data only.")
                obs_fig = build_observed_chart(
                    observed=truth_df,
                    location=selected_location,
                    location_name=selected_loc_name,
                    obs_weeks=obs_weeks,
                    y_label=hub.y_label,
                    log_y=log_y,
                    log_floor=log_floor,
                )
                st.plotly_chart(obs_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                prog1 = st.empty()
                with st.spinner(""):
                    forecasts_df = load_forecasts_for_selection(
                        hub_label=selected_hub_label,
                        models=selected_models,
                        ref_dates=[selected_forecast_date],
                        progress_placeholder=prog1,
                    )

                if not forecasts_df.empty:
                    # The note reports the ensemble whenever more than one model is
                    # plotted, so fetch it even when it is not itself selected —
                    # one extra cached file read rather than no summary at all.
                    _fc_for_note = forecasts_df
                    if (fc_ensemble and len(selected_models) != 1
                            and fc_ensemble not in selected_models):
                        _ens = fetch_forecast(selected_hub_label, fc_ensemble,
                                              selected_forecast_date)
                        if not _ens.empty:
                            _fc_for_note = pd.concat([forecasts_df, _ens], ignore_index=True)

                    fc_note_slot.markdown(
                        _note_box(fc_note_intro, _forecast_findings(
                            _fc_for_note, truth_df, selected_location, selected_loc_name,
                            selected_models, fc_ensemble, selected_forecast_date,
                            hub.unit_noun, asof_df if show_asof else None,
                        )),
                        unsafe_allow_html=True,
                    )

                if forecasts_df.empty:
                    st.warning("No forecast data found — showing data only.")
                    obs_fig = build_observed_chart(
                        observed=truth_df,
                        location=selected_location,
                        location_name=selected_loc_name,
                        obs_weeks=obs_weeks,
                        y_label=hub.y_label,
                        log_y=log_y,
                        log_floor=log_floor,
                    )
                    st.plotly_chart(obs_fig, use_container_width=True, config={"displayModeBar": False})
                else:
                    if view_mode == "Single location":
                        fan_fig = build_fan_chart(
                            forecasts=forecasts_df,
                            observed=truth_df,
                            location=selected_location,
                            location_name=selected_loc_name,
                            selected_models=selected_models,
                            ref_date=selected_forecast_date,
                            obs_weeks=obs_weeks,
                            y_label=hub.y_label,
                            asof_observed=asof_df,
                            asof_label=asof_label,
                            pi_levels=pi_levels,
                            log_y=log_y,
                            log_floor=log_floor,
                        )
                        st.plotly_chart(fan_fig, use_container_width=True, config={"displayModeBar": False})
                    else:
                        with st.spinner("Building all-locations panel…"):
                            panel_fig = build_all_states_panel(
                                forecasts=forecasts_df,
                                observed=truth_df,
                                locations_df=locations_df,
                                selected_models=selected_models,
                                ref_date=selected_forecast_date,
                                obs_weeks=obs_weeks,
                                pi_levels=pi_levels,
                                panel_cols=hub.panel_cols,
                                panel_row_px=hub.panel_row_px,
                                panel_gap_px=hub.panel_gap_px,
                            )
                        st.plotly_chart(panel_fig, use_container_width=True, config={"displayModeBar": False})

        with st.expander("About this chart"):
            st.markdown(f"""
**Fan chart** shows **98%, 90%, and 50% prediction intervals** plus the **median line** for each
selected model on the chosen reference date.

Observed data is shown as a black line with filled dots up to the forecast date,
and open circles for subsequent weeks (data available after the forecast was submitted).

Target: `{hub.target}`
""")
            # Only describe the vintage overlay on hubs that actually offer it.
            if hub.delphi_signal:
                st.markdown(f"""
**Data as of forecast date** adds an orange line showing the observed series as it was
published on the Wednesday the forecast was submitted, before later revisions. The gap
between the two lines is the revision. Source: Delphi Epidata `{hub.delphi_source}` /
`{hub.delphi_signal}`.

Two caveats. The legend names the vintage that was actually served — if nothing was
published that Wednesday, the nearest earlier vintage is used. And the two lines can
come from different pipelines: the current line from the hub's target file plus the
preliminary feed where one applies, the vintage line from Delphi. They can differ
slightly even where nothing was revised, so read the shape rather than small constant
offsets. Vintages start 2024-11-19.
""")

    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 2 — WIS Evaluation
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_wis:
        # Selectors compressed into the left-hand columns, with the explanatory
        # text taking the freed space on the right so it sits above the boxplots.
        # wis_c3 is wider than the other control columns: it carries the
        # coverage checkbox, whose label states the rule and wrapped to
        # five lines at the old width.
        # Hoisted: the duplicate pickers beside the table further down need the
        # same options. get_all_available_dates is cached, but the branch below
        # only reached it when single-date scope happened to be selected.
        scope_options = ["Selected forecast date"] + season_options
        _wis_dates = get_all_available_dates(selected_hub_label, all_models)
        if _min_date:
            _wis_dates = [d for d in _wis_dates if d >= _min_date]
        wis_single_date = None

        wis_c1, wis_c2, wis_c3, wis_note = st.columns([1.4, 1.3, 2.2, 2.1])

        with wis_c1:
            wis_loc_options = ["All locations"] + loc_names
            wis_loc_name = st.selectbox(
                "Location",
                options=wis_loc_options,
                index=0,
                key=f"wis_location_{selected_hub_label}",
            )
            wis_all_locs = wis_loc_name == "All locations"
            wis_location = None if wis_all_locs else name_to_fips[wis_loc_name]

            # Options come from the hub model list rather than from the scores,
            # which do not exist yet at control time. A baseline that turns out
            # to have no rows in the current selection is reported below.
            _base_opts = _baseline_options(hub, all_models)
            wis_baseline = (
                st.selectbox(
                    "Baseline",
                    options=_base_opts,
                    key=f"wis_baseline_{selected_hub_label}",
                    help="Every ratio on this tab is taken against this model. "
                         "A baseline that submitted less often shrinks the "
                         "comparison to the tasks it covers.",
                )
                if len(_base_opts) > 1 else hub.baseline
            )

        with wis_c2:
            # index is passed only on the first run. The duplicate pickers by
            # the table write these same keys from their callback, and passing
            # a default as well makes Streamlit warn that the two disagree.
            _scope_key = f"wis_eval_scope_{selected_hub_label}"
            _date_key  = f"wis_single_date_{selected_hub_label}"
            _scope_kw = ({} if _scope_key in st.session_state
                         else {"index": 1 if len(scope_options) > 1 else 0})
            eval_scope = st.radio(
                "Evaluation scope",
                options=scope_options,
                key=_scope_key,
                **_scope_kw,
            )
            if eval_scope == "Selected forecast date":
                if _wis_dates:
                    _date_kw = {} if _date_key in st.session_state else {"index": 0}
                    wis_single_date = st.selectbox(
                        "Forecast date",
                        options=list(reversed(_wis_dates)),
                        key=_date_key,
                        **_date_kw,
                    )
                    eval_ref_dates = [wis_single_date]
                else:
                    eval_ref_dates = []
            else:
                eval_ref_dates = season_dates.get(eval_scope, [])

        with wis_c3:
            wis_by_horizon = st.checkbox("Split by horizon", value=True, key=f"wis_by_horizon_{selected_hub_label}")
            wis_log = st.checkbox("Log scale", value=False, key=f"wis_log_{selected_hub_label}")
            # Only offered where it does something: one point per location is
            # hoverable, a season's worth is a smear. Off by default because
            # the points include values past the whiskers, which stretches the
            # shared x-axis and squashes every box.
            _wis_single_date = len(eval_ref_dates) == 1
            wis_points = (
                st.checkbox(
                    "View scatter",
                    value=False,
                    key=f"wis_points_{selected_hub_label}",
                    help="Show one point per location. Hover for its name and "
                         "value; outliers will widen the x-axis.",
                )
                if _wis_single_date else False
            )
            wis_min_cov = st.checkbox(
                "Exclude models with fewer than 25% of the total number of forecasts",
                value=True,
                key=f"wis_min_cov_{selected_hub_label}",
            )

        # Written through a placeholder so the findings sentence can be appended
        # once the table below has been computed, without moving the box.
        wis_note_intro = (
            f"Models are evaluated by their WIS relative to the {wis_baseline}. A lower WIS "
            f"is better, and a WIS ratio below 1 indicates performance better than the baseline."
        )
        with wis_note:
            wis_note_slot = st.empty()
        wis_note_slot.markdown(_note_box(wis_note_intro), unsafe_allow_html=True)

        wis_models_options = [m for m in all_models if m != wis_baseline]
        # The baseline is excluded from the plot, so drop it from the Epistorm set
        # too — its WIS ratio is 1 by definition and it would just be a flat row.
        wis_epistorm = [m for m in _epistorm_available(hub, all_models) if m != wis_baseline]
        with st.expander("Models to include", expanded=False):
            _epistorm_checkbox("wis", selected_hub_label, wis_models_options, wis_epistorm)
            select_all = _select_all_checkbox("wis", selected_hub_label, wis_models_options, True)
            ncols = 3
            chk_cols = st.columns(ncols)
            wis_models_shown = [
                m for i, m in enumerate(wis_models_options)
                if chk_cols[i % ncols].checkbox(m, value=select_all, key=f"wis_chk_{selected_hub_label}_{m}")
            ]
        if not wis_models_shown:
            wis_models_shown = wis_models_options

        wis_colors = _highlight_groups(hub, all_models)

        if not eval_ref_dates:
            st.info("No forecast dates in the selected evaluation range.")
        else:
            # Precomputed scores turn this into a filter. Scoring at request time
            # means fetching every model's forecasts for the whole range and
            # pivoting them in one DataFrame, which needs gigabytes for a full
            # season and is what used to exhaust the memory limit when deployed.
            precomputed_wis = load_precomputed(selected_hub_label, "wis")

            if not precomputed_wis.empty:
                wis_results = filter_scores(
                    precomputed_wis,
                    ref_dates=eval_ref_dates,
                    location=wis_location,
                )
            else:
                wis_load_models = sorted(set(all_models) | {hub.baseline, wis_baseline})
                wis_cache_key = (selected_hub_label, tuple(wis_load_models), tuple(eval_ref_dates), wis_location)

                if st.session_state.get(f"_wis_cache_key_{selected_hub_label}") != wis_cache_key:
                    prog2 = st.empty()
                    with st.spinner(""):
                        fc_wis_raw = load_forecasts_for_selection(
                            hub_label=selected_hub_label,
                            models=wis_load_models,
                            ref_dates=eval_ref_dates,
                            progress_placeholder=prog2,
                        )
                    if not fc_wis_raw.empty:
                        fc_wis = fc_wis_raw.copy()
                        fc_wis["horizon"] = fc_wis["horizon"].astype(int)
                        if not wis_all_locs:
                            fc_wis = fc_wis[fc_wis["location"] == wis_location]
                        with st.spinner("Computing WIS scores…"):
                            wis_results = compute_wis(fc_wis, truth_df,
                                                      baseline_model=hub.baseline,
                                                      log_offset=hub.log_offset)
                        st.session_state[f"_wis_results_{selected_hub_label}"] = wis_results
                    else:
                        st.session_state[f"_wis_results_{selected_hub_label}"] = pd.DataFrame()
                    st.session_state[f"_wis_cache_key_{selected_hub_label}"] = wis_cache_key

                wis_results = st.session_state.get(f"_wis_results_{selected_hub_label}", pd.DataFrame())

            # One place to switch the reference. Both branches above produce a
            # table keyed to the hub's own baseline; this re-derives the ratio
            # columns, after which the plots, the table and both pairwise
            # columns follow without knowing anything changed.
            _rebased_empty = False
            if wis_baseline != hub.baseline and not wis_results.empty:
                _n_before = len(wis_results.drop_duplicates(subset=_TASK_KEYS))
                wis_results = rebaseline(wis_results, wis_baseline)
                _rebased_empty = wis_results.empty
                if not _rebased_empty:
                    _n_after = len(wis_results.drop_duplicates(subset=_TASK_KEYS))
                    if _n_after < _n_before:
                        st.caption(
                            f"Re-based on **{wis_baseline}**, which submitted "
                            f"{_n_after:,} of the {_n_before:,} forecast tasks in "
                            f"this selection. Every model below is scored on "
                            f"that subset."
                        )

            if _rebased_empty:
                st.warning(
                    f"**{wis_baseline}** has no scored forecasts in this "
                    f"selection, so there is nothing to take a ratio against. "
                    f"Pick another baseline or widen the evaluation scope."
                )
            elif wis_results.empty:
                # Every number on this tab is a ratio against the baseline, and
                # add_wis_ratio inner-joins on it, so a location the baseline
                # skipped drops out for *every* model. The generic message sent
                # us hunting for missing forecasts when the forecasts were fine
                # — name the real cause when the scores can prove it.
                _msg = ("No forecast data or no overlapping observations "
                        "for the evaluation range.")
                if wis_location is not None and not precomputed_wis.empty:
                    _base_rows = filter_scores(
                        precomputed_wis,
                        ref_dates=eval_ref_dates,
                        models=[wis_baseline],
                    )
                    _base_locs = set(_base_rows["location"].astype(str))
                    if _base_locs and str(wis_location) not in _base_locs:
                        _msg = (
                            f"No **{wis_baseline}** forecast covers {wis_loc_name} in "
                            f"this range, so no WIS ratio can be computed for it — "
                            f"every model is scored relative to that baseline. Other "
                            f"locations are unaffected, and the Coverage tab, which "
                            f"needs no baseline, still shows {wis_loc_name}."
                        )
                st.warning(_msg)
            else:
                plot_wis = wis_results[
                    (wis_results["model"] != wis_baseline) &
                    (wis_results["model"].isin(wis_models_shown))
                ].copy()

                # Coverage guard. Ranking is by median WIS ratio, which says
                # nothing about how much was forecast, so a model with a single
                # scored task lands near the top on one lucky week. The ensemble
                # is the yardstick because it submits on every task; counted as
                # distinct tasks across its renamed variants, so a hub that
                # renamed its ensemble mid-season still gets one full total.
                _TASK = ["location", "horizon", "reference_date", "target_end_date"]
                _ens_n = len(
                    wis_results[wis_results["model"].astype(str)
                                .isin([m for m in hub_ensemble_models(hub) if m])]
                    .drop_duplicates(subset=_TASK)
                )
                _counts = plot_wis.groupby("model", observed=True).size()
                _floor = int(_ens_n * 0.25)
                _thin = sorted(str(m) for m, n in _counts.items() if n < _floor)
                if wis_min_cov and _ens_n and _thin:
                    plot_wis = plot_wis[~plot_wis["model"].astype(str).isin(_thin)]

                _cap = (f"{plot_wis['model'].nunique()} models · "
                        f"{'all locations' if wis_all_locs else wis_loc_name}")
                if wis_min_cov and _ens_n and _thin:
                    _cap += f" · {len(_thin)} excluded"
                st.caption(_cap)
                st.markdown("##### Forecast WIS ratio")
                # Both sit with the chart rather than in the control column
                # at the top: they change only this figure, and are read
                # against the axis and the markers they act on. They stay two
                # switches — the sort is useful without the circles, and the
                # circles without resorting the panels.
                wis_order = st.radio(
                    "Order models by",
                    options=["Median WIS ratio", "Pairwise relative WIS"],
                    key=f"wis_order_{selected_hub_label}",
                    horizontal=True,
                )
                wis_pairwise = st.checkbox(
                    "Overlay pairwise relative WIS",
                    value=False,
                    key=f"wis_pairwise_{selected_hub_label}",
                )
                # Above the chart, not below: the figure runs to several
                # thousand pixels, so a key at the foot would be nowhere near
                # the names it explains.
                _legend = _highlight_legend_html(
                    wis_colors, plot_wis["model"].unique())
                if _legend:
                    st.markdown(_legend, unsafe_allow_html=True)
                wis_fig = build_wis_boxplots(
                    plot_wis,
                    highlight_colors=wis_colors,
                    location_names=dict(zip(loc_fips, loc_names)),
                    show_points=wis_points,
                    log_scale=wis_log,
                    by_horizon=wis_by_horizon,
                    baseline_label=wis_baseline,
                    # Passed as a function, not a precomputed mapping: each
                    # panel is one horizon and gets its own figure, derived
                    # from exactly the rows that panel draws. Always supplied;
                    # the two flags below decide whether it is actually called.
                    pairwise_fn=pairwise_relative_wis,
                    show_pairwise=wis_pairwise,
                    order_by=("pairwise" if wis_order.startswith("Pairwise")
                              else "median"),
                )
                st.plotly_chart(wis_fig, use_container_width=True, config={"displayModeBar": False})
                if wis_pairwise:
                    st.caption(
                        "● Pairwise relative WIS for that model over the rows in "
                        "its own panel — a single figure per model, on the same "
                        "baseline-relative scale as the boxes."
                    )

                # ── WIS decomposition ──────────────────────────────────────
                # This chart carries its own location and forecast-date
                # selectors. The page selectors sit a screenful up, and the
                # decomposition needs a single location regardless: WIS is in
                # the units of the outcome, so pooling locations weights them
                # by size and the bars would show little but the big states.
                st.markdown("##### WIS decomposition")
                _dec_base = precomputed_wis if not precomputed_wis.empty else plot_wis
                if not set(WIS_DECOMP_COLS).issubset(_dec_base.columns):
                    # The columns arrived with this feature; scores built before
                    # it do not carry them and the action has to run once.
                    st.info(
                        "The decomposition needs score columns added after the "
                        "current `precomputed/` files were built. Re-run the "
                        "**Update precomputed scores** action and it will appear."
                    )
                else:
                    st.markdown(
                        "<p style='color:#666; font-size:0.86rem; margin:-6px 0 10px;'>"
                        "WIS splits into the width of a model's intervals and the two "
                        "ways it can miss. Two models can score alike for opposite "
                        "reasons — one too wide, one confidently wrong — and the "
                        "segments below add back to the total. Compare models at a "
                        "single location, or one model across every location — one "
                        "forecast date at a time either way, because WIS is measured "
                        "in the units of the outcome and pooling dates or places "
                        "weights them by size.</p>",
                        unsafe_allow_html=True,
                    )
                    _DEC_BY_MODEL = "Models at one location"
                    _DEC_BY_LOC   = "Locations for one model"
                    # The page cannot offer the by-location view without the
                    # precomputed table: the fallback path scores only the one
                    # location the page selector asked for.
                    _dec_mode = (st.radio(
                        "Compare", options=[_DEC_BY_MODEL, _DEC_BY_LOC],
                        horizontal=True, label_visibility="collapsed",
                        key=f"wis_decomp_mode_{selected_hub_label}",
                    ) if not precomputed_wis.empty else _DEC_BY_MODEL)

                    if _dec_mode == _DEC_BY_LOC:
                        lc1, lc2, lc3 = st.columns([1.8, 1.2, 1.2])
                        _loc_dates = sorted(
                            pd.to_datetime(precomputed_wis["reference_date"])
                              .dt.strftime("%Y-%m-%d").unique(),
                            reverse=True,
                        )
                        if _min_date:
                            _loc_dates = [d for d in _loc_dates if d >= _min_date]
                        with lc2:
                            loc_date = st.selectbox(
                                "Forecast date", options=_loc_dates, index=0,
                                key=f"wis_decomp_loc_date_{selected_hub_label}",
                            )
                        _loc_df = filter_scores(precomputed_wis, ref_dates=[loc_date])
                        _loc_models = sorted(_loc_df["model"].astype(str).unique())
                        _loc_ens = hub_ensemble_model(hub, loc_date)
                        with lc1:
                            loc_model = st.selectbox(
                                "Model", options=_loc_models,
                                index=(_loc_models.index(_loc_ens)
                                       if _loc_ens in _loc_models else 0),
                                key=f"wis_decomp_loc_model_{selected_hub_label}",
                            )
                        _loc_df = _loc_df[_loc_df["model"].astype(str) == loc_model]
                        # One panel, so the horizon is picked rather than
                        # faceted: 50-odd locations across four rows is a chart
                        # several screens tall and no longer a single view.
                        _h_vals = sorted(int(h) for h in _loc_df["horizon"].unique())
                        _h_opts = ["All horizons (mean)"] + [
                            f"{h} week{'s' if h != 1 else ''}" for h in _h_vals]
                        with lc3:
                            loc_h = st.selectbox(
                                "Horizon", options=_h_opts, index=0,
                                key=f"wis_decomp_loc_h_{selected_hub_label}",
                            )
                        if loc_h != _h_opts[0]:
                            _loc_df = _loc_df[_loc_df["horizon"].astype(int)
                                              == _h_vals[_h_opts.index(loc_h) - 1]]
                        loc_share = st.checkbox(
                            "Scale every location to its own total",
                            value=True,
                            key=f"wis_decomp_loc_share_{selected_hub_label}",
                            help="WIS carries the units of the outcome, so raw "
                                 "bars rank locations by size and the big "
                                 "states swamp the rest. Scaling each to its "
                                 "own total compares how the model misses "
                                 "rather than how much.",
                        )
                        if _loc_df.empty:
                            st.info(f"No scores for {loc_model} on {loc_date}.")
                        else:
                            # Above the chart, not below it. Trailing the chart
                            # put this line flush against the next section's
                            # heading, where it read as a subtitle for the WIS
                            # Overview Table and appeared to date-stamp a table
                            # that actually spans the whole selected season.
                            st.caption(
                                f"{_loc_df['location'].nunique()} locations · "
                                f"{loc_model} · {loc_date} · {loc_h.lower()}"
                            )
                            st.plotly_chart(
                                build_wis_decomposition(
                                    _loc_df,
                                    by_horizon=False,
                                    group_col="location",
                                    label_map=fips_to_name,
                                    normalize=loc_share,
                                    value_label=(
                                        "Share of WIS" if loc_share
                                        else ("Mean WIS" if loc_h == _h_opts[0]
                                              else "WIS")),
                                ),
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )
                    else:
                        dec_c1, dec_c2, dec_c3 = st.columns([1.2, 1.2, 2.6])

                        if precomputed_wis.empty:
                            # Nothing to re-slice, so the chart follows the page
                            # selectors instead of carrying its own.
                            _dec_df = pd.DataFrame() if wis_all_locs else plot_wis
                            _dec_label = _selection_label(
                                eval_scope, eval_ref_dates, wis_all_locs, wis_loc_name)
                        else:
                            with dec_c1:
                                _dec_loc_idx = (
                                    loc_names.index(wis_loc_name)
                                    if not wis_all_locs and wis_loc_name in loc_names
                                    else (loc_names.index("US") if "US" in loc_names else 0)
                                )
                                dec_loc_name = st.selectbox(
                                    "Location",
                                    options=loc_names,
                                    index=_dec_loc_idx,
                                    key=f"wis_decomp_loc_{selected_hub_label}",
                                )
                            with dec_c2:
                                _dec_dates = sorted(
                                    pd.to_datetime(precomputed_wis["reference_date"])
                                      .dt.strftime("%Y-%m-%d").unique(),
                                    reverse=True,
                                )
                                if _min_date:
                                    _dec_dates = [d for d in _dec_dates if d >= _min_date]
                                _dec_date_idx = (
                                    _dec_dates.index(eval_ref_dates[0])
                                    if len(eval_ref_dates) == 1
                                    and eval_ref_dates[0] in _dec_dates
                                    else 0
                                )
                                dec_date = st.selectbox(
                                    "Forecast date",
                                    options=_dec_dates,
                                    index=_dec_date_idx,
                                    key=f"wis_decomp_date_{selected_hub_label}",
                                )
                            _dec_df = filter_scores(
                                precomputed_wis,
                                ref_dates=[dec_date],
                                location=name_to_fips[dec_loc_name],
                            )
                            _dec_df = _dec_df[_dec_df["model"] != wis_baseline]
                            _dec_label = f"{dec_date} · {dec_loc_name}"

                        # One model by default: every model at once is 50+ stacked
                        # bars per panel, which is unreadable and buries the
                        # comparison the chart exists to make.
                        _dec_options = (sorted(_dec_df["model"].astype(str).unique())
                                        if not _dec_df.empty else [])
                        _dec_ens = hub_ensemble_model(
                            hub, dec_date if not precomputed_wis.empty else None)
                        _dec_default = ([_dec_ens] if _dec_ens in _dec_options
                                        else _dec_options[:1])
                        # Changing location or date changes which models have a
                        # score, and a stale selection would otherwise raise.
                        _dec_key = f"wis_decomp_models_{selected_hub_label}"
                        if _dec_key in st.session_state:
                            _kept = [m for m in st.session_state[_dec_key]
                                     if m in _dec_options]
                            st.session_state[_dec_key] = _kept or _dec_default
                            # Passing `default` as well as a session-state value
                            # makes Streamlit warn about the two disagreeing.
                            _dec_kwargs = {}
                        else:
                            _dec_kwargs = {"default": _dec_default}
                        _dec_epi = [m for m in wis_epistorm if m in _dec_options]
                        with dec_c3:
                            dec_models = st.multiselect(
                                "Models to decompose",
                                options=_dec_options,
                                key=_dec_key,
                                placeholder="Choose at least one model",
                                **_dec_kwargs,
                            )
                            st.checkbox(
                                "Select Epistorm models only" if _dec_epi
                                else "Select Epistorm models only (none scored here)",
                                value=False,
                                key=f"{_dec_key}_epistorm",
                                on_change=_apply_decomp_epistorm,
                                args=(_dec_key, _dec_options, _dec_epi, _dec_default),
                                disabled=not _dec_epi,
                            )
                        if _dec_df.empty:
                            st.info(f"No scores for {_dec_label}.")
                        elif dec_models:
                            decomp_fig = build_wis_decomposition(
                                _dec_df[_dec_df["model"].astype(str).isin(dec_models)],
                                highlight_colors=wis_colors,
                                by_horizon=wis_by_horizon,
                                # One location and one date means one score per
                                # model and horizon, so nothing is averaged until
                                # the horizons are pooled.
                                value_label="WIS" if wis_by_horizon else "Mean WIS",
                            )
                            st.plotly_chart(decomp_fig, use_container_width=True,
                                            config={"displayModeBar": False})
                        else:
                            st.caption("Select a model to see its decomposition.")

                # Read before the widget is drawn, because the table has to
                # exist to build the note box above it. Streamlit has already
                # put last run's choice in session_state by now, so the table
                # and the selectbox further down always agree.
                _sort_key = f"wis_sort_{selected_hub_label}"
                wis_table = summarize_wis(
                    plot_wis,
                    sort_by=st.session_state.get(_sort_key, WIS_DEFAULT_SORT),
                )
                if not wis_table.empty:
                    _findings = _wis_findings(
                        wis_table,
                        _selection_label(eval_scope, eval_ref_dates, wis_all_locs, wis_loc_name),
                    )
                    wis_note_slot.markdown(_note_box(wis_note_intro, _findings),
                                           unsafe_allow_html=True)
                    st.markdown("##### WIS Overview Table")
                    # The real pickers are several screens up. These carry their
                    # own keys and hand the value back through _mirror_to_top,
                    # and sit *below* the heading so it is unambiguous that they
                    # belong to the table rather than to the chart above it.
                    _echo_scope = f"wis_scope_echo_{selected_hub_label}"
                    _echo_date  = f"wis_date_echo_{selected_hub_label}"
                    # Written before the widget exists this run, not passed as
                    # index: that is what keeps the copy in step with the top
                    # control without Streamlit warning that a default and a
                    # session value disagree.
                    st.session_state[_echo_scope] = eval_scope
                    _e1, _e2, _e3 = st.columns([1.4, 1.4, 2.2])
                    with _e1:
                        st.selectbox(
                            "Evaluation scope",
                            options=scope_options,
                            key=_echo_scope,
                            on_change=_mirror_to_top,
                            args=(_echo_scope, f"wis_eval_scope_{selected_hub_label}"),
                        )
                    if eval_scope == "Selected forecast date" and wis_single_date:
                        st.session_state[_echo_date] = wis_single_date
                        with _e2:
                            st.selectbox(
                                "Forecast date",
                                options=list(reversed(_wis_dates)),
                                key=_echo_date,
                                on_change=_mirror_to_top,
                                args=(_echo_date,
                                      f"wis_single_date_{selected_hub_label}"),
                            )
                    # Sorting server-side rather than leaving it to the column
                    # headers: st.dataframe's own sort happens in the browser
                    # and is not reported back, so Rank could not follow it.
                    # Here the chosen column drives both the order and Rank.
                    _sort_opts = [c for c in wis_table.columns
                                  if c in WIS_SORT_ASCENDING]
                    # A stale choice from a selection that had the log column
                    # would otherwise be a value absent from options.
                    if st.session_state.get(_sort_key) not in _sort_opts:
                        st.session_state[_sort_key] = WIS_DEFAULT_SORT
                    with _e3:
                        st.selectbox("Sort by", options=_sort_opts,
                                     key=_sort_key)

                    # Same models the boxplot picks out, styled to match. Number
                    # formatting moves into the Styler because column_config
                    # formats are not applied to a styled frame.
                    def _style_highlight(row):
                        colour = wis_colors.get(row["Model"])
                        css = f"color: {colour}; font-weight: 700" if colour else ""
                        return [css] * len(row)

                    # Constrained to the left two thirds — six narrow columns
                    # stretched across the full page left a lot of dead space.
                    wis_table_col, _ = st.columns([2, 1])
                    # Filtered to the columns actually present: the log-scale
                    # pairwise column is absent from scores built before it
                    # existed, and Styler.format raises on a key it cannot find.
                    _wis_fmt = {k: v for k, v in {
                        "Rank":                    "{:.0f}",
                        "Median WIS ratio":        "{:.3f}",
                        "Pairwise rel. WIS":       "{:.3f}",
                        "Pairwise rel. WIS (log)": "{:.3f}",
                        "Beats baseline":          "{:.1f}%",
                        "Forecasts":               "{:,.0f}",
                    }.items() if k in wis_table.columns}
                    with wis_table_col:
                        st.dataframe(
                            wis_table.style
                            .apply(_style_highlight, axis=1)
                            .format(_wis_fmt, na_rep="—"),
                            use_container_width=True,
                            hide_index=True,
                        )

        with st.expander("About WIS ratio"):
            st.markdown(f"""
**Weighted Interval Score (WIS)** measures forecast accuracy combining sharpness and calibration.

**WIS ratio** = model WIS ÷ {wis_baseline} WIS.
- Ratio **< 1** → better than baseline
- Ratio **> 1** → worse than baseline
- Dotted line marks ratio = 1.0

Each panel shows one forecast horizon (0–3 weeks ahead). The plot's vertical order follows the
**Order models by** control above it, and the table's follows its own **Sort by** box, both
best-first. Model names are colour-coded in both the plot and the summary table: **dark blue**
for the hub ensemble, **green** for baselines, **red** for Epistorm's primary submissions and
**teal** for its remaining ones. `{wis_baseline}` itself is not plotted — its ratio is 1.0 on
every task by construction — so the green rows are the other hub baselines.

##### Summary table columns

**Rank** — position in the column the table is currently sorted by, counting best first, so it
changes with **Sort by**. Models level on that column share a rank, and one the column has no
value for is left unranked.

**Median WIS ratio** — the middle WIS ratio across every forecast the model made in the
selected range. Robust to outliers, and the default sort.

**Pairwise rel. WIS** — a like-for-like comparison against the other selected models, with
`{wis_baseline}` fixed at 1.0. For each pair of models it takes only the forecast tasks
*both* submitted, divides their mean WIS, then takes the geometric mean of those ratios
across all opponents and rescales so the baseline reads 1.0.

This matters because the other columns compare each model only to the baseline, over
whatever forecasts that model happened to make — and models cover very different amounts of
ground. In this hub no single forecast task was submitted by every model, so a plain average
ranks a model scored on a few hundred forecasts against one scored on thousands. Pairwise
comparison avoids that: every pair is judged on its own shared tasks, so a model with sparse
coverage no longer gets credit for having picked an easier slice. Expect it to disagree with
the median ratio — when it does, the pairwise value is the more trustworthy of the two.

**Pairwise rel. WIS (log)** — the same pairwise comparison, but run on forecasts and
observations transformed by `log({hub.log_offset:g} + x)` before scoring. On the natural scale WIS is an
absolute error, so peak weeks and high-count locations dominate a model's average; on the log
scale it is closer to a relative error, and a miss counts the same whether the level is high
or low. Expect the two to disagree where a model is strong at the peak and weak in the
off-season, or vice versa. The offset sets where the transform stops bending and goes roughly
linear, so it is matched to the target: 1 for admission counts, 0.001 for the ED-visit
proportion and percentage targets, where a +1 would swamp the data and leave the log scale
all but linear across its whole range.

Two caveats. Both are **relative to the current selection**, so adding or removing models can
shift the numbers; and they are unstable for very small selections, since there are few
opponents to average over.

**Beats baseline** — the share of that model's individual forecasts that scored better than
the baseline. A model can post a strong median yet win only slightly more than half its
forecasts.

**Forecasts** — how many model-location-horizon-date combinations went into the row. Worth
checking before trusting any ranking: a low count means the model joined late, submits
intermittently, or covers only a few locations.
""")

    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 3 — Coverage Calibration
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_coverage:
        # Same shape as the WIS tab: selectors squeezed left, explanation on the
        # right so it sits above the plot.
        cov_c1, cov_c2, cov_c3, cov_note = st.columns([1.3, 1.5, 0.9, 3.3])

        with cov_c1:
            cov_loc_options = ["All locations"] + loc_names
            cov_loc_name = st.selectbox(
                "Location",
                options=cov_loc_options,
                index=0,
                key=f"cov_location_{selected_hub_label}",
            )
            cov_all_locs = cov_loc_name == "All locations"
            cov_location = None if cov_all_locs else name_to_fips[cov_loc_name]

        with cov_c2:
            cov_scope_options = ["Selected forecast date"] + season_options
            cov_default_idx = 1 if len(cov_scope_options) > 1 else 0
            cov_eval_scope = st.radio(
                "Evaluation scope",
                options=cov_scope_options,
                index=cov_default_idx,
                key=f"cov_eval_scope_{selected_hub_label}",
            )
            if cov_eval_scope == "Selected forecast date":
                _cov_dates = get_all_available_dates(selected_hub_label, all_models)
                if _min_date:
                    _cov_dates = [d for d in _cov_dates if d >= _min_date]
                if _cov_dates:
                    cov_single_date = st.selectbox(
                        "Forecast date",
                        options=list(reversed(_cov_dates)),
                        index=0,
                        key=f"cov_single_date_{selected_hub_label}",
                    )
                    cov_eval_ref_dates = [cov_single_date]
                else:
                    cov_eval_ref_dates = []
            else:
                cov_eval_ref_dates = season_dates.get(cov_eval_scope, [])

        with cov_c3:
            cov_by_horizon = st.checkbox("Split by horizon", value=False, key=f"cov_by_horizon_{selected_hub_label}")

        # Placeholder, as on the WIS tab, so the findings sentence can be appended
        # after the table is computed.
        cov_note_intro = (
            "Prediction interval coverage is the share of observations that fell inside a "
            "model's prediction interval. A well calibrated model tracks the diagonal "
            "(about 0.50 for the 50% coverage and 0.95 for the 95% coverage). <b>Above</b> "
            "the diagonal means intervals are too wide (underconfident); <b>below</b> means "
            "too narrow (overconfident)."
        )
        with cov_note:
            cov_note_slot = st.empty()
        cov_note_slot.markdown(_note_box(cov_note_intro), unsafe_allow_html=True)

        cov_models_options = [m for m in all_models]
        cov_default = [m for m in hub.default_models if m in all_models]
        cov_epistorm = _epistorm_available(hub, all_models)
        with st.expander("Models to include", expanded=False):
            _epistorm_checkbox("cov", selected_hub_label, cov_models_options, cov_epistorm)
            cov_select_all = _select_all_checkbox("cov", selected_hub_label, cov_models_options, False)
            ncols_cov = 3
            cov_chk_cols = st.columns(ncols_cov)
            cov_models = [
                m for i, m in enumerate(cov_models_options)
                if cov_chk_cols[i % ncols_cov].checkbox(
                    m,
                    value=True if (not cov_select_all and m in cov_default) else cov_select_all,
                    key=f"cov_chk_{selected_hub_label}_{m}",
                )
            ]
        if not cov_models:
            cov_models = cov_default

        if not cov_eval_ref_dates:
            st.info("No forecast dates in the selected evaluation range.")
        else:
            precomputed_cov = load_precomputed(selected_hub_label, "coverage")

            if not precomputed_cov.empty:
                cov_results = filter_scores(
                    precomputed_cov,
                    ref_dates=cov_eval_ref_dates,
                    location=cov_location,
                    models=cov_models,
                )
            else:
                prog3 = st.empty()
                with st.spinner(""):
                    fc_cov_raw = load_forecasts_for_selection(
                        hub_label=selected_hub_label,
                        models=cov_models,
                        ref_dates=cov_eval_ref_dates,
                        progress_placeholder=prog3,
                    )

                if fc_cov_raw.empty:
                    cov_results = pd.DataFrame()
                else:
                    fc_cov = fc_cov_raw.copy()
                    fc_cov["horizon"] = fc_cov["horizon"].astype(int)
                    if not cov_all_locs:
                        fc_cov = fc_cov[fc_cov["location"] == cov_location]

                    with st.spinner("Computing coverage…"):
                        cov_results = compute_coverage(fc_cov, truth_df)

            if cov_results.empty:
                st.warning("Could not compute coverage — no overlapping forecasts and observations.")
            else:
                cov_table = summarize_coverage(cov_results)
                if not cov_table.empty:
                    _cov_findings = _coverage_findings(
                        cov_table,
                        _selection_label(cov_eval_scope, cov_eval_ref_dates,
                                         cov_all_locs, cov_loc_name),
                    )
                    cov_note_slot.markdown(_note_box(cov_note_intro, _cov_findings),
                                           unsafe_allow_html=True)
                cov_plot_col, cov_table_col = st.columns([1.55, 1])

                with cov_plot_col:
                    st.markdown("##### Forecast Coverage")
                    cov_fig = build_coverage_calibration(cov_results, cov_models, by_horizon=cov_by_horizon)
                    st.plotly_chart(cov_fig, use_container_width=False, config={"displayModeBar": False})

                with cov_table_col:
                    if not cov_table.empty:
                        st.markdown("##### Coverage Overview Table")
                        # Highlighting only earns its keep when there is something to
                        # contrast against: if the table holds nothing but the default
                        # models, colouring every row teal says nothing.
                        _cov_defaults = set(cov_default)
                        _cov_shown = set(cov_table["Model"].astype(str))
                        _cov_hl = _cov_defaults if (_cov_shown - _cov_defaults) else set()

                        def _style_cov_highlight(row):
                            css = f"color: {TEAL}; font-weight: 700" if row["Model"] in _cov_hl else ""
                            return [css] * len(row)

                        st.dataframe(
                            cov_table.style
                            .apply(_style_cov_highlight, axis=1)
                            .format({
                                "50% Coverage": "{:.3f}",
                                "95% Coverage": "{:.3f}",
                                "Forecasts":    "{:,.0f}",
                            }, na_rep="—"),
                            use_container_width=True,
                            hide_index=True,
                        )

        with st.expander("About coverage calibration"):
            st.markdown("""
A **perfectly calibrated** model's empirical coverage follows the diagonal **y = x** line.

- Points **above** the diagonal → intervals too wide (underconfident)
- Points **below** the diagonal → intervals too narrow (overconfident)

Coverage is averaged across all horizons and locations in the selected evaluation range.

##### Summary table

**Ranking.** Rows are ordered by **mean absolute calibration error**: for each of the eleven
prediction intervals, the gap between the model's empirical coverage and the nominal level is
measured, the absolute values are averaged, and the smallest average ranks first. So rank 1 is
the best calibrated model overall, not the model with the highest coverage.

Two consequences worth keeping in mind. The ranking uses **all eleven intervals**, not just the
50% and 95% shown as columns — a model can be ranked above another whose two visible numbers
look better. And it is **direction-blind**: being 10 points too wide and 10 points too narrow
score identically, even though overconfidence is usually the more costly error. Read the plot
alongside the ranking to see which way a model misses.

**50% Coverage / 95% Coverage** — empirical coverage at those two prediction intervals.
Compare against 0.50 and 0.95.

**Forecasts** — how many model-location-horizon-date combinations went into the row. A low
count means sparse coverage, so treat that row's position with caution.
""")


    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 4 — Forecast Skill
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_skill:
        # Same shape as the other evaluation tabs: controls squeezed left,
        # explanation on the right so it sits above the figures.
        sk_c1, sk_c2, sk_c3, sk_note = st.columns([1.4, 1.4, 1.5, 2.7])

        with sk_c1:
            sk_loc_name = st.selectbox(
                "Location",
                options=["All locations"] + loc_names,
                index=0,
                key=f"sk_location_{selected_hub_label}",
            )
            sk_all_locs = sk_loc_name == "All locations"
            sk_location = None if sk_all_locs else name_to_fips[sk_loc_name]

            _sk_base_opts = _baseline_options(hub, all_models)
            sk_reference = (
                st.selectbox(
                    "Reference baseline",
                    options=_sk_base_opts,
                    key=f"sk_reference_{selected_hub_label}",
                    help="The skill score is taken against this model, over the "
                         "forecast tasks each model shares with it.",
                )
                if len(_sk_base_opts) > 1 else hub.baseline
            )

        with sk_c2:
            sk_scope_options = ["Selected forecast date"] + season_options
            sk_eval_scope = st.radio(
                "Evaluation scope",
                options=sk_scope_options,
                index=1 if len(sk_scope_options) > 1 else 0,
                key=f"sk_eval_scope_{selected_hub_label}",
            )
            if sk_eval_scope == "Selected forecast date":
                _sk_dates = get_all_available_dates(selected_hub_label, all_models)
                if _min_date:
                    _sk_dates = [d for d in _sk_dates if d >= _min_date]
                if _sk_dates:
                    sk_single_date = st.selectbox(
                        "Forecast date",
                        options=list(reversed(_sk_dates)),
                        index=0,
                        key=f"sk_single_date_{selected_hub_label}",
                    )
                    sk_eval_ref_dates = [sk_single_date]
                else:
                    sk_eval_ref_dates = []
            else:
                sk_eval_ref_dates = season_dates.get(sk_eval_scope, [])

        with sk_c3:
            sk_by_horizon = st.checkbox(
                "Split by horizon", value=False,
                key=f"sk_by_horizon_{selected_hub_label}")
            sk_min_cov = st.checkbox(
                "Exclude models with fewer than 25% of the total number of forecasts",
                value=True,
                key=f"sk_min_cov_{selected_hub_label}",
            )

        sk_note_intro = (
            "The <b>skill score</b> compares each model's mean score to a reference "
            "forecast and to an optimal one: "
            "<code>(S<sub>ref</sub> &minus; S<sub>model</sub>) / "
            "(S<sub>ref</sub> &minus; S<sub>optimal</sub>)</code>. "
            "<b>1</b> matches the optimal forecast, <b>0</b> matches the reference, and a "
            "negative value is worse than the reference. Scores are mean "
            "<b>log-transformed WIS</b>, averaged before the ratio is taken, over the "
            "tasks each model shares with the reference."
        )
        with sk_note:
            sk_note_slot = st.empty()
        sk_note_slot.markdown(_note_box(sk_note_intro), unsafe_allow_html=True)

        sk_models_options = [m for m in all_models if m != sk_reference]
        sk_epistorm = [m for m in _epistorm_available(hub, all_models)
                       if m != sk_reference]
        with st.expander("Models to include", expanded=False):
            _epistorm_checkbox("sk", selected_hub_label, sk_models_options, sk_epistorm)
            sk_select_all = _select_all_checkbox(
                "sk", selected_hub_label, sk_models_options, True)
            sk_chk_cols = st.columns(3)
            sk_models_shown = [
                m for i, m in enumerate(sk_models_options)
                if sk_chk_cols[i % 3].checkbox(
                    m, value=sk_select_all,
                    key=f"sk_chk_{selected_hub_label}_{m}")
            ]
        if not sk_models_shown:
            sk_models_shown = sk_models_options

        sk_colors = _highlight_groups(hub, all_models)

        if not sk_eval_ref_dates:
            st.info("No forecast dates in the selected evaluation range.")
        else:
            _sk_pre = load_precomputed(selected_hub_label, "wis")
            if _sk_pre.empty:
                st.warning(
                    "Skill scores read the precomputed WIS table, which is not "
                    "available for this hub. Run scripts/build_scores.py to "
                    "generate it."
                )
            else:
                sk_scores = filter_scores(
                    _sk_pre, ref_dates=sk_eval_ref_dates, location=sk_location)
                # The reference has to stay in the frame to be divided by, so it
                # is kept here and dropped inside compute_skill.
                sk_scores = sk_scores[
                    sk_scores["model"].astype(str)
                    .isin([*sk_models_shown, sk_reference])
                ]

                _sk_overall = compute_skill(sk_scores, sk_reference)
                if _sk_overall.empty:
                    st.warning(
                        f"**{sk_reference}** has no scored forecasts overlapping "
                        f"the selected models in this range, so no skill score "
                        f"can be computed. Pick another reference or widen the "
                        f"evaluation scope."
                    )
                else:
                    # Same guard as the WIS tab. A model sharing one task with
                    # the reference gets a mean of one number, which lands
                    # anywhere; the ensemble is the yardstick because it submits
                    # on every task.
                    _ens = [m for m in hub_ensemble_models(hub) if m]
                    _ens_n = len(
                        sk_scores[sk_scores["model"].astype(str).isin(_ens)]
                        .drop_duplicates(subset=_TASK_KEYS)
                    )
                    _sk_floor = int(_ens_n * 0.25)
                    _sk_thin = sorted(
                        _sk_overall.loc[_sk_overall["n"] < _sk_floor, "model"])
                    if sk_min_cov and _ens_n and _sk_thin:
                        sk_scores = sk_scores[
                            ~sk_scores["model"].astype(str).isin(_sk_thin)]
                        _sk_overall = compute_skill(sk_scores, sk_reference)

                    _sk_cap = (
                        f"{len(_sk_overall)} models · "
                        f"{'all locations' if sk_all_locs else sk_loc_name} · "
                        f"reference **{sk_reference}** over "
                        f"{len(sk_scores[sk_scores['model'].astype(str) == sk_reference].drop_duplicates(subset=_TASK_KEYS)):,} "
                        f"forecast tasks"
                    )
                    if sk_min_cov and _ens_n and _sk_thin:
                        _sk_cap += f" · {len(_sk_thin)} excluded"
                    st.caption(_sk_cap)

                    sk_table = summarize_skill(
                        sk_scores, sk_reference, by_horizon=sk_by_horizon)
                    if not sk_table.empty:
                        sk_note_slot.markdown(
                            _note_box(sk_note_intro,
                                      _skill_findings(sk_table, sk_reference,
                                                      _selection_label(
                                                          sk_eval_scope,
                                                          sk_eval_ref_dates,
                                                          sk_all_locs,
                                                          sk_loc_name))),
                            unsafe_allow_html=True)

                    def _style_sk_highlight(row):
                        colour = sk_colors.get(row["Model"])
                        css = (f"color: {colour}; font-weight: 700"
                               if colour else "")
                        return [css] * len(row)

                    # The bars are the ranking and the table is the same
                    # ranking with the numbers on it, so they belong beside
                    # each other rather than a screen apart. Matching the
                    # table's height to the figure's keeps the two aligned.
                    _sk_fig_h = max(20 * len(_sk_overall) + 140, 320)
                    sk_bar_col, sk_table_col = st.columns([3, 2])

                    with sk_bar_col:
                        st.markdown("##### Skill by model")
                        _legend = _highlight_legend_html(
                            sk_colors, _sk_overall["model"].unique())
                        if _legend:
                            st.markdown(_legend, unsafe_allow_html=True)
                        if sk_by_horizon:
                            st.caption(
                                "Bars pool every horizon. Use the table beside "
                                "them, or the horizon chart, for the split."
                            )
                        st.plotly_chart(
                            build_skill_bars(_sk_overall, sk_colors, sk_reference),
                            use_container_width=True,
                            config={"displayModeBar": False})

                    with sk_table_col:
                        st.markdown("##### Skill overview")
                        if sk_table.empty:
                            st.info("No models to rank in this selection.")
                        else:
                            # Rank, model, score and coverage only. The two mean
                            # WIS columns are the ratio's working rather than a
                            # result, and they pushed the table past the width
                            # it now has to share with the bars.
                            _sk_cols = ([c for c in ("Rank", "Horizon", "Model",
                                                     "Skill score", "Forecasts")
                                         if c in sk_table.columns])
                            _sk_show = sk_table[_sk_cols]
                            _sk_fmt = {k: v for k, v in {
                                "Rank":        "{:.0f}",
                                "Horizon":     "{:.0f}",
                                "Skill score": "{:.3f}",
                                "Forecasts":   "{:,.0f}",
                            }.items() if k in _sk_show.columns}
                            st.dataframe(
                                _sk_show.style
                                .apply(_style_sk_highlight, axis=1)
                                .format(_sk_fmt, na_rep="—"),
                                use_container_width=True,
                                hide_index=True,
                                height=_sk_fig_h,
                            )

                    st.markdown("##### Skill by horizon")
                    # Every model at once is an unreadable thicket of lines, so
                    # this chart carries its own picker and opens on the hub's
                    # default set — the Epistorm submissions, the ensemble and
                    # the baseline — the same models the coverage tab starts on.
                    _skh_options = sorted(_sk_overall["model"].astype(str))
                    # Small hubs chart every model; the flu hubs would be a
                    # thicket, so they open on the hub's short list instead.
                    _skh_default = (
                        list(_skh_options) if hub.skill_chart_all_models
                        else [m for m in hub.default_models if m in _skh_options])
                    _skh_epi = [m for m in _epistorm_available(hub, _skh_options)
                                if m in _skh_options]
                    _skh_models = _chart_model_picker(
                        "skh", selected_hub_label,
                        _skh_options, _skh_default, _skh_epi)
                    st.caption(
                        "Skill against a baseline whose own performance degrades "
                        "with horizon can rise with horizon even as absolute "
                        "accuracy falls."
                    )
                    _skh_df = compute_skill(sk_scores, sk_reference,
                                            group_cols=("horizon",))
                    _skh_df = _skh_df[_skh_df["model"].isin(_skh_models)]
                    st.plotly_chart(
                        build_skill_by_horizon(_skh_df, sk_colors, sk_reference),
                        use_container_width=True,
                        config={"displayModeBar": False})

                    if sk_all_locs:
                        st.markdown("##### Skill by location")
                        _skl_models = _chart_model_picker(
                            "skl", selected_hub_label,
                            _skh_options, _skh_default, _skh_epi)
                        st.caption(
                            "One cell per model and location: teal beats the "
                            "reference, red loses to it. Models run worst to "
                            "best up the axis and locations easiest to hardest "
                            "across it, so a vertical red band is a location "
                            "nobody forecasts well rather than a bad model."
                        )
                        _skl_df = compute_skill(sk_scores, sk_reference,
                                                group_cols=("location",))
                        _skl_df = _skl_df[_skl_df["model"].isin(_skl_models)]
                        st.plotly_chart(
                            build_skill_heatmap(
                                _skl_df, sk_colors, sk_reference,
                                dict(zip(loc_fips, loc_names))),
                            use_container_width=True,
                            config={"displayModeBar": False})

        with st.expander("About the skill score"):
            st.markdown(f"""
The **skill score** places a model's performance between two benchmarks rather than reporting it
in isolation, following Bay et al.,
[*Quantifying advances in infectious disease forecast skill across seasons and pathogens*](https://doi.org/10.64898/2026.09.29.26364307):

`skill = (S_reference − S_model) / (S_reference − S_optimal)`

where each `S` is a **mean** proper score. The averaging happens *before* the ratio, and both
means are taken over the same set of forecasting tasks.

- **1** — equivalent to the optimal forecast
- **0** — no improvement on the reference
- **negative** — worse than the reference

##### The optimal forecast

The paper uses a retrospective **hindcast** as the optimal model, which treats the observed data
as a noisy signal and so sets a realistic ceiling rather than a perfect one. No hindcast is
available in this dashboard, so `S_optimal` is fixed at **0** — a forecast with zero error and
complete confidence. That makes the score reduce to `1 − S_model / S_reference`.

This matters for interpretation: a perfect-forecast ceiling is unreachable in practice, so
scores here are **lower than the paper's** for the same forecasts, and the distance remaining
to 1 overstates how much skill is actually available.

##### The scale

Scores are **log-transformed WIS** (`log({hub.log_offset:g} + x)` applied to forecasts and
observations before scoring). On the natural scale WIS is an absolute error, so peak weeks and
high-count locations would dominate every mean and the skill score would describe the peak
rather than the season.

##### Shared tasks

Each model is scored only on the forecast tasks it shares with the reference, and the
**Forecasts** column gives that count. This is what makes ragged coverage tolerable, but a
reference that submitted rarely shrinks the comparison for everybody — the caption above the
charts reports how many tasks the reference actually covers.

##### Choosing a reference

The menu offers the models tagged as baselines in each hub's metadata. They are not
interchangeable: a naive baseline is a low bar that most models clear, while a random-walk
baseline is a much stricter test. The paper also finds that skill measured against a baseline
whose own accuracy degrades with horizon can *increase* with horizon even though absolute
accuracy falls — so compare horizons against a baseline that performs consistently across them.
""")


# ── Top-level hub tabs ─────────────────────────────────────────────────────────
st.markdown('<div id="hub-tabs-anchor"></div>', unsafe_allow_html=True)
hub_tabs = st.tabs(HUB_LABELS)
for hub_tab, hub_label in zip(hub_tabs, HUB_LABELS):
    with hub_tab:
        render_hub(hub_label)


# ── Acknowledgements ───────────────────────────────────────────────────────────
# At module level, after the tab loop, so it renders once at the foot of the page
# rather than repeating inside all four hub tabs.

ASSET_DIR = Path(__file__).resolve().parent / "assets"
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}


def _logo_html(stem: str, height: int = 38) -> str:
    """
    Inline <img> for a logo in assets/, or "" when the file is not there.

    Embedded as a data URI rather than st.image so the logos sit inside the
    acknowledgement line at an exact height, and so a missing file degrades to
    nothing instead of a broken-image placeholder.
    """
    # Prefix match, so "northeastern-logo.png" or "northeastern_2024.svg" both work.
    for path in sorted(ASSET_DIR.glob(f"{stem}*")):
        mime = _MIME.get(path.suffix.lower())
        if not mime:
            continue
        data = base64.b64encode(path.read_bytes()).decode()
        return (f"<img src='data:{mime};base64,{data}' alt='{stem}' "
                f"style='height:{height}px; width:auto; margin-right:22px; "
                f"vertical-align:middle;'>")
    return ""


_logos = _logo_html("epistorm") + _logo_html("northeastern")

st.markdown(
    "<hr class='ack-rule'>"
    "<div class='ack'>"
    "<p>"
    "This work is supported by CDC-RFA-FT-23-0069 from the CDC's Center for Forecasting and "
    "Outbreak Analytics. Contact: "
    "<a href='mailto:c.bay@northeastern.edu'>c.bay@northeastern.edu</a>."
    "</p>"
    "<p>"
    "The authors declare the use of Claude Opus 5 to create this dashboard, and they take "
    "full responsibility for the final output."
    "</p>"
    + (f"<div class='ack-logos'>{_logos}</div>" if _logos else "")
    + "</div>",
    unsafe_allow_html=True,
)

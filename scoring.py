"""
scoring.py
Fully vectorized WIS and coverage calculations.

Strategy: pivot forecasts wide (one row per forecast key, one column per quantile),
then compute all interval scores in a single numpy pass — no Python loops over rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Symmetric PI pairs: (q_lo, q_hi, alpha) — all 11 FluSight quantile pairs
_PI_PAIRS = [
    (0.01,  0.99,  0.02),
    (0.025, 0.975, 0.05),  # FluSight submits at 0.025/0.975
    (0.05,  0.95,  0.10),
    (0.10,  0.90,  0.20),
    (0.15,  0.85,  0.30),
    (0.20,  0.80,  0.40),
    (0.25,  0.75,  0.50),
    (0.30,  0.70,  0.60),
    (0.35,  0.65,  0.70),
    (0.40,  0.60,  0.80),
    (0.45,  0.55,  0.90),
]

_PI_LEVELS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98]

_GROUP_KEYS = ["model", "location", "horizon", "reference_date", "target_end_date"]


def _merge_with_truth(forecasts: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    truth_slim = (
        truth[["date", "location", "value"]]
        .rename(columns={"date": "target_end_date", "value": "observed"})
        .copy()
    )
    truth_slim["target_end_date"] = pd.to_datetime(truth_slim["target_end_date"])
    return forecasts.merge(truth_slim, on=["location", "target_end_date"], how="inner")


def _pivot_wide(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot to one row per (model, location, horizon, reference_date, target_end_date).
    Columns: group keys + quantile levels + 'observed'.
    """
    obs = merged[_GROUP_KEYS + ["observed"]].drop_duplicates(subset=_GROUP_KEYS)

    wide = merged.pivot_table(
        index=_GROUP_KEYS,
        columns="output_type_id",
        values="value",
        aggfunc="first",
    ).reset_index()

    wide = wide.merge(obs, on=_GROUP_KEYS, how="left")
    return wide


_RATIO_KEYS = ["location", "horizon", "reference_date", "target_end_date"]


def _log_shift(x: np.ndarray, offset: float) -> np.ndarray:
    """log(offset + x) with negatives clipped to zero.

    Quantiles and counts should never be negative, but a model occasionally
    submits a small negative lower quantile, and the log of anything at or
    below zero is a nan or -inf that would silently void the whole row.

    The offset sets where the transform stops being logarithmic and goes
    roughly linear, so it belongs near the floor of the target's own scale:
    1 for admission counts, far smaller for a proportion or a percentage.
    """
    return np.log(np.clip(x, 0.0, None) + offset)


def _wis_terms(wide: pd.DataFrame, obs: np.ndarray, transform=None):
    """
    The three WIS components for one scale, each already divided by 11.5.

    They are accumulated separately rather than summed in place: weighted by
    alpha/2, the (2/alpha) cancels, so each interval contributes its raw
    shortfall to under/over and half its width times alpha to dispersion. All
    three carry the same 1/11.5, so they add back to the total exactly.

    `transform` applies to the quantiles and the observation alike before any
    arithmetic; it must be monotone, or the intervals would stop being ordered.
    """
    f = transform if transform is not None else (lambda x: x)
    o = f(obs)

    disp  = np.zeros(len(wide))
    under = np.zeros(len(wide))
    over  = np.zeros(len(wide))

    for q_lo, q_hi, alpha in _PI_PAIRS:
        if q_lo not in wide.columns or q_hi not in wide.columns:
            continue
        lo = f(wide[q_lo].values.astype(float))
        hi = f(wide[q_hi].values.astype(float))
        valid = ~(np.isnan(lo) | np.isnan(hi))
        disp  += np.where(valid, (hi - lo) * (alpha / 2.0), 0.0)
        # Which side a shortfall belongs to is named for what the FORECAST did,
        # not for where the observation sits. An observation above the upper
        # bound means the forecast aimed too low -> underprediction; one below
        # the lower bound means it aimed too high -> overprediction.
        under += np.where(valid, np.maximum(o - hi, 0), 0.0)
        over  += np.where(valid, np.maximum(lo - o, 0), 0.0)

    if 0.5 in wide.columns:
        median = f(wide[0.5].values.astype(float))
        # The median term is a pure miss, so it joins the side it missed on:
        # an observation below the median means the forecast ran high.
        med_gap = 0.5 * np.abs(median - o)
        over  += np.where(o < median, med_gap, 0.0)
        under += np.where(o > median, med_gap, 0.0)

    return disp / 11.5, under / 11.5, over / 11.5


def compute_wis_scores(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    log_offset: float = 1.0,
) -> pd.DataFrame:
    """
    Vectorized WIS for every (model, location, horizon, reference_date, target_end_date).

    No baseline ratio, so this is safe to run on one model's file at a time —
    which is how the precomputed score cache is built without holding every
    model's forecasts in memory at once.

    Returns DataFrame with columns: group keys + wis.
    """
    if forecasts.empty or truth.empty:
        return pd.DataFrame()

    # Ensure horizons 0-3 only
    forecasts = forecasts[forecasts["horizon"].astype(int).between(0, 3)]

    if forecasts.empty:
        return pd.DataFrame()

    merged = _merge_with_truth(forecasts, truth)
    if merged.empty:
        return pd.DataFrame()

    wide = _pivot_wide(merged)
    obs = wide["observed"].values.astype(float)

    disp, under, over = _wis_terms(wide, obs)
    wide["wis_dispersion"]      = disp
    wide["wis_underprediction"] = under
    wide["wis_overprediction"]  = over
    wide["wis"] = disp + under + over

    # The same score on the log scale, with an offset matched to the target's
    # own units. Transforming the quantiles and the
    # observation before scoring (Bosse et al. 2023) turns WIS from an absolute
    # into a relative error measure, so a miss of 50 admissions counts the same
    # at a peak as in the off-season, and one blown-up location stops dominating
    # a model's average. Kept alongside the natural-scale score rather than
    # replacing it: they answer different questions and can rank differently.
    log_disp, log_under, log_over = _wis_terms(
        wide, obs, transform=lambda x: _log_shift(x, log_offset))
    wide["wis_log"] = log_disp + log_under + log_over

    return wide[_GROUP_KEYS + ["wis", "wis_log", "wis_dispersion",
                               "wis_underprediction", "wis_overprediction"]].copy()


def add_wis_ratio(
    scores: pd.DataFrame,
    baseline_model: str = "FluSight-baseline",
) -> pd.DataFrame:
    """
    Attach wis_baseline and wis_ratio to already-scored rows.

    Separate from compute_wis_scores because the ratio is the only part that
    needs more than one model: it is wis / wis_baseline over shared keys, so it
    can be derived from the small scored table rather than from raw forecasts.
    Rows with no matching baseline row are dropped, matching the original
    inner-join behaviour.
    """
    if scores.empty:
        return pd.DataFrame()

    # The log-scale score rides along so the pairwise comparison can be run on
    # either scale from the same table; scores built before it exists simply
    # do not carry the column.
    val_cols = ["wis"] + (["wis_log"] if "wis_log" in scores.columns else [])
    baseline = (scores[scores["model"] == baseline_model][_RATIO_KEYS + val_cols]
                .rename(columns={c: f"{c}_baseline" for c in val_cols}))
    df_ratio = scores.merge(baseline, on=_RATIO_KEYS, how="inner")
    df_ratio["wis_ratio"] = df_ratio["wis"] / df_ratio["wis_baseline"]
    return df_ratio


def compute_wis(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    baseline_model: str = "FluSight-baseline",
    log_offset: float = 1.0,
) -> pd.DataFrame:
    """
    Vectorized WIS and WIS ratio for every (model, location, horizon, reference_date, target_end_date).
    Returns DataFrame with columns: model, location, horizon, reference_date, target_end_date, wis, wis_ratio.
    """
    return add_wis_ratio(compute_wis_scores(forecasts, truth, log_offset),
                         baseline_model)


# Columns add_wis_ratio derives. Dropped before re-deriving them, so a second
# pass does not collide with the first one's output.
_BASELINE_COLS = ["wis_baseline", "wis_log_baseline", "wis_ratio"]


def rebaseline(scores: pd.DataFrame, baseline_model: str) -> pd.DataFrame:
    """
    Re-express an already-scored table against a different baseline model.

    The precomputed tables carry wis_baseline / wis_log_baseline / wis_ratio
    fixed to the hub's own baseline. This throws those away and derives them
    again from `baseline_model`'s own rows, so everything downstream — the
    ratio boxplots, the summary table, both pairwise columns — follows without
    knowing the baseline changed.

    add_wis_ratio joins inner, so tasks the new baseline did not submit are
    dropped. That is the intended semantics: a model is compared to the
    baseline only where the two actually overlap. It does mean a sparse
    baseline shrinks the evaluation, which the caller should surface.

    Returns an empty frame if that model has no rows here.
    """
    if scores.empty or not baseline_model:
        return scores
    present = scores["model"].astype(str) == str(baseline_model)
    if not present.any():
        return pd.DataFrame()
    bare = scores.drop(columns=[c for c in _BASELINE_COLS if c in scores.columns])
    return add_wis_ratio(bare, baseline_model)


# No hindcast is available here, so the optimal score is the degenerate one: a
# forecast with zero error and full confidence. The skill score keeps the term
# explicitly rather than cancelling it out, so dropping a hindcast in later
# means changing this one value.
SKILL_OPTIMAL_SCORE = 0.0


def compute_skill(scores: pd.DataFrame,
                  reference_model: str,
                  group_cols: tuple = (),
                  value_col: str = "wis_log",
                  optimal_score: float = SKILL_OPTIMAL_SCORE) -> pd.DataFrame:
    """
    Murphy skill score per model, against `reference_model`.

        SS = (S_ref - S_model) / (S_ref - S_optimal)

    S is a mean proper score, so the averaging happens *before* the ratio, and
    both means are taken over the same set of forecasting tasks — the ones the
    model and the reference both submitted. Each model therefore gets its own
    overlap with the reference, which is what makes ragged coverage tolerable;
    the returned `n` says how big that overlap was, and should be shown.

    SS = 1 matches the optimal forecast, 0 matches the reference, negative is
    worse than the reference. With optimal_score left at 0 (no hindcast) this
    reduces to 1 - mean(S_model) / mean(S_ref).

    value_col defaults to the log-transformed WIS, which is the scale the skill
    score is defined on here: on the natural scale WIS is an absolute error, so
    peak weeks and large locations would dominate every mean.

    group_cols adds keys to aggregate within — ("horizon",) for a skill per
    horizon, ("location",) for one per location. The reference model itself is
    dropped from the result: its skill is 0 everywhere by construction.
    """
    needed = {"model", value_col}
    if scores.empty or not reference_model or not needed.issubset(scores.columns):
        return pd.DataFrame()

    as_str = scores["model"].astype(str)
    ref = (scores.loc[as_str == str(reference_model), _RATIO_KEYS + [value_col]]
           .rename(columns={value_col: "_ref_score"}))
    if ref.empty:
        return pd.DataFrame()

    merged = scores.merge(ref, on=_RATIO_KEYS, how="inner")
    merged = merged[merged["model"].astype(str) != str(reference_model)]
    if merged.empty:
        return pd.DataFrame()

    keys = [*group_cols, "model"]
    # observed=True: model is categorical in the precomputed tables, and
    # without it every unused category comes back as an all-NaN row.
    out = (merged.groupby(keys, observed=True)
           .agg(mean_score=(value_col, "mean"),
                mean_reference=("_ref_score", "mean"),
                n=(value_col, "size"))
           .reset_index())

    spread = out["mean_reference"] - optimal_score
    # A reference that scores the optimum leaves nothing to improve on, and the
    # skill score is undefined rather than infinite.
    out["skill"] = np.where(spread > 0,
                            (out["mean_reference"] - out["mean_score"]) / spread,
                            np.nan)
    out["model"] = out["model"].astype(str)
    return out


def summarize_skill(scores: pd.DataFrame,
                    reference_model: str,
                    by_horizon: bool = False,
                    value_col: str = "wis_log") -> pd.DataFrame:
    """
    One row per model (or per model and horizon) ready for display.

    Thin wrapper over compute_skill that renames to display columns and sorts
    best-first, with Rank derived the same way the WIS table does it.
    """
    group = ("horizon",) if by_horizon else ()
    raw = compute_skill(scores, reference_model, group_cols=group,
                        value_col=value_col)
    if raw.empty:
        return pd.DataFrame()

    out = raw.rename(columns={
        "model": "Model", "horizon": "Horizon", "skill": "Skill score",
        "mean_score": "Mean WIS (log)", "mean_reference": "Reference WIS (log)",
        "n": "Forecasts",
    })
    cols = (["Horizon"] if by_horizon else []) + [
        "Model", "Skill score", "Mean WIS (log)", "Reference WIS (log)", "Forecasts"]
    out = out[cols]
    sort_cols = (["Horizon"] if by_horizon else []) + ["Skill score"]
    out = (out.sort_values(sort_cols, ascending=[True] * len(group) + [False],
                           na_position="last", kind="mergesort")
              .reset_index(drop=True))
    # Competition ranking within each horizon panel, so ties share a number.
    rank = (out.groupby("Horizon")["Skill score"] if by_horizon
            else out["Skill score"])
    out.insert(0, "Rank", rank.rank(method="min", ascending=False).astype("Int64"))
    return out


def pairwise_relative_wis(scores: pd.DataFrame, value_col: str = "wis") -> pd.Series:
    """
    Pairwise relative WIS, one value per model, with the baseline at 1.0.

    `value_col` selects the scale: "wis" for the natural-scale score, "wis_log"
    for the same comparison run on log-transformed forecasts and observations.

    Averaging each model's own baseline ratios compares models on different sets
    of forecasts — no task at all is shared by every model in the flu hub, so
    rankings built that way are not like-for-like. This is the standard fix used
    by the forecast hubs: for every pair of models, restrict to the tasks they
    both submitted and take the ratio of their mean WIS; then take the geometric
    mean of those ratios across opponents, and divide by the baseline's value so
    the baseline reads 1.0. Each pair only needs its own overlap, so ragged
    coverage is tolerated.

    The baseline is reconstructed from the wis_baseline column, which lets this
    work on a selection that has the baseline's own row filtered out.

    Values below 1 beat the baseline. Returns an empty Series if the input has no
    usable overlap.
    """
    base_col = f"{value_col}_baseline"
    if scores.empty or value_col not in scores.columns or base_col not in scores.columns:
        return pd.Series(dtype=float)

    task_keys = _RATIO_KEYS
    wide = scores.pivot_table(index=task_keys, columns="model",
                              values=value_col, aggfunc="mean", observed=True)
    wide.columns = [str(c) for c in wide.columns]

    # The baseline's score per task, taken from any row for that task.
    base = (scores[task_keys + [base_col]]
            .drop_duplicates(subset=task_keys)
            .set_index(task_keys)[base_col])
    # The baseline is normally one of the selected models, so its own pivoted
    # column is already here. Adding the reconstructed one on top of it enters
    # the baseline twice into every model's geometric mean. That cancels
    # exactly where coverage is complete — the duplicated factor divides out of
    # theta_m / theta_baseline — but not where it is ragged, because each pair
    # is then averaged over its own overlap. Reuse the existing column when it
    # is there, and synthesise one only when the selection has filtered the
    # baseline's own rows out.
    BASE = "__baseline__"
    _b = base.reindex(wide.index).to_numpy(dtype=float)
    _dupe = None
    if np.isfinite(_b).any():
        _dupe = next((c for c in wide.columns
                      if np.array_equal(wide[c].to_numpy(dtype=float), _b,
                                        equal_nan=True)), None)
    if _dupe is None:
        wide[BASE] = _b
    else:
        BASE = _dupe

    models = [c for c in wide.columns]
    mat = wide.to_numpy(dtype=float)
    col_of = {m: i for i, m in enumerate(models)}

    thetas: dict[str, float] = {}
    for m in models:
        i = col_of[m]
        logs = [0.0]          # theta against itself is 1; log(1) = 0
        for other in models:
            if other == m:
                continue
            j = col_of[other]
            both = ~np.isnan(mat[:, i]) & ~np.isnan(mat[:, j])
            if not both.any():
                continue      # no shared tasks — this pair cannot be compared
            mean_i = mat[both, i].mean()
            mean_j = mat[both, j].mean()
            if mean_i <= 0 or mean_j <= 0:
                continue      # a zero mean has no logarithm
            logs.append(np.log(mean_i / mean_j))
        thetas[m] = float(np.exp(np.mean(logs))) if logs else float("nan")

    baseline_theta = thetas.get(BASE, float("nan"))
    if not baseline_theta or not np.isfinite(baseline_theta):
        return pd.Series(dtype=float)

    # Drop the synthetic column, which is not a model. When the baseline's own
    # column was reused instead, it is a real model and stays, reading 1.0.
    return pd.Series({m: t / baseline_theta for m, t in thetas.items()
                      if not (_dupe is None and m == BASE)}, dtype=float)


# Which direction counts as "better" for each summary column, so the table can
# be put best-first whichever column the reader sorts on. Lower is better for
# the ratios, higher for the two counts.
WIS_SORT_ASCENDING = {
    "Model":                   True,
    "Median WIS ratio":        True,
    "Pairwise rel. WIS":       True,
    "Pairwise rel. WIS (log)": True,
    "Beats baseline":          False,
    "Forecasts":               False,
}

WIS_DEFAULT_SORT = "Median WIS ratio"


def summarize_wis(scores: pd.DataFrame,
                  sort_by: str = WIS_DEFAULT_SORT) -> pd.DataFrame:
    """
    One row per model summarising the WIS scores currently in view.

    Expects the output of compute_wis / the precomputed table, already filtered
    to whatever the user selected.

    sort_by names the column to order on, best-first in that column's own sense
    (see WIS_SORT_ASCENDING); an unknown name falls back to the median ratio.
    Rank is then derived from that same column rather than carried over from a
    fixed sort, so it always numbers the order actually on screen.
    """
    if scores.empty:
        return pd.DataFrame()

    # observed=True matters: model is a categorical in the precomputed tables,
    # and without it every unused category comes back as an all-NaN row.
    g = scores.groupby("model", observed=True)
    out = pd.DataFrame({
        "Median WIS ratio": g["wis_ratio"].median(),
        # Percent, not a fraction, so the display format can render it as one.
        "Beats baseline":   g["wis_ratio"].apply(lambda s: (s < 1).mean() * 100),
        "Forecasts":        g["wis"].size(),
    })
    # Mapped onto the existing index rather than passed into the constructor: the
    # pairwise Series is keyed by plain strings while this index is categorical,
    # and letting pandas align the two loses the index name.
    out.insert(1, "Pairwise rel. WIS", out.index.astype(str).map(pairwise_relative_wis(scores)))
    # Only where the scores carry the log-scale column: tables precomputed
    # before it was added have no wis_log, and a column of dashes helps nobody.
    if "wis_log" in scores.columns and "wis_log_baseline" in scores.columns:
        out.insert(2, "Pairwise rel. WIS (log)",
                   out.index.astype(str).map(
                       pairwise_relative_wis(scores, value_col="wis_log")))
    out = out.reset_index().rename(columns={"model": "Model"})

    if sort_by not in out.columns:
        sort_by = WIS_DEFAULT_SORT
    ascending = WIS_SORT_ASCENDING.get(sort_by, True)
    # mergesort is the stable one, so models tied on the sort column keep their
    # alphabetical order from the groupby instead of shuffling between reruns.
    out = (out.sort_values(sort_by, ascending=ascending, na_position="last",
                           kind="mergesort")
              .reset_index(drop=True))
    # Competition ranking off the sort column itself, not row position: ties
    # share a number (common on Forecasts), and a model the column has no value
    # for gets no rank rather than a misleading one.
    out.insert(0, "Rank", out[sort_by]
               .rank(method="min", ascending=ascending)
               .astype("Int64"))
    return out


def summarize_coverage(scores: pd.DataFrame) -> pd.DataFrame:
    """
    One row per model giving empirical coverage against nominal levels.

    'Mean |error|' averages |empirical - nominal| over every prediction interval
    present, so it reads as a single calibration number: smaller is better
    calibrated, regardless of direction.
    """
    if scores.empty:
        return pd.DataFrame()

    g = scores.groupby("model", observed=True)
    headline = [50, 95]
    cols = {}
    for level in headline:
        col = f"{level}_cov"
        if col in scores.columns:
            cols[f"{level}% Coverage"] = g[col].mean()

    out = pd.DataFrame(cols)
    out["Forecasts"] = g.size()

    # Mean |empirical - nominal| over every interval. Not shown as a column, but
    # it is the ranking: it orders by overall calibration rather than by whichever
    # single interval happens to be leftmost.
    errors = []
    for level in _PI_LEVELS:
        col = f"{level}_cov"
        if col in scores.columns:
            errors.append((g[col].mean() - level / 100).abs())

    if errors:
        out["_mean_abs_error"] = pd.concat(errors, axis=1).mean(axis=1)
        out = out.sort_values("_mean_abs_error").drop(columns="_mean_abs_error").reset_index()
    else:
        out = out.sort_values(out.columns[0]).reset_index()
    out = out.rename(columns={"model": "Model"})
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


def compute_coverage(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
) -> pd.DataFrame:
    """
    Vectorized coverage at each PI level for every forecast key.
    Returns DataFrame with columns: group keys + 10_cov, 20_cov, ..., 98_cov.
    """
    if forecasts.empty or truth.empty:
        return pd.DataFrame()

    # Ensure horizons 0-3 only
    forecasts = forecasts[forecasts["horizon"].astype(int).between(0, 3)]

    if forecasts.empty:
        return pd.DataFrame()

    merged = _merge_with_truth(forecasts, truth)
    if merged.empty:
        return pd.DataFrame()

    wide = _pivot_wide(merged)
    obs = wide["observed"].values

    result = wide[_GROUP_KEYS].copy()

    for pi_level in _PI_LEVELS:
        q_lo = round(0.5 - pi_level / 200, 3)
        q_hi = round(0.5 + pi_level / 200, 3)
        if q_lo not in wide.columns or q_hi not in wide.columns:
            result[f"{pi_level}_cov"] = np.nan
            continue
        lo = wide[q_lo].values.astype(float)
        hi = wide[q_hi].values.astype(float)
        result[f"{pi_level}_cov"] = ((obs >= lo) & (obs <= hi)).astype(float)
        result.loc[np.isnan(lo) | np.isnan(hi), f"{pi_level}_cov"] = np.nan

    return result

"""
data_loader.py
All data fetching for the forecast evaluation dashboard.

Cache priority:
  1. Local disk cache (~/.flusight_cache/) — survives restarts
  2. Streamlit in-session cache (@st.cache_data) — fast within a session
  3. GitHub raw / API — network fetch, saved to disk after first load
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO, StringIO
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import streamlit as st

# ── Constants ──────────────────────────────────────────────────────────────────

# Hubs accept either format and teams have begun switching mid-season, so both
# are discovered and read. Order matters only for the fallback probe in
# _forecast_source(), where the commoner format is tried first.
_FORECAST_EXTS = (".csv", ".parquet")

DISK_CACHE_DIR = Path.home() / ".flusight_cache"
MAX_WORKERS    = 8

# Set DASH_PROFILE=1 to print per-call timings for the cold load path. Cheap to
# leave in: the context manager short-circuits when it is off, and attributing a
# slow cold start by guesswork wasted time more than once.
_PROFILE = os.environ.get("DASH_PROFILE") == "1"


@contextmanager
def _timed(label: str):
    if not _PROFILE:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        # flush: stdout is block-buffered under streamlit, so prints otherwise
        # sit in the buffer and never reach the log.
        print(f"[profile] {label:<44} {time.perf_counter() - t0:6.2f}s", flush=True)

# Scores precomputed by scripts/build_scores.py and committed to the repo, so the
# app never has to hold a season of raw forecasts in memory to score them.
PRECOMPUTED_DIR = Path(__file__).resolve().parent / "precomputed"

# Delphi Epidata V5. Note this is a different host from the V4 API at
# api.delphi.cmu.edu — V5 lives here and V4 is being retired.
DELPHI_V5_SNAPSHOT = "https://delphi.cmu.edu/epidata/v5/snapshot/"
# V5 keeps NHSN revision history only from this date; earlier forecasts have no
# vintage to show, which is a normal outcome rather than an error. NSSP reaches
# further back (2024-04-18), but the ED-visits hub's first forecast date is
# 2025-11-22, so this single conservative floor excludes nothing.
DELPHI_MIN_SNAPSHOT = "2024-11-19"

_FLUSIGHT_RAW = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main"
_FLUSIGHT_API = "https://api.github.com/repos/cdcepi/FluSight-forecast-hub/contents"


# ── HubConfig dataclass ────────────────────────────────────────────────────────

@dataclass
class HubConfig:
    label: str              # display name
    raw_base: str           # raw GitHub URL base
    api_base: str           # GitHub API URL base
    target: str             # target string in forecast CSVs
    truth_file: str         # path within repo to truth CSV
    truth_cols: dict        # maps CSV col names → standard {date, location, value}
    baseline: str           # baseline model name for WIS ratio
    locations_source: str   # "flusight" or "metrocast"
    cache_dir: str          # subdirectory under DISK_CACHE_DIR
    y_label: str            # y-axis label for fan chart
    socrata_id: Optional[str] = None   # Socrata dataset ID for prelim truth
    socrata_col: Optional[str] = None  # column name in Socrata dataset
    # NHSN publishes the same metrics twice a week: a preliminary release on
    # Wednesday and the revised one on Friday. Reading both means the series
    # picks up a new week on Wednesday and its corrected value on Friday.
    socrata_id_prelim: Optional[str] = None
    # Layout of that feed. The NHSN and NSSP datasets share nothing but the
    # host: different date and geography columns, abbreviations vs full state
    # names, counts vs percents, and NSSP needs a server-side filter because
    # it is county-level. Dispatch on this rather than parameterising all of it.
    socrata_kind: str = "nhsn"         # "nhsn" | "nssp"
    # All-locations panel geometry. Metrocast carries 110 sub-state locations
    # against ~53 states elsewhere, so it needs taller panels and a tighter gap
    # to stay legible over a 19-row grid.
    # Upper horizon kept at fetch time. None leaves the file untouched; the
    # other hubs submit 0-3 anyway, metrocast now allows more.
    max_horizon: Optional[int] = None
    panel_cols: int = 6
    panel_row_px: int = 160
    panel_gap_px: int = 28
    # Delphi V5 signal backing the "data as of the forecast date" overlay.
    # Only hubs with a signal here can offer the toggle.
    delphi_source: Optional[str] = None
    delphi_signal: Optional[str] = None
    # Multiplier taking the signal's units to the hub target's units. NSSP
    # publishes a percent while the ED-visits target is a proportion, so that
    # hub needs 0.01; the NHSN admission counts need none.
    delphi_scale: float = 1.0
    truth_target_filter: Optional[str] = None  # if truth CSV has multiple targets, filter to this
    default_models: list = field(default_factory=list)  # highlighted/default eval models
    min_forecast_date: Optional[str] = None  # earliest valid forecast date for this target
    epistorm_models: list = field(default_factory=list)  # Epistorm/Northeastern submissions
    # Reference models rather than entries, highlighted apart from the rest.
    # Hubverse metadata has an optional baseline_model flag, but only 29 of the
    # 164 FluSight files set it and neither the COVID nor the Metrocast hub
    # uses it at all — FluSight-baseline and CMU-climate_baseline do not carry
    # it. So the flag seeds this list rather than being read at runtime, and
    # the rest comes from the model_name each team wrote. See
    # scripts/scan_baseline_metadata.py, which regenerates the evidence.
    baseline_models: list = field(default_factory=list)
    # Whether the per-chart pickers on the Forecast Skill tab open on every
    # model instead of on default_models. The flu hubs field far too many
    # entries to chart at once — the hospitalizations target alone has ninety —
    # so they open on the short list, while the COVID and Metrocast hubs are
    # small enough that showing everything is the more useful default. Set per
    # hub rather than off a model count, so a thin week cannot silently flip a
    # hub from one behaviour to the other.
    skill_chart_all_models: bool = False
    unit_noun: str = ""    # e.g. "hospitalizations"; blank for proportion targets,
                           # where a bare number reads better than a unit phrase
    ensemble_model: Optional[str] = None  # named explicitly: several hubs carry a
                           # FluSight-ensemble directory regardless of target
    ensemble_history: tuple = ()  # (first reference_date, model) for hubs that
                           # renamed or replaced their ensemble mid-stream,
                           # oldest first; see hub_ensemble_model()
    default_location: Optional[str] = None  # location code the fan chart opens on;
                           # falls back to US, then the first location
    log_offset: float = 1.0  # added before the log transform in the log-scale
                           # WIS. 1 suits admission counts; a proportion or a
                           # percentage needs an offset near its own floor, or
                           # the transform barely bends the scale at all.


# Epistorm submissions differ by target: the flu model names carry FLUH/Flu
# suffixes and do not exist in the COVID hub, and metrocast only has the one.
_EPISTORM_FLU = [
    "MOBS-GLEAM_FLUH",
    "MIGHTE-Nsemble",
    "MIGHTE-Joint",
    "MIGHTE-Linear",
    "NU_UCSD-GLEAM_AI_FLUH",
    "CEPH-Rtrend_fluH",
    "NEU_ISI-FluBcast",
    "NEU_ISI-AdaptiveEnsemble",
    "MOBS-EpyStrain_Flu",
    "MOBS-GLEAM_RL_FLUH",
    "NU-PGF_FLUH",
    "NU-EMBERS",
    # Not yet in the hub's model-output directory; listed so they are picked up
    # automatically on their first submission. _epistorm_available() intersects
    # against the live model list, so an absent name is simply ignored.
    "NU-FLARE",
    "NU_EMBERS-MELT",
    "MOBS-GLEAM_NCB_FLUH",
    "MOBS-GLEAM_PONG",
    "MIGHTE-Base",
    "Xi_lab-GLEAM_AI",
    "Xi_lab-GLEAM_AI_hybrid",
    "Xi_lab-Agents",
    "Xi_lab-Agents_Adapt",
    "Epistorm-Ensemble_Flu",
    "Gatech-ensemble_prob",
    "Gatech-ensemble_stat",
]

# baseline_model: true in the hub metadata, plus the two the flag misses:
# FluSight-baseline (the hub's own reference) and CMU-climate_baseline (named
# "climatological baseline"). UGA_CEID-Walk has no telling name but does set
# the flag. Deliberately excluded: UMass-trends_ensemble and fjordhest-ensemble
# mention baselines only as ingredients, BFrimpong-sirs* set the flag to false.
_BASELINES_FLU = [
    "FluSight-baseline",
    "BFrimpong-baseline",
    "CMU-climate_baseline",
    "NU_Baselines-logrw",
    "NU_Baselines-naive",
    "NU_Baselines-trend",
    "UGA_CEID-Walk",
    # Left out on purpose: FluSight's *_cat reference models (baseline_cat,
    # dist_cat, equal_cat, national_cat) forecast the rate-change category, and
    # FluSight-base_seasonal forecasts season peak week and peak intensity
    # ("peak inc flu hosp" / "peak week inc flu hosp", horizon NA). None of them
    # submit the weekly incidence target this dashboard scores, so none can ever
    # carry a WIS row or appear as a reference baseline.
]


HUB_CONFIGS: dict[str, HubConfig] = {
    "Flu Hospitalizations": HubConfig(
        label            = "Flu Hospitalizations",
        raw_base         = _FLUSIGHT_RAW,
        api_base         = _FLUSIGHT_API,
        target           = "wk inc flu hosp",
        truth_file       = "target-data/target-hospital-admissions.csv",
        truth_cols       = {"date": "date", "location": "location", "value": "value"},
        baseline         = "FluSight-baseline",
        locations_source = "flusight",
        cache_dir        = "flusight_hosp",
        y_label          = "Weekly Admissions",
        unit_noun        = "hospitalizations",
        ensemble_model   = "FluSight-ensemble",
        socrata_id        = "ua7e-t2fy",   # NHSN HRD, revised (Friday)
        socrata_id_prelim = "mpgq-jmmr",   # NHSN HRD, preliminary (Wednesday)
        socrata_col      = "totalconfflunewadm",
        delphi_source    = "nhsn",
        delphi_signal    = "confirmed_admissions_flu_ew",
        default_models   = [
            "MOBS-GLEAM_RL_FLUH",
            "MOBS-GLEAM_FLUH",
            "NEU_ISI-AdaptiveEnsemble",
            "MOBS-EpyStrain_Flu",
            "NEU_ISI-FluBcast",
            "FluSight-baseline",
            "FluSight-ensemble",
            "NU-PGF_FLUH",
            "NU_UCSD-GLEAM_AI_FLUH",
            "NU-EMBERS",
            "NU_EMBERS-MELT",
            "NU-FLARE",
            "MOBS-GLEAM_NCB_FLUH",
            "MOBS-GLEAM_PONG",
            "MIGHTE-Base",
            "Xi_lab-GLEAM_AI",
            "Xi_lab-GLEAM_AI_hybrid",
            "Xi_lab-Agents",
            "Xi_lab-Agents_Adapt",
            "Epistorm-Ensemble_Flu",
        ],
        epistorm_models   = _EPISTORM_FLU,
        baseline_models   = _BASELINES_FLU,
    ),
    "Flu ED Visits": HubConfig(
        label              = "Flu ED Visits",
        raw_base           = _FLUSIGHT_RAW,
        api_base           = _FLUSIGHT_API,
        target             = "wk inc flu prop ed visits",
        truth_file         = "target-data/target-ed-visits-prop.csv",
        truth_cols         = {"date": "date", "location": "location", "value": "value"},
        baseline           = "FluSight-baseline",
        locations_source   = "flusight",
        cache_dir          = "flusight_ed",
        delphi_source      = "nssp",
        delphi_signal      = "pct_ed_visits_influenza",
        delphi_scale       = 0.01,   # NSSP percent -> hub proportion
        y_label            = "Proportion ED Visits",
        unit_noun          = "proportion ED visits",
        # A proportion runs 0 to about 0.06, so the usual +1 offset would swamp
        # the data and leave the log scale all but linear over its range.
        log_offset         = 0.001,
        ensemble_model     = "FluSight-ensemble",
        # More current than the hub's target file, which trails by weeks out of
        # season. Same underlying NSSP data, so the two agree where they overlap.
        socrata_id         = "rdmq-nq56",
        socrata_col        = "percent_visits_influenza",
        socrata_kind       = "nssp",
        min_forecast_date  = "2025-11-22",
        default_models     = [
            "FluSight-baseline",
            "FluSight-ensemble",
            "MOBS-EpyStrain_Flu",
            "NEU_ISI-FluBcast",
            "NU-EMBERS",
            "NU_EMBERS-MELT",
            "NU-FLARE",
            "MIGHTE-Base",
            "Xi_lab-GLEAM_AI",
            "Xi_lab-GLEAM_AI_hybrid",
            "Xi_lab-Agents",
            "Xi_lab-Agents_Adapt",
        ],
        epistorm_models    = _EPISTORM_FLU,
        baseline_models    = _BASELINES_FLU,
    ),
    "COVID Hospitalizations": HubConfig(
        label            = "COVID Hospitalizations",
        raw_base         = "https://raw.githubusercontent.com/CDCgov/covid19-forecast-hub/main",
        api_base         = "https://api.github.com/repos/CDCgov/covid19-forecast-hub/contents",
        target           = "wk inc covid hosp",
        truth_file       = "target-data/covid-hospital-admissions.csv",
        truth_cols       = {"target_end_date": "date", "location": "location", "value": "value"},
        baseline         = "CovidHub-baseline",
        locations_source = "flusight",
        cache_dir        = "covid_hosp",
        y_label          = "Weekly Admissions",
        unit_noun        = "hospitalizations",
        ensemble_model   = "CovidHub-ensemble",
        socrata_id        = "ua7e-t2fy",   # NHSN HRD, revised (Friday)
        socrata_id_prelim = "mpgq-jmmr",   # NHSN HRD, preliminary (Wednesday)
        # "totalconfc19newadm", not "...covidnewadm": NHSN abbreviates COVID-19
        # as c19 throughout this dataset. The old name matched no column, so the
        # preliminary merge silently returned nothing from the initial commit on.
        socrata_col      = "totalconfc19newadm",
        delphi_source    = "nhsn",
        delphi_signal    = "confirmed_admissions_covid_ew",
        default_models   = [
            "CovidHub-baseline",
            "CovidHub-ensemble",
            "NEU_ISI-AdaptiveEnsemble",
        ],
        epistorm_models  = [
            "CEPH-Rtrend_covid",
            "NEU_ISI-AdaptiveEnsemble",
            "MOBS-GLEAM_COVID",
        ],
        # No file in this hub sets baseline_model at all; both of these are
        # named as baselines in their own model_name.
        baseline_models  = ["CovidHub-baseline", "CMU-climate_baseline"],
        skill_chart_all_models = True,
    ),
    "Metrocast": HubConfig(
        label            = "Metrocast",
        raw_base         = "https://raw.githubusercontent.com/reichlab/flu-metrocast/main",
        api_base         = "https://api.github.com/repos/reichlab/flu-metrocast/contents",
        target           = "Flu ED visits pct",
        truth_file       = "target-data/latest-data.csv",
        truth_cols       = {"target_end_date": "date", "location": "location", "observation": "value"},
        baseline         = "epiENGAGE-baseline",
        locations_source = "metrocast",
        cache_dir        = "metrocast",
        # 110 locations: a wider grid keeps the page from running to 4000px,
        # taller rows give the y-axis room, and a small gap stops the labels
        # floating away from their panels.
        max_horizon      = 3,
        panel_cols       = 7,
        panel_row_px     = 215,
        panel_gap_px     = 22,
        y_label          = "% ED Visits (Flu)",
        unit_noun        = "percent of ED visits",
        log_offset       = 0.001,
        ensemble_model   = "epiENGAGE-ensemble_mean",
        # epiENGAGE-ensemble_mean stopped after 2026-05-23; the 2026-27 season
        # replaced it with a short- and a long-horizon ensemble, and the short
        # one is the counterpart of the old mean.
        ensemble_history = (("2026-10-24", "epiENGAGE-ensemble_short"),),
        default_location = "boston",
        socrata_id       = None,
        truth_target_filter = "Flu ED visits pct",
        default_models   = [
            "epiENGAGE-baseline",
            "epiENGAGE-ensemble_mean",
            "epiENGAGE-ensemble_short",
            "MOBS-EpyStrain_Flu",
        ],
        epistorm_models  = ["MOBS-EpyStrain_Flu"],
        baseline_models  = ["epiENGAGE-baseline"],
        skill_chart_all_models = True,
    ),
}

def hub_ensemble_model(hub: HubConfig, ref_date: Optional[str] = None) -> Optional[str]:
    """
    The hub's ensemble as of a reference date.

    Hubs rename or replace their ensemble between seasons, and the old scores
    stay in the precomputed tables, so a single name would either mislabel the
    history or lose the current entry. With no date, the newest name wins.
    """
    name = hub.ensemble_model
    for start, model in hub.ensemble_history:
        if ref_date is None or str(ref_date) >= start:
            name = model
    return name


def hub_ensemble_models(hub: HubConfig) -> list[str]:
    """Every ensemble name this hub has used, newest last."""
    names = [hub.ensemble_model] if hub.ensemble_model else []
    names += [m for _, m in hub.ensemble_history if m not in names]
    return names


HUB_LABELS = list(HUB_CONFIGS.keys())


# ── Legacy constants (kept for backward compat) ────────────────────────────────

EVAL_DEFAULT_MODELS = HUB_CONFIGS["Flu Hospitalizations"].default_models


# ── Helpers ────────────────────────────────────────────────────────────────────

def _normalize_fips(code: str) -> str:
    return code.zfill(2) if code.isdigit() else code


def _github_token() -> Optional[str]:
    """
    Read the API token from the environment, falling back to Streamlit secrets.

    Streamlit Cloud does surface entries from Secrets as environment variables,
    but reading st.secrets directly means a deployment works either way. Locally
    there is usually no secrets file at all, and touching st.secrets then raises,
    so the lookup is guarded.
    """
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("GITHUB_TOKEN")
    except Exception:
        return None


def _github_headers() -> dict:
    token = _github_token()
    h = {"Accept": "application/vnd.github.v3+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


# Set once if GitHub rejects the configured token, so the UI can say so.
_TOKEN_REJECTED = False


def token_rejected() -> bool:
    """True if a configured GITHUB_TOKEN was rejected during this run."""
    return _TOKEN_REJECTED


def _github_get(url: str, **kwargs) -> requests.Response:
    """
    GET the GitHub API, retrying without the token if the token is rejected.

    An expired or revoked token is worse than no token at all: GitHub answers
    401 to every request, while anonymous access still allows 60 an hour. Without
    this fallback a stale token silently empties the model and forecast-date
    lists, because every discovery call fails and the callers degrade to their
    defaults.
    """
    global _TOKEN_REJECTED
    headers = kwargs.pop("headers", None) or _github_headers()
    response = requests.get(url, headers=headers, **kwargs)

    if response.status_code == 401 and "Authorization" in headers:
        _TOKEN_REJECTED = True
        anonymous = {k: v for k, v in headers.items() if k != "Authorization"}
        response = requests.get(url, headers=anonymous, **kwargs)

    return response


# ── Delphi Epidata: versioned ("as of") observed data ──────────────────────────

# Why the last vintage fetch failed, so the UI can explain the gap rather than
# leaving the toggle looking broken. Set on every failure path.
_DELPHI_RATE_LIMITED = False
_DELPHI_LAST_ERROR: Optional[str] = None


class _DelphiUnavailable(Exception):
    """Raised inside the cached fetch so failures are never cached.

    st.cache_data stores whatever a function returns, including an empty frame,
    and this cache has ttl=None. Returning empty on a transient 429 would pin
    that emptiness for the life of the process and the toggle would stay dead
    long after the limit reset. Streamlit does not cache exceptions, so raising
    here means a failed fetch is retried on the next interaction.
    """


def delphi_rate_limited() -> bool:
    """True if a Delphi request was rate limited during this run."""
    return _DELPHI_RATE_LIMITED


def delphi_last_error() -> Optional[str]:
    """Human-readable reason the last vintage fetch failed, if it did."""
    return _DELPHI_LAST_ERROR


def _delphi_api_key() -> Optional[str]:
    """
    Delphi API key from the environment, falling back to Streamlit secrets.

    Guarded like _github_token(): touching st.secrets raises when no secrets file
    exists, which is the normal local case. Anonymous access works but is capped
    at 3 requests a minute, so the key matters in practice.
    """
    key = os.environ.get("DELPHI_EPIDATA_KEY")
    if key:
        return key
    try:
        return st.secrets.get("DELPHI_EPIDATA_KEY")
    except Exception:
        return None


# FluSight and the COVID hub both take submissions on the Wednesday before the
# Saturday reference date, so the vintage a forecaster actually saw is the
# Wednesday one. NHSN also publishes a Friday release, and asking the API for
# the reference Saturday silently picks that up: measured on three dates, the
# Saturday snapshot overstated the anchor week by up to 13% against the
# Wednesday snapshot the modeller had.
DELPHI_SUBMISSION_OFFSET_DAYS = 3


def delphi_snapshot_date(reference_date) -> str:
    """The vintage date for a forecast: the Wednesday before its reference Saturday."""
    d = pd.Timestamp(reference_date) - pd.Timedelta(days=DELPHI_SUBMISSION_OFFSET_DAYS)
    return d.strftime("%Y-%m-%d")


def _socrata_app_token() -> Optional[str]:
    """Socrata app token, which only raises the throttling limit — it is not auth.

    Guarded like _github_token(): touching st.secrets raises when no secrets
    file exists, which is the normal local case.
    """
    tok = os.environ.get("SOCRATA_APP_TOKEN")
    if tok:
        return tok
    try:
        return st.secrets.get("SOCRATA_APP_TOKEN")
    except Exception:
        return None


# Bumped when a parsing fix changes what a vintage pull returns, so the stale
# parquets already on disk — and on the deployed instance, where nobody can
# reach in and delete them — are bypassed instead of silently served. v2: rows
# issued on the snapshot date itself were being dropped.
_ASOF_CACHE_VERSION = "v2"


def _versioned_cache_path(hub: HubConfig, snapshot_date: str, geo_type: str) -> Path:
    return (DISK_CACHE_DIR / hub.cache_dir / "asof"
            / f"{snapshot_date}_{geo_type}_{_ASOF_CACHE_VERSION}.parquet")


@st.cache_data(ttl=None, show_spinner=False)
def _load_versioned_truth_cached(hub_label: str, reference_date: str,
                                 geo_type: str = "nation") -> pd.DataFrame:
    """
    Observed data as published on the submission Wednesday before reference_date.

    Columns: date, location, value (matching load_truth_data) plus report_time,
    the vintage actually served. That last column matters: if no publication
    exists for the requested date the API resolves to an earlier one, and the
    caller must label the chart with what it got rather than what it asked for.

    ttl=None because a past vintage is immutable, unlike load_truth_data. Results
    are also written to parquet, which is what keeps the 3-requests-per-minute
    anonymous limit survivable across restarts.

    Raises _DelphiUnavailable on a fetch failure so the failure is not cached;
    the public wrapper below turns that into an empty frame for callers.
    """
    global _DELPHI_RATE_LIMITED
    hub = HUB_CONFIGS[hub_label]
    if not hub.delphi_signal or not reference_date:
        return pd.DataFrame()
    # Ask for the Wednesday the forecast was submitted, not its Saturday
    # reference date, which would include NHSN's Friday release.
    snapshot_date = delphi_snapshot_date(reference_date)
    # Before V5's history begins there is simply nothing to show.
    if snapshot_date < DELPHI_MIN_SNAPSHOT:
        return pd.DataFrame()

    cache_path = _versioned_cache_path(hub, snapshot_date, geo_type)
    if cache_path.exists():
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            cache_path.unlink(missing_ok=True)

    params = {
        "source": hub.delphi_source,
        # Singular. "signals" is rejected with HTTP 422.
        "signal": hub.delphi_signal,
        "geo_type": geo_type,
        "snapshot_date": snapshot_date,
    }
    # The key goes in the "token" header. V5 declares exactly two security
    # schemes, APIKeyHeader and APIKeyQuery, both named "token"; "api_key" is
    # not a parameter at all and any value for it fails validation with
    # HTTP 422 ("Extra inputs are not permitted"). The header form is used over
    # the query form so the key never lands in a URL or a proxy log.
    headers = {}
    key = _delphi_api_key()
    if key:
        headers["token"] = key.strip()

    try:
        r = requests.get(DELPHI_V5_SNAPSHOT, params=params,
                         headers=headers, timeout=60)
    except Exception as e:
        raise _DelphiUnavailable(f"could not reach the Delphi API ({type(e).__name__})")

    if r.status_code == 429:
        _DELPHI_RATE_LIMITED = True
        raise _DelphiUnavailable(
            "Delphi rate limit reached — anonymous access allows only 3 requests/minute, "
            "so set DELPHI_EPIDATA_KEY to lift it")
    if r.status_code != 200:
        raise _DelphiUnavailable(f"Delphi returned HTTP {r.status_code}")
    if not r.text.strip():
        raise _DelphiUnavailable("Delphi returned an empty response")

    try:
        raw = pd.read_csv(StringIO(r.text))
    except Exception:
        raise _DelphiUnavailable("Delphi response could not be parsed as CSV")

    needed = {"geo_value", "reference_time", "value", "report_time"}
    if raw.empty or not needed.issubset(raw.columns):
        raise _DelphiUnavailable("Delphi response was missing expected columns")

    # One signal can ship several imputation variants; keep the raw one so rows
    # are not silently duplicated per reference week.
    if "fill_method" in raw.columns:
        raw = raw[raw["fill_method"] == "source"]

    raw = raw.copy()
    raw["report_time"] = pd.to_datetime(raw["report_time"], errors="coerce", utc=True).dt.tz_localize(None)
    raw = raw.dropna(subset=["report_time"])

    # Guard against a silent fallback to current data. If the API ever answers a
    # vintage request with newer rows, plotting them would put the "as of" line
    # exactly on top of the observed line — a wrong chart that looks right.
    #
    # Compared by date, not by instant: Delphi stamps every report_time at
    # 12:00, so a plain `<= pd.Timestamp(snapshot_date)` (midnight) threw away
    # everything issued *on* the day we asked for. That is the release the
    # vintage is built around, and dropping it cut the national series back by
    # five weeks — the as-of line stopped before the part of the chart anyone
    # looks at, which read as "the data never gets revised".
    asked = pd.Timestamp(snapshot_date)
    raw = raw[raw["report_time"].dt.normalize() <= asked]
    if raw.empty:
        raise _DelphiUnavailable(
            f"no vintage published on or before {snapshot_date}")

    # Delphi uses lowercase abbreviations ("ma") and "us"; the dashboard uses FIPS
    # and "US". Reuse the locations table rather than a second hand-rolled mapping.
    locs = load_locations(hub_label)
    if "abbreviation" not in locs.columns:
        raise _DelphiUnavailable("location table unavailable, so vintage rows "
                                 "could not be mapped to FIPS codes")

    out = pd.DataFrame({
        "date": pd.to_datetime(raw["reference_time"], errors="coerce"),
        "abbreviation": raw["geo_value"].astype(str).str.upper(),
        # float64 to match load_truth_data exactly; counts parse as int otherwise.
        "value": (pd.to_numeric(raw["value"], errors="coerce").astype("float64")
                  * hub.delphi_scale),
        "report_time": raw["report_time"],
    })
    out = out.merge(locs[["abbreviation", "location"]], on="abbreviation", how="left")
    # dropna rather than fillna(0): a location missing from a vintage must not be
    # drawn as zero, which would read as a collapse rather than as absent data.
    out = out.dropna(subset=["date", "location", "value"])
    out["location"] = out["location"].astype(str).apply(_normalize_fips)
    out = (out[["date", "location", "value", "report_time"]]
           .sort_values(["date", "location"]).reset_index(drop=True))

    if out.empty:
        raise _DelphiUnavailable(
            f"the {snapshot_date} vintage contained no usable rows")

    # Best effort. A read-only or full cache dir must not break the feature, so
    # the mkdir belongs inside the try alongside the write.
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    except Exception:
        pass
    return out


def load_versioned_truth(hub_label: str, reference_date: str,
                         geo_type: str = "nation") -> pd.DataFrame:
    """Public entry point: never raises, and records why it came back empty.

    Deliberately uncached — the cache lives on the inner function so successes
    are kept forever (a past vintage is immutable) while failures are retried.
    """
    global _DELPHI_LAST_ERROR
    _DELPHI_LAST_ERROR = None
    try:
        return _load_versioned_truth_cached(hub_label, reference_date, geo_type)
    except _DelphiUnavailable as e:
        _DELPHI_LAST_ERROR = str(e)
    except Exception as e:
        _DELPHI_LAST_ERROR = f"unexpected error loading the vintage ({type(e).__name__})"
    return pd.DataFrame()


def check_github_rate_limit() -> dict | None:
    try:
        r = _github_get("https://api.github.com/rate_limit", timeout=5)
        if r.status_code == 200:
            data = r.json()["rate"]
            return {
                "remaining": data["remaining"],
                "limit": data["limit"],
                "reset_at": pd.Timestamp(data["reset"], unit="s"),
            }
    except Exception:
        pass
    return None


# ── Locations ──────────────────────────────────────────────────────────────────

@st.cache_data(ttl=None, show_spinner=False)
def load_locations(hub_label: str = "Flu Hospitalizations") -> pd.DataFrame:
    hub = HUB_CONFIGS[hub_label]
    if hub.locations_source == "metrocast":
        url = f"{hub.raw_base}/auxiliary-data/locations.csv"
    else:
        url = f"{_FLUSIGHT_RAW}/auxiliary-data/locations.csv"
    with _timed(f"locations.csv [{hub_label}]"):
        df = pd.read_csv(url)
    df["location"] = df["location"].astype(str).apply(_normalize_fips)
    # Normalize column names — metrocast may differ
    df.columns = [c.strip().lower() for c in df.columns]
    # Ensure location_name exists (fall back to location)
    if "location_name" not in df.columns:
        if "location" in df.columns:
            df["location_name"] = df["location"]
    return df


# ── Truth / observed data ──────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def _socrata_last_updated(dataset_id: str) -> Optional[pd.Timestamp]:
    """When CDC last changed the rows of a Socrata dataset.

    This is the publisher's own timestamp, not our fetch time, so it answers
    "is there newer data than this?" rather than "when did the cache refresh?".
    """
    try:
        r = requests.get(f"https://data.cdc.gov/api/views/{dataset_id}.json",
                         timeout=15)
        if r.status_code != 200:
            return None
        ts = r.json().get("rowsUpdatedAt")
        return pd.to_datetime(ts, unit="s") if ts else None
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _github_file_last_commit(api_base: str, path: str) -> Optional[pd.Timestamp]:
    """Commit date of the newest change to one file in a hub repo."""
    repo = api_base.rsplit("/contents", 1)[0]
    try:
        r = _github_get(f"{repo}/commits", params={"path": path, "per_page": "1"},
                        timeout=15)
        if r.status_code != 200:
            return None
        payload = r.json()
        if not payload:
            return None
        when = payload[0]["commit"]["committer"]["date"]
        return pd.to_datetime(when).tz_localize(None)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def observed_last_updated(hub_label: str) -> Optional[pd.Timestamp]:
    """When the observed series this hub shows was last republished upstream.

    The series is a merge of the hub's target file (GitHub) and, for most hubs,
    CDC's preliminary feed (Socrata), so the answer is the later of the two.
    Deliberately not our own fetch time: that only ever says "within the last
    hour", which tells the user nothing about staleness of the data itself.
    """
    hub = HUB_CONFIGS[hub_label]
    stamps = [_github_file_last_commit(hub.api_base, hub.truth_file)]
    for dataset_id in (hub.socrata_id, hub.socrata_id_prelim):
        if dataset_id:
            stamps.append(_socrata_last_updated(dataset_id))
    stamps = [t for t in stamps if t is not None]
    return max(stamps) if stamps else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_truth_data(hub_label: str = "Flu Hospitalizations") -> pd.DataFrame:
    """
    Returns observed data for the given hub.
    Schema: date (datetime64), location (str), value (numeric).

    Where a hub has a preliminary NHSN feed, weeks newer than the hub's own
    target file are appended to it. Two deliberate changes from the original:

    - The preliminary feed is consulted every day, not only on Wednesdays. The
      hub target file can trail it by weeks — out of season it stops updating
      altogether — so gating on the weekday meant the observed series jumped
      back and forth by over a month depending on which day it was opened.
    - Preliminary rows are appended rather than substituted for the whole
      series. The finalised history stays authoritative and only the weeks the
      hub has not published yet come from the preliminary feed, which is
      revised.
    """
    hub = HUB_CONFIGS[hub_label]
    official = _load_official_truth(hub)
    out = official

    if hub.socrata_id:
        prelim = _load_preliminary(hub, silent=True)
        if official.empty:
            out = prelim
        elif not prelim.empty:
            newer = prelim[prelim["date"] > official["date"].max()]
            if not newer.empty:
                out = (pd.concat([official, newer], ignore_index=True)
                       .sort_values(["date", "location"]).reset_index(drop=True))

    return out


def _load_official_truth(hub: HubConfig) -> pd.DataFrame:
    url = f"{hub.raw_base}/{hub.truth_file}"
    try:
        with _timed(f"truth csv [{hub.label}]"):
            df = pd.read_csv(url, dtype={"location": str})
    except Exception:
        return pd.DataFrame()

    df.columns = [c.strip().lower() for c in df.columns]

    # Rename columns to standard schema
    rename = {}
    for src, dst in hub.truth_cols.items():
        src_lower = src.lower()
        if src_lower in df.columns and src_lower != dst:
            rename[src_lower] = dst
    if rename:
        df = df.rename(columns=rename)

    # Filter to specific target if needed (e.g. Metrocast time-series.csv has multiple)
    if hub.truth_target_filter and "target" in df.columns:
        df = df[df["target"] == hub.truth_target_filter].copy()

    if not {"date", "location", "value"}.issubset(df.columns):
        return pd.DataFrame()

    df = df[["date", "location", "value"]].copy()
    df["date"]     = pd.to_datetime(df["date"])
    df["location"] = df["location"].astype(str).apply(_normalize_fips)
    df["value"]    = pd.to_numeric(df["value"], errors="coerce").fillna(0)

    return df.sort_values("date").reset_index(drop=True)


def _load_preliminary(hub: HubConfig, silent: bool = False) -> pd.DataFrame:
    """Latest published observations from CDC's Socrata feed for this hub."""
    if hub.socrata_kind == "nssp":
        return _load_preliminary_nssp(hub, silent=silent)
    return _load_preliminary_nhsn(hub, silent=silent)


def _load_preliminary_nssp(hub: HubConfig, silent: bool = False) -> pd.DataFrame:
    """
    State and national ED-visit percentages from the NSSP trajectories dataset.

    Three things differ from the NHSN feed. The dataset is county-level — 664k
    rows against 11k for the rollups — so county='All' is filtered server-side
    rather than downloaded and discarded. Geography is a full state name
    ("Kansas", "United States") instead of an abbreviation. And the values are
    percentages, while the hub target is a proportion.
    """
    if not hub.socrata_id or not hub.socrata_col:
        return pd.DataFrame()
    try:
        from sodapy import Socrata
        client = Socrata("data.cdc.gov", _socrata_app_token())
        with _timed(f"socrata nssp [{hub.label}]"):
            results = client.get(
                hub.socrata_id,
                select=f"week_end,geography,{hub.socrata_col}",
                where="county='All'",
                limit=50_000,
            )
        raw = pd.DataFrame.from_records(results)
    except Exception as e:
        if not silent:
            st.warning(f"Could not load preliminary NSSP data: {e}")
        return pd.DataFrame()

    if raw.empty or not {"week_end", "geography", hub.socrata_col}.issubset(raw.columns):
        return pd.DataFrame()

    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["week_end"], errors="coerce")
    # Percent -> proportion, matching the hub target's units.
    raw["value"] = pd.to_numeric(raw[hub.socrata_col], errors="coerce") / 100.0
    # locations.csv calls the national row "US", not "United States".
    raw["location_name"] = raw["geography"].replace({"United States": "US"})

    locs = load_locations(hub.label)
    if "location_name" not in locs.columns:
        return pd.DataFrame()
    raw = raw.merge(locs[["location_name", "location"]], on="location_name", how="left")

    # dropna rather than fillna(0): an unmatched geography must not be drawn as
    # zero, which would read as a collapse rather than as absent data.
    raw = raw[["date", "location", "value"]].dropna()
    raw["location"] = raw["location"].astype(str).apply(_normalize_fips)
    return raw.sort_values(["date", "location"]).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def _nhsn_weekly(dataset_id: str, value_col: str, hub_label: str) -> pd.DataFrame:
    """One NHSN HRD dataset reduced to [date, location, value].

    Cached per (dataset, column) so the preliminary and revised releases are
    fetched once each per hour even though two hubs read them.
    """
    try:
        from sodapy import Socrata
        client = Socrata("data.cdc.gov", _socrata_app_token())
        # Measured: requesting the full row took 92s against 1.4s with a
        # server-side select. The dataset is 322 columns wide and only three
        # are ever used, so let Socrata drop the rest before serialising.
        with _timed(f"socrata nhsn [{dataset_id} {value_col}]"):
            results = client.get(
                dataset_id,
                select=f"weekendingdate,jurisdiction,{value_col}",
                limit=100_000,
            )
        raw = pd.DataFrame.from_records(results)
    except Exception:
        return pd.DataFrame()

    needed = ["weekendingdate", "jurisdiction", value_col]
    if raw.empty or any(c not in raw.columns for c in needed):
        return pd.DataFrame()

    raw = raw[needed].copy()
    raw["date"]  = pd.to_datetime(raw["weekendingdate"], errors="coerce")
    raw["value"] = pd.to_numeric(raw[value_col], errors="coerce")
    raw["jurisdiction"] = raw["jurisdiction"].apply(lambda x: "US" if x == "USA" else x)

    locs = load_locations(hub_label)
    if "abbreviation" not in locs.columns:
        return pd.DataFrame()
    raw = raw.merge(locs[["abbreviation", "location"]], left_on="jurisdiction",
                    right_on="abbreviation", how="left")
    # dropna on value as well as location: a week present in the release but
    # not yet reported must not become a zero, which would read as a collapse.
    raw = raw[["date", "location", "value"]].dropna()
    raw["location"] = raw["location"].astype(str).apply(_normalize_fips)
    raw["value"] = raw["value"].round().astype(int)
    return raw.sort_values(["date", "location"]).reset_index(drop=True)


def _load_preliminary_nhsn(hub: HubConfig, silent: bool = False) -> pd.DataFrame:
    """Both NHSN releases, revised values winning week by week.

    NHSN publishes preliminary numbers on Wednesday and revised ones on Friday.
    Taking one release wholesale would mean either waiting until Friday for a
    new week or never seeing the correction, so both are read and deduplicated
    per (week, location) with the revised release first. A week only the
    preliminary release has is therefore shown on Wednesday, and replaced by
    the revised figure when Friday's release lands.
    """
    if not hub.socrata_col:
        return pd.DataFrame()

    frames = []
    # Order matters: revised first, so keep="first" below prefers it.
    for dataset_id in (hub.socrata_id, hub.socrata_id_prelim):
        if not dataset_id:
            continue
        df = _nhsn_weekly(dataset_id, hub.socrata_col, hub.label)
        if not df.empty:
            frames.append(df)

    if not frames:
        if not silent:
            st.warning("Could not load preliminary NHSN data.")
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["date", "location"], keep="first")
    return out.sort_values(["date", "location"]).reset_index(drop=True)


# ── Model / date discovery ─────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def _repo_tree(repo: str, branch: str) -> Optional[list[dict]]:
    """
    Every path in a repo, from one recursive trees request.

    Cached on the repo rather than the hub so that two hubs backed by the same
    repository (flu hospitalisations and flu ED visits both live in
    FluSight-forecast-hub) share a single request.

    Returns None when the request fails or the tree came back truncated — a
    partial tree would silently hide models and dates, so it is treated as a
    miss rather than trusted.
    """
    try:
        with _timed(f"github trees [{repo.split('/')[-1]}]"):
            r = _github_get(f"{repo}/git/trees/{branch}",
                            params={"recursive": "1"}, timeout=30)
        if r.status_code != 200:
            return None
        payload = r.json()
    except Exception as e:
        return None

    if payload.get("truncated"):
        return None
    return payload.get("tree", [])


@st.cache_data(ttl=3600, show_spinner=False)
def _model_output_index(hub_label: str) -> Optional[dict[str, dict[str, str]]]:
    """
    Map {model: {forecast date: filename}} for a hub in a single API request.

    The filename is kept, not just the date: teams may submit either CSV or
    parquet, and some have begun switching mid-season, so the extension has to
    be read off the repo rather than assumed.

    The contents API costs one request per model directory — around 110 across
    the four hubs, which on its own exceeds the 60 req/hour unauthenticated
    limit. One recursive trees call returns every path in the repo instead.

    Returns None when the tree is unavailable or nothing matched, so callers can
    fall back to per-directory discovery.
    """
    hub    = HUB_CONFIGS[hub_label]
    repo   = hub.api_base.rsplit("/contents", 1)[0]
    branch = hub.raw_base.rstrip("/").rsplit("/", 1)[-1]

    tree = _repo_tree(repo, branch)
    if tree is None:
        return None

    index: dict[str, dict[str, str]] = {}
    for item in tree:
        if item.get("type") != "blob":
            continue
        parts = item.get("path", "").split("/")
        if len(parts) != 3 or parts[0] != "model-output":
            continue
        model, name = parts[1], parts[2]
        if name.endswith(_FORECAST_EXTS) and len(name) >= 10:
            # A team that posts both formats for one date is assumed to mean
            # the same forecast; parquet wins only if it sorts later, which is
            # arbitrary but stable. In practice only one file exists per date.
            index.setdefault(model, {})[name[:10]] = name

    if not index:
        return None
    return index


# ── Precomputed scores ─────────────────────────────────────────────────────────

def _precomputed_path(hub_label: str, kind: str) -> Path:
    return PRECOMPUTED_DIR / f"{HUB_CONFIGS[hub_label].cache_dir}_{kind}.parquet"


@st.cache_resource(show_spinner=False)
def load_precomputed(hub_label: str, kind: str) -> pd.DataFrame:
    """
    Read a precomputed score table ('wis' or 'coverage'), or an empty frame.

    Empty means the caller should fall back to scoring at request time — that
    path still works, it is just far more expensive.

    cache_resource rather than cache_data on purpose. cache_data serializes what
    it stores, which for these tables costs more memory than the tables
    themselves; cache_resource holds the object directly and shares one copy
    across sessions instead of one per user.

    The returned frame is shared, so treat it as read-only — filter_scores
    returns a copy whenever it actually filters, which every caller does.
    """
    path = _precomputed_path(hub_label, kind)
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        st.warning(f"Could not read precomputed {kind} scores: {e}")
        return pd.DataFrame()

    if "reference_date" in df.columns:
        df["reference_date"] = pd.to_datetime(df["reference_date"])
    if "target_end_date" in df.columns:
        df["target_end_date"] = pd.to_datetime(df["target_end_date"])

    # scripts/build_scores.py already writes compact dtypes, so this is a no-op
    # for freshly built files and only fixes up older ones. Each branch checks
    # the dtype first: casting an already-categorical column via astype(str)
    # materialises a Python string per row, which on ~2M rows costs hundreds of
    # megabytes — more than the tables themselves.
    for col in ("model", "location", "target"):
        if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str).astype("category")
    if "horizon" in df.columns and df["horizon"].dtype != "int16":
        df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce").astype("int16")
    # Coverage indicators only — see the note in scripts/build_scores.compact.
    for col in df.columns:
        if col.endswith("_cov") and df[col].dtype == "float64":
            df[col] = df[col].astype("float32")
    return df


def filter_scores(
    scores: pd.DataFrame,
    ref_dates: list[str],
    location: Optional[str] = None,
    models: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Slice a precomputed table to the selection the user is looking at."""
    if scores.empty:
        return scores

    out = scores
    filtered = False
    if ref_dates:
        wanted = pd.to_datetime(pd.Series(list(ref_dates))).unique()
        out = out[out["reference_date"].isin(wanted)]
        filtered = True
    if location is not None:
        out = out[out["location"] == location]
        filtered = True
    if models is not None:
        out = out[out["model"].isin(set(models))]
        filtered = True
    # Only copy when this is a view over a subset; copying the whole table when
    # nothing was filtered would double peak memory for no reason.
    return out.copy() if filtered else out


# ── Model / date discovery ─────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def get_model_list(hub_label: str = "Flu Hospitalizations") -> list[str]:
    hub = HUB_CONFIGS[hub_label]

    index = _model_output_index(hub_label)
    if index is not None:
        return sorted(index)

    try:
        r = _github_get(f"{hub.api_base}/model-output", timeout=10)
        if r.status_code == 200:
            return sorted(item["name"] for item in r.json() if item["type"] == "dir")
        if r.status_code == 403:
            st.warning("GitHub rate limit reached — showing default model list.")
    except Exception:
        pass
    return sorted(hub.default_models) if hub.default_models else []


@st.cache_data(ttl=3600, show_spinner=False)
def get_model_dates(hub_label: str, model: str) -> list[str]:
    hub = HUB_CONFIGS[hub_label]
    try:
        r = _github_get(f"{hub.api_base}/model-output/{model}", timeout=10)
        if r.status_code == 200:
            dates = []
            for item in r.json():
                name = item.get("name", "")
                if name.endswith(_FORECAST_EXTS) and len(name) >= 10:
                    dates.append(name[:10])
            return sorted(set(dates))
    except Exception:
        pass
    return []


def get_all_available_dates(hub_label: str, models: list[str]) -> list[str]:
    index = _model_output_index(hub_label)
    if index is not None:
        wanted = set(models)
        dates: set[str] = set()
        for model, by_date in index.items():
            if model in wanted:
                dates.update(by_date.keys())
        return sorted(dates)

    all_dates: set[str] = set()
    for model in models:
        all_dates.update(get_model_dates(hub_label, model))
    return sorted(all_dates)


# ── Forecast fetching ──────────────────────────────────────────────────────────

def _disk_cache_path(hub: HubConfig, model: str, date_str: str) -> Path:
    return DISK_CACHE_DIR / hub.cache_dir / model / f"{date_str}.parquet"


# Quantile levels synthesised from sample trajectories. This is the union of
# what the app consumes: the fan chart's 1/5/25/75/95/99 and the median, plus
# the pairs the coverage tab needs at 0.5 +/- level/200 for every level in
# plots._PI_LEVELS. With 100 samples per task each of these is well determined.
_SAMPLE_QUANTILE_LEVELS = (
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
)


def _quantiles_from_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse sample trajectories into the quantile rows the app expects.

    Metrocast's 2026-27 round switched to sample output only: 100 trajectories
    per (reference_date, target, location), with the sample id identifying a
    trajectory across target_end_dates. Nothing downstream understands samples
    — the fan chart, WIS and coverage are all quantile-based — so they are
    summarised here, at the edge, and the rest of the app is unchanged.

    Quantiles are taken across trajectories within each target week. That is
    the right marginal for interval coverage and WIS; it deliberately discards
    the within-trajectory correlation, which this dashboard never plots.
    """
    keys = ["location", "reference_date", "target_end_date", "horizon"]
    keys = [k for k in keys if k in df.columns]
    g = df.groupby(keys, observed=True)["value"]
    out = (g.quantile(list(_SAMPLE_QUANTILE_LEVELS))
             .rename("value")
             .reset_index())
    # groupby.quantile names the new level after its position; it is the only
    # column that is neither a key nor the value.
    lvl = [c for c in out.columns if c not in keys and c != "value"]
    if len(lvl) != 1:
        return pd.DataFrame()
    out = out.rename(columns={lvl[0]: "output_type_id"})
    out["output_type"] = "quantile"
    return out


class _ForecastUnavailable(Exception):
    """Raised inside the cached fetch so a failed fetch is never cached.

    This cache has ttl=None, so returning an empty frame on a 404 pinned that
    emptiness for the life of the process. On a Wednesday that is routine: some
    teams post early, the date appears in the picker as soon as any model has a
    file, and a fetch of the ensemble before it lands would 404 — after which
    the ensemble stayed invisible until the app restarted, even once the file
    was published. Streamlit does not cache exceptions, so raising here means
    the next interaction retries.
    """


@st.cache_data(ttl=None, show_spinner=False)
def _fetch_forecast_cached(hub_label: str, model: str, date_str: str) -> pd.DataFrame:
    """
    Fetch quantile forecasts — disk cache first, then GitHub.
    Raises _ForecastUnavailable when the file could not be retrieved.
    """
    hub = HUB_CONFIGS[hub_label]
    cache_path = _disk_cache_path(hub, model, date_str)

    if cache_path.exists():
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            cache_path.unlink(missing_ok=True)

    # Prefer the filename the repo index actually holds; fall back to probing
    # both extensions when the index is unavailable (rate limit, truncated tree).
    names = []
    index = _model_output_index(hub_label)
    if index:
        indexed = index.get(model, {}).get(date_str)
        if indexed:
            names.append(indexed)
    if not names:
        names = [f"{date_str}-{model}{ext}" for ext in _FORECAST_EXTS]

    r = None
    last_status = None
    for name in names:
        url = f"{hub.raw_base}/model-output/{model}/{name}"
        try:
            resp = _github_get(url, timeout=20)
        except Exception as e:
            raise _ForecastUnavailable(f"{model} {date_str}: {type(e).__name__}")
        if resp.status_code == 200:
            r, fname = resp, name
            break
        last_status = resp.status_code
    if r is None:
        raise _ForecastUnavailable(f"{model} {date_str}: HTTP {last_status}")

    try:
        if fname.endswith(".parquet"):
            df = pd.read_parquet(BytesIO(r.content))
            if "location" in df.columns:
                df["location"] = df["location"].astype(str)
        else:
            df = pd.read_csv(StringIO(r.text), dtype={"location": str})
    except Exception:
        raise _ForecastUnavailable(
            f"{model} {date_str}: could not parse {fname.rsplit('.', 1)[-1]}")

    required = {"output_type", "target", "output_type_id", "value"}
    if not required.issubset(df.columns):
        raise _ForecastUnavailable(
            f"{model} {date_str}: missing columns "
            f"{sorted(required - set(df.columns))}")

    df = df[df["target"].astype(str) == hub.target].copy()
    if df.empty:
        return df

    df["reference_date"]  = pd.to_datetime(df["reference_date"], errors="coerce")
    df["target_end_date"] = pd.to_datetime(df["target_end_date"], errors="coerce")
    df["value"]           = pd.to_numeric(df["value"], errors="coerce")

    # Metrocast's sample round carries no horizon task id — it is implied by the
    # two dates — so derive it when absent rather than losing every row to the
    # numeric coercion below.
    if "horizon" in df.columns:
        df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce")
    else:
        df["horizon"] = ((df["target_end_date"] - df["reference_date"])
                         .dt.days // 7)

    # Quantiles where the submission has them. Where it has only sample
    # trajectories, summarise those into the same quantile shape; a file
    # carrying both is taken at its quantiles, which are the modeller's own.
    kind = df["output_type"].astype(str)
    quant = df[kind == "quantile"]
    if quant.empty:
        samples = df[kind == "sample"].dropna(subset=["value"])
        if samples.empty:
            return df.iloc[:0]
        df = _quantiles_from_samples(samples)
        if df.empty:
            raise _ForecastUnavailable(
                f"{model} {date_str}: sample rows could not be summarised")
        df["target"] = hub.target
    else:
        df = quant.copy()

    # Horizons beyond the window the dashboard plots are dropped here so the
    # chart, WIS and coverage all see the same rows. Metrocast opened longer
    # horizons for 2026-27; the rest of the app assumes 0-3 throughout.
    if hub.max_horizon is not None:
        df = df[df["horizon"].between(0, hub.max_horizon)]

    df["model"]          = model
    df["location"]       = df["location"].astype(str).apply(_normalize_fips)
    df["output_type_id"] = pd.to_numeric(df["output_type_id"], errors="coerce")
    df = df.dropna(subset=["output_type_id", "value"])

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    except Exception:
        pass

    return df


def fetch_forecast(hub_label: str, model: str, date_str: str) -> pd.DataFrame:
    """Public entry point: empty frame on failure, and failures are retried.

    Deliberately uncached — the cache sits on the inner function so a published
    forecast is memoised forever (the file never changes) while a miss is tried
    again on the next interaction.
    """
    try:
        return _fetch_forecast_cached(hub_label, model, date_str)
    except _ForecastUnavailable:
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def load_forecasts_for_selection(
    hub_label: str,
    models: list[str],
    ref_dates: list[str],
    progress_placeholder=None,
) -> pd.DataFrame:
    """Parallel fetch for all (model, date) combinations."""
    tasks = [(m, d) for m in models for d in ref_dates]
    if not tasks:
        return pd.DataFrame()

    results: list[pd.DataFrame] = []
    completed = 0
    total = len(tasks)

    if progress_placeholder is not None:
        progress_bar = progress_placeholder.progress(0, text="Loading forecasts…")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(fetch_forecast, hub_label, model, date): (model, date)
            for model, date in tasks
        }
        for future in as_completed(future_to_task):
            df = future.result()
            if not df.empty:
                results.append(df)
            completed += 1
            if progress_placeholder is not None:
                pct = completed / total
                progress_bar.progress(pct, text=f"Loading forecasts… {completed}/{total}")

    if progress_placeholder is not None:
        progress_placeholder.empty()

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)

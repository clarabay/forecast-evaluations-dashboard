"""
Report which hub models are baselines, according to each hub's own metadata.

Run this when a hub gains models, to check data_loader's baseline_models lists
against what the teams actually wrote:

    python scripts/scan_baseline_metadata.py

Hubverse metadata carries an optional `baseline_model: true/false`, but it is
barely adopted: at the last run 29 of 164 FluSight files set it and neither the
COVID nor the Metrocast hub used it at all. Notably FluSight-baseline and
CMU-climate_baseline do not set it. So the flag alone is not enough, and this
script also surfaces models whose own model_name or methods describe them as a
baseline — those need a human decision, because the wording catches ensembles
*of* baselines and models that merely mention a random walk.

Output marks each candidate with whether it appears in the committed scores, so
a name that can never draw a box is obvious.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPOS = {
    "FluSight":  ("cdcepi/FluSight-forecast-hub",
                  ["flusight_hosp_wis.parquet", "flusight_ed_wis.parquet"]),
    "COVID":     ("CDCgov/covid19-forecast-hub", ["covid_hosp_wis.parquet"]),
    "Metrocast": ("reichlab/flu-metrocast",      ["metrocast_wis.parquet"]),
}
PRECOMPUTED = Path(__file__).resolve().parent.parent / "precomputed"
# Deliberately broad. Everything it catches is printed for review, not adopted.
TELLS = re.compile(r"baseline|naive|random[ -]?walk|climatolog", re.I)


def get(url: str, tries: int = 4) -> str:
    """Fetch a URL, retrying, then falling back to curl.

    Some proxies hand urllib a body shorter than the declared Content-Length
    and it raises IncompleteRead every time for that URL, while curl retrieves
    it without complaint. The fallback is what makes this runnable behind one.
    """
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "baseline-scan"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                      # noqa: BLE001 - reported below
            last = e
            time.sleep(1.0 * (i + 1))
    try:
        out = subprocess.run(
            ["curl", "-sSL", "--retry", "4", "--retry-all-errors",
             "--max-time", "60", "-A", "baseline-scan", url],
            capture_output=True, check=True, timeout=180)
        return out.stdout.decode("utf-8", "replace")
    except Exception as e:                          # noqa: BLE001 - reported below
        raise RuntimeError(f"{url}: urllib said {last}; curl said {e}") from e


def field(txt: str, key: str) -> str | None:
    m = re.search(rf"^{key}\s*:\s*(.*)$", txt, re.M)
    return m.group(1).strip().strip('"') if m else None


def scored_models(files: list[str]) -> set[str]:
    out: set[str] = set()
    for f in files:
        p = PRECOMPUTED / f
        if p.exists():
            out |= set(pd.read_parquet(p, columns=["model"])["model"].astype(str).unique())
    return out


def main() -> int:
    for hub, (repo, score_files) in REPOS.items():
        listing = json.loads(
            get(f"https://api.github.com/repos/{repo}/contents/model-metadata"))
        wanted = [(f["name"], f["download_url"]) for f in listing
                  if f["name"].endswith((".yml", ".yaml"))]
        with ThreadPoolExecutor(6) as ex:
            docs = dict(ex.map(lambda nu: (nu[0], get(nu[1])), wanted))

        present = scored_models(score_files)
        print(f"\n{'=' * 78}\n{hub}: {len(docs)} metadata files, "
              f"{len(present)} models in committed scores\n{'=' * 78}")

        flagged, worded = [], []
        for name, txt in sorted(docs.items()):
            model = name.rsplit(".", 1)[0]
            flag = field(txt, "baseline_model")
            label = field(txt, "model_name") or ""
            mark = "scored" if model in present else "  --  "
            row = f"  [{mark}] {model:32s} {label[:46]}"
            if flag == "true":
                flagged.append(row)
            elif TELLS.search(f"{model} {label} {field(txt, 'methods') or ''}"):
                worded.append(row)

        print(f"\n baseline_model: true  ({len(flagged)})")
        print("\n".join(flagged) or "   none")
        print(f"\n no flag, but reads like a baseline — review by hand ({len(worded)})")
        print("\n".join(worded) or "   none")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Read-only exploratory analysis of the processed SkySafe Parquet blob.

Downloads aircraft.parquet with the dashboard's Entra ID client, then writes
tables and plots under reports/eda/. It does not write to Azure, call OpenSky,
or train a model.

Requires matplotlib in the repository virtual environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.azure_data import download_aircraft_parquet, read_parquet_bytes  # noqa: E402
from src.ingestion.opensky_client import DEFAULT_BOUNDING_BOX  # noqa: E402

REPORT_DIR = ROOT / "reports" / "eda"
PLOT_DIR = REPORT_DIR / "plots"

# OpenSky raw units and the factors applied in aircraft_processor.clean_aircraft_data.
METERS_TO_FEET = 3.28084
MPS_TO_KNOTS = 1.94384
MPS_TO_FPM = 196.8504

MEASUREMENTS = (
    ("baro_altitude", "meters", "Barometric altitude (OpenSky, meters)"),
    ("altitude_ft", "feet", "Barometric altitude (derived, feet)"),
    ("velocity", "meters per second", "Ground speed (OpenSky, m/s)"),
    ("speed_knots", "knots", "Ground speed (derived, knots)"),
    ("vertical_rate", "meters per second", "Reported vertical rate (OpenSky, m/s)"),
    ("vertical_rate_fpm", "feet per minute", "Reported vertical rate (derived, ft/min)"),
    (
        "calculated_vertical_rate_fpm",
        "feet per minute",
        "Calculated vertical rate (ft/min, only for gaps of 0 to 60 seconds)",
    ),
)

# Screening uses the derived aviation units, not the raw OpenSky units.
SCREEN_SPEED_KNOTS = 700.0
SCREEN_ALTITUDE_FT = 50_000.0
SCREEN_VERTICAL_FPM = 6_000.0

BOX = DEFAULT_BOUNDING_BOX


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    content, blob_updated = download_aircraft_parquet()
    frame = read_parquet_bytes(content)
    prepared = _prepare(frame)

    overview = _overview(prepared, blob_updated, len(content))
    missing = _missingness(prepared)
    duplicates = _duplicates(prepared)
    distributions = _all_distributions(prepared)
    frequency = _frequency(prepared)
    gaps = _gaps(prepared)
    quality = _quality(prepared)
    position_age = _position_age(prepared)
    ground_counts = _ground_counts(prepared)
    screening = _screening(prepared)
    unit_check = _unit_check(prepared)

    overview.to_csv(REPORT_DIR / "overview.csv", index=False)
    missing.to_csv(REPORT_DIR / "missingness.csv", index=False)
    duplicates.to_csv(REPORT_DIR / "duplicates.csv", index=False)
    distributions.to_csv(REPORT_DIR / "distributions.csv", index=False)
    frequency.to_csv(REPORT_DIR / "observation_frequency.csv", index=False)
    gaps.to_csv(REPORT_DIR / "observation_gaps.csv", index=False)
    quality.to_csv(REPORT_DIR / "data_quality.csv", index=False)
    position_age.to_csv(REPORT_DIR / "position_age.csv", index=False)
    ground_counts.to_csv(REPORT_DIR / "ground_status.csv", index=False)
    screening.to_csv(REPORT_DIR / "screening_counts.csv", index=False)
    unit_check.to_csv(REPORT_DIR / "unit_check.csv", index=False)
    _extreme_examples(prepared).to_csv(REPORT_DIR / "screening_examples.csv", index=False)

    _write_plots(prepared)
    _write_report(
        prepared,
        blob_updated,
        overview,
        missing,
        duplicates,
        distributions,
        frequency,
        gaps,
        quality,
        screening,
        unit_check,
        position_age,
        ground_counts,
    )
    print(f"Wrote {REPORT_DIR / 'report.md'}")
    print(f"Observations: {len(prepared)}")
    print(f"Aircraft: {prepared['icao24'].nunique(dropna=True) if 'icao24' in prepared.columns else 0}")


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for column in ("observed_at", "position_at"):
        if column in prepared.columns:
            prepared[column] = pd.to_datetime(prepared[column], utc=True, errors="coerce")
    if "on_ground" in prepared.columns:
        prepared["on_ground_flag"] = _as_bool(prepared["on_ground"])
    return prepared


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map({"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
    numeric = pd.to_numeric(series, errors="coerce")
    from_number = numeric.map(lambda value: True if value == 1 else False if value == 0 else pd.NA)
    return mapped.fillna(from_number).astype("boolean")


def _overview(frame: pd.DataFrame, blob_updated, nbytes: int) -> pd.DataFrame:
    observed = frame["observed_at"] if "observed_at" in frame.columns else pd.Series(dtype="datetime64[ns, UTC]")
    rows = [
        ("blob", "stskysafedev/processed-aircraft/aircraft.parquet"),
        ("blob_last_modified_utc", blob_updated.isoformat()),
        ("download_bytes", nbytes),
        ("observations", len(frame)),
        ("unique_icao24", int(frame["icao24"].nunique(dropna=True)) if "icao24" in frame.columns else 0),
        ("earliest_observed_at_utc", _timestamp_text(observed.min()) if observed.notna().any() else ""),
        ("latest_observed_at_utc", _timestamp_text(observed.max()) if observed.notna().any() else ""),
        ("columns", len(frame.columns)),
    ]
    return pd.DataFrame(rows, columns=["item", "value"])


def _missingness(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(frame)
    for column in frame.columns:
        if column == "on_ground_flag":
            continue
        missing = int(frame[column].isna().sum())
        rows.append(
            {
                "column": column,
                "dtype": str(frame[column].dtype),
                "unit": _unit(column),
                "missing": missing,
                "missing_percent": round(100.0 * missing / total, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _unit(column: str) -> str:
    units = {name: unit for name, unit, _title in MEASUREMENTS}
    units.update(
        {
            "longitude": "degrees",
            "latitude": "degrees",
            "time": "Unix seconds",
            "time_position": "Unix seconds",
            "last_contact": "Unix seconds",
            "observed_at": "UTC timestamp",
            "position_at": "UTC timestamp",
            "position_age_seconds": "seconds",
            "time_delta_seconds": "seconds",
            "altitude_change_ft": "feet",
            "speed_change_knots": "knots",
            "geo_altitude": "meters",
            "true_track": "degrees",
            "on_ground": "boolean",
        }
    )
    return units.get(column, "")


def _duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    exact = int(frame.duplicated().sum())
    key = ["icao24", "time_position", "longitude", "latitude"]
    key_duplicates = int(frame.duplicated(key).sum()) if set(key).issubset(frame.columns) else None
    time_key = ["icao24", "observed_at"]
    time_duplicates = int(frame.duplicated(time_key).sum()) if set(time_key).issubset(frame.columns) else None
    return pd.DataFrame(
        [
            {"check": "exact_row_duplicates", "count": exact},
            {"check": "duplicate_icao24_time_position_longitude_latitude", "count": key_duplicates},
            {"check": "duplicate_icao24_observed_at", "count": time_duplicates},
        ]
    )


def _all_distributions(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("all", frame)]
    if "on_ground_flag" in frame.columns:
        groups.append(("airborne", frame.loc[frame["on_ground_flag"] == False]))  # noqa: E712
        groups.append(("on_ground", frame.loc[frame["on_ground_flag"] == True]))  # noqa: E712
    for group_name, subset in groups:
        for column, unit, _title in MEASUREMENTS:
            if column not in subset.columns:
                continue
            rows.append({"group": group_name, "column": column, "unit": unit, **_distribution(subset[column])})
    return pd.DataFrame(rows)


def _distribution(series: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return {
            "non_missing": 0,
            "missing": int(values.isna().sum()),
            "minimum": pd.NA,
            "maximum": pd.NA,
            "mean": pd.NA,
            "median": pd.NA,
            "standard_deviation": pd.NA,
            "p01": pd.NA,
            "p05": pd.NA,
            "p25": pd.NA,
            "p75": pd.NA,
            "p95": pd.NA,
            "p99": pd.NA,
        }
    quantiles = valid.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
    return {
        "non_missing": int(valid.shape[0]),
        "missing": int(values.isna().sum()),
        "minimum": float(valid.min()),
        "maximum": float(valid.max()),
        "mean": float(valid.mean()),
        "median": float(valid.median()),
        "standard_deviation": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
        "p01": float(quantiles.loc[0.01]),
        "p05": float(quantiles.loc[0.05]),
        "p25": float(quantiles.loc[0.25]),
        "p75": float(quantiles.loc[0.75]),
        "p95": float(quantiles.loc[0.95]),
        "p99": float(quantiles.loc[0.99]),
    }


def _frequency(frame: pd.DataFrame) -> pd.DataFrame:
    if "icao24" not in frame.columns:
        return pd.DataFrame()
    counts = frame.dropna(subset=["icao24"]).groupby("icao24", sort=False).size()
    buckets = {
        "one_observation": int((counts == 1).sum()),
        "two_observations": int((counts == 2).sum()),
        "three_to_five_observations": int(((counts >= 3) & (counts <= 5)).sum()),
        "six_or_more_observations": int((counts >= 6).sum()),
        "aircraft_with_an_identifier": int(counts.shape[0]),
        "maximum_observations_for_one_aircraft": int(counts.max()) if len(counts) else 0,
    }
    return pd.DataFrame([{"metric": key, "value": value} for key, value in buckets.items()])


def _gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """Elapsed time between successive saved samples of one ICAO24.

    Sorting by observed_at does not mean those samples are one flight.
    """

    if not {"icao24", "observed_at"}.issubset(frame.columns):
        return pd.DataFrame()
    ordered = frame.dropna(subset=["icao24", "observed_at"]).sort_values(
        ["icao24", "observed_at"],
        kind="mergesort",
    )
    gaps = ordered.groupby("icao24", sort=False)["observed_at"].diff().dt.total_seconds()
    gaps = gaps.dropna()
    summary = _distribution(gaps)
    bins = {
        "gaps_at_most_60_seconds": int((gaps <= 60).sum()),
        "gaps_60_seconds_to_10_minutes": int(((gaps > 60) & (gaps <= 600)).sum()),
        "gaps_10_to_30_minutes": int(((gaps > 600) & (gaps <= 1800)).sum()),
        "gaps_30_to_60_minutes": int(((gaps > 1800) & (gaps <= 3600)).sum()),
        "gaps_longer_than_60_minutes": int((gaps > 3600).sum()),
        "negative_gaps": int((gaps < 0).sum()),
    }
    rows = [{"metric": key, "value": value} for key, value in summary.items()]
    rows.extend({"metric": key, "value": value} for key, value in bins.items())
    return pd.DataFrame(rows)


def _quality(frame: pd.DataFrame) -> pd.DataFrame:
    total = len(frame)
    checks: list[tuple[str, pd.Series]] = []
    latitude = pd.to_numeric(frame.get("latitude"), errors="coerce")
    longitude = pd.to_numeric(frame.get("longitude"), errors="coerce")
    if latitude is not None and longitude is not None:
        invalid_coord = latitude.isna() | longitude.isna() | latitude.abs().gt(90) | longitude.abs().gt(180)
        zero_coord = latitude.eq(0) & longitude.eq(0)
        outside = (
            latitude.notna()
            & longitude.notna()
            & (
                latitude.lt(BOX["lamin"])
                | latitude.gt(BOX["lamax"])
                | longitude.lt(BOX["lomin"])
                | longitude.gt(BOX["lomax"])
            )
        )
        checks.extend(
            [
                ("missing_or_impossible_coordinates", invalid_coord),
                ("coordinates_at_0_0", zero_coord.fillna(False)),
                ("outside_palm_beach_bounding_box", outside.fillna(False)),
            ]
        )
    speed = pd.to_numeric(frame.get("speed_knots"), errors="coerce")
    if speed is not None:
        checks.append(("negative_ground_speed_knots", speed.lt(0).fillna(False)))
        checks.append(("missing_ground_speed_knots", speed.isna()))
    altitude = pd.to_numeric(frame.get("altitude_ft"), errors="coerce")
    if altitude is not None:
        checks.append(("missing_altitude_ft", altitude.isna()))
        checks.append(("negative_altitude_ft", altitude.lt(0).fillna(False)))
    callsign = frame["callsign"] if "callsign" in frame.columns else pd.Series([pd.NA] * total)
    callsign_text = callsign.astype("string").str.strip()
    checks.append(("missing_callsign", callsign.isna() | callsign_text.eq("") | callsign_text.str.lower().eq("nan")))
    age = pd.to_numeric(frame.get("position_age_seconds"), errors="coerce")
    if age is not None:
        checks.append(("negative_position_age", age.lt(0).fillna(False)))
        checks.append(("position_older_than_5_minutes", age.gt(300).fillna(False)))
        checks.append(("position_older_than_1_hour", age.gt(3600).fillna(False)))
    reported = pd.to_numeric(frame.get("vertical_rate_fpm"), errors="coerce")
    if reported is not None:
        checks.append(("missing_reported_vertical_rate_fpm", reported.isna()))
        checks.append(("reported_vertical_rate_beyond_6000_fpm", reported.abs().gt(SCREEN_VERTICAL_FPM).fillna(False)))
    calculated = pd.to_numeric(frame.get("calculated_vertical_rate_fpm"), errors="coerce")
    if calculated is not None:
        checks.append(("missing_calculated_vertical_rate_fpm", calculated.isna()))
    rows = []
    for name, mask in checks:
        count = int(mask.sum())
        rows.append(
            {
                "check": name,
                "count": count,
                "percent": round(100.0 * count / total, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _position_age(frame: pd.DataFrame) -> pd.DataFrame:
    if "position_age_seconds" not in frame.columns:
        return pd.DataFrame()
    summary = _distribution(frame["position_age_seconds"])
    return pd.DataFrame([{"metric": key, "seconds": value} for key, value in summary.items()])


def _ground_counts(frame: pd.DataFrame) -> pd.DataFrame:
    if "on_ground_flag" not in frame.columns:
        return pd.DataFrame()
    airborne = int((frame["on_ground_flag"] == False).sum())  # noqa: E712
    ground = int((frame["on_ground_flag"] == True).sum())  # noqa: E712
    unknown = int(frame["on_ground_flag"].isna().sum())
    return pd.DataFrame(
        [
            {"status": "airborne", "observations": airborne},
            {"status": "on_ground", "observations": ground},
            {"status": "unknown", "observations": unknown},
        ]
    )


def _screening(frame: pd.DataFrame) -> pd.DataFrame:
    total = len(frame)
    definitions = [
        (
            "ground_speed_above_700_knots",
            "speed_knots",
            pd.to_numeric(frame.get("speed_knots"), errors="coerce").gt(SCREEN_SPEED_KNOTS),
        ),
        (
            "barometric_altitude_above_50000_feet",
            "altitude_ft",
            pd.to_numeric(frame.get("altitude_ft"), errors="coerce").gt(SCREEN_ALTITUDE_FT),
        ),
        (
            "reported_vertical_rate_below_minus_6000_fpm",
            "vertical_rate_fpm",
            pd.to_numeric(frame.get("vertical_rate_fpm"), errors="coerce").lt(-SCREEN_VERTICAL_FPM),
        ),
        (
            "reported_vertical_rate_above_plus_6000_fpm",
            "vertical_rate_fpm",
            pd.to_numeric(frame.get("vertical_rate_fpm"), errors="coerce").gt(SCREEN_VERTICAL_FPM),
        ),
    ]
    rows = []
    for name, column, mask in definitions:
        mask = mask.fillna(False)
        rows.append(
            {
                "screen": name,
                "column": column,
                "unit": _unit(column),
                "count": int(mask.sum()),
                "percent": round(100.0 * int(mask.sum()) / total, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _unit_check(frame: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("altitude_ft", "baro_altitude", METERS_TO_FEET),
        ("speed_knots", "velocity", MPS_TO_KNOTS),
        ("vertical_rate_fpm", "vertical_rate", MPS_TO_FPM),
    ]
    rows = []
    for derived, raw, factor in pairs:
        if derived not in frame.columns or raw not in frame.columns:
            continue
        left = pd.to_numeric(frame[derived], errors="coerce")
        right = pd.to_numeric(frame[raw], errors="coerce")
        usable = left.notna() & right.notna() & right.ne(0)
        ratio = (left[usable] / right[usable]).replace([float("inf"), float("-inf")], pd.NA).dropna()
        rows.append(
            {
                "derived_column": derived,
                "raw_column": raw,
                "expected_factor": factor,
                "compared_rows": int(ratio.shape[0]),
                "median_ratio": float(ratio.median()) if len(ratio) else pd.NA,
                "max_abs_relative_error": float(((ratio - factor).abs() / factor).max()) if len(ratio) else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def _extreme_examples(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in (
            "icao24",
            "callsign",
            "observed_at",
            "on_ground",
            "latitude",
            "longitude",
            "altitude_ft",
            "speed_knots",
            "vertical_rate_fpm",
        )
        if column in frame.columns
    ]
    pieces = []
    for column, ascending in (
        ("speed_knots", False),
        ("altitude_ft", False),
        ("vertical_rate_fpm", False),
        ("vertical_rate_fpm", True),
    ):
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        chosen = frame.loc[values.dropna().sort_values(ascending=ascending).head(5).index, columns].copy()
        chosen.insert(0, "example_rank", range(1, len(chosen) + 1))
        chosen.insert(0, "ranked_by", f"{'lowest' if ascending else 'highest'} {column}")
        pieces.append(chosen)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def _write_plots(frame: pd.DataFrame) -> None:
    plot_columns = (
        ("altitude_ft", "Barometric altitude (feet)"),
        ("speed_knots", "Ground speed (knots)"),
        ("vertical_rate_fpm", "Reported vertical rate (ft/min)"),
        ("calculated_vertical_rate_fpm", "Calculated vertical rate (ft/min)"),
    )
    for column, label in plot_columns:
        if column not in frame.columns:
            continue
        _measurement_figure(frame, column, label, PLOT_DIR / f"{column}.png")
    _frequency_figure(frame, PLOT_DIR / "observations_per_aircraft.png")
    _gap_figure(frame, PLOT_DIR / "time_between_observations.png")


def _measurement_figure(frame: pd.DataFrame, column: str, label: str, path: Path) -> None:
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if values.empty:
        axes[0].set_title("No numeric values")
    else:
        low, high = values.quantile(0.01), values.quantile(0.99)
        shown = values[(values >= low) & (values <= high)]
        axes[0].hist(shown, bins=40, color="#1f4e79")
        axes[0].set_title("Histogram, 1st to 99th percentile")
        axes[0].set_xlabel(label)
        axes[0].set_ylabel("Observations")
        axes[1].boxplot(values, showfliers=True, vert=True)
        axes[1].set_title("Box plot, all finite values")
        axes[1].set_ylabel(label)
    if "on_ground_flag" in frame.columns:
        airborne = pd.to_numeric(frame.loc[frame["on_ground_flag"] == False, column], errors="coerce").dropna()  # noqa: E712
        ground = pd.to_numeric(frame.loc[frame["on_ground_flag"] == True, column], errors="coerce").dropna()  # noqa: E712
        fig.suptitle(f"{label}  |  airborne n={len(airborne)}, on ground n={len(ground)}")
    else:
        fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

    if "on_ground_flag" not in frame.columns:
        return
    split_path = path.with_name(f"{path.stem}_by_ground.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    series = {
        "Airborne": pd.to_numeric(frame.loc[frame["on_ground_flag"] == False, column], errors="coerce").dropna(),  # noqa: E712
        "On ground": pd.to_numeric(frame.loc[frame["on_ground_flag"] == True, column], errors="coerce").dropna(),  # noqa: E712
    }
    plotted = [(name, subset) for name, subset in series.items() if not subset.empty]
    if not plotted:
        plt.close(fig)
        return
    for name, subset in plotted:
        low, high = subset.quantile(0.01), subset.quantile(0.99)
        shown = subset[(subset >= low) & (subset <= high)]
        if shown.empty:
            shown = subset
        axes[0].hist(shown, bins=30, alpha=0.65, label=name)
    axes[0].legend()
    axes[0].set_title("Histogram, 1st to 99th percentile within each group")
    axes[0].set_xlabel(label)
    axes[1].boxplot(
        [subset.to_numpy() for _name, subset in plotted],
        tick_labels=[name for name, _subset in plotted],
        showfliers=False,
    )
    axes[1].set_title("Box plot without outlier markers")
    axes[1].set_ylabel(label)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(split_path, dpi=120)
    plt.close(fig)


def _frequency_figure(frame: pd.DataFrame, path: Path) -> None:
    if "icao24" not in frame.columns:
        return
    counts = frame.dropna(subset=["icao24"]).groupby("icao24", sort=False).size()
    labels = ["1", "2", "3 to 5", "6 or more"]
    heights = [
        int((counts == 1).sum()),
        int((counts == 2).sum()),
        int(((counts >= 3) & (counts <= 5)).sum()),
        int((counts >= 6).sum()),
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, heights, color="#1f4e79")
    ax.set_xlabel("Saved observations for one ICAO24")
    ax.set_ylabel("Aircraft")
    ax.set_title("How many saved samples each aircraft has")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _gap_figure(frame: pd.DataFrame, path: Path) -> None:
    if not {"icao24", "observed_at"}.issubset(frame.columns):
        return
    ordered = frame.dropna(subset=["icao24", "observed_at"]).sort_values(["icao24", "observed_at"], kind="mergesort")
    gaps = ordered.groupby("icao24", sort=False)["observed_at"].diff().dt.total_seconds().dropna()
    gaps = gaps[gaps >= 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    if not gaps.empty:
        shown = gaps[gaps <= gaps.quantile(0.99)]
        ax.hist(shown / 60.0, bins=40, color="#1f4e79")
    ax.set_xlabel("Minutes between successive saved samples of the same ICAO24")
    ax.set_ylabel("Pairs")
    ax.set_title("Sample spacing, not flight duration")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _write_report(
    frame: pd.DataFrame,
    blob_updated,
    overview: pd.DataFrame,
    missing: pd.DataFrame,
    duplicates: pd.DataFrame,
    distributions: pd.DataFrame,
    frequency: pd.DataFrame,
    gaps: pd.DataFrame,
    quality: pd.DataFrame,
    screening: pd.DataFrame,
    unit_check: pd.DataFrame,
    position_age: pd.DataFrame,
    ground_counts: pd.DataFrame,
) -> None:
    overview_map = dict(zip(overview["item"], overview["value"], strict=True))
    lines = [
        "# SkySafe processed-data exploratory analysis",
        "",
        "This report was produced by `scripts/eda_processed_aircraft.py` from a read-only download of `aircraft.parquet`.",
        "Screening counts are experimental. They are not aircraft emergencies and they are not anomaly-detection results.",
        "",
        "## Dataset overview",
        "",
        f"- Blob last modified: {blob_updated.isoformat()}",
        f"- Observations: {overview_map['observations']}",
        f"- Unique ICAO24: {overview_map['unique_icao24']}",
        f"- Earliest observation: {overview_map['earliest_observed_at_utc']}",
        f"- Latest observation: {overview_map['latest_observed_at_utc']}",
        f"- Download size: {overview_map['download_bytes']} bytes",
        "",
        "OpenSky stores barometric altitude in meters, ground speed in meters per second, and vertical rate in meters per second.",
        "The processor derives `altitude_ft` (feet), `speed_knots` (knots), and `vertical_rate_fpm` (feet per minute).",
        "`calculated_vertical_rate_fpm` is the altitude change divided by the gap, in feet per minute, and is stored only when the gap is greater than 0 and at most 60 seconds.",
        "",
        "### Schema",
        "",
        _markdown_table(missing),
        "",
        "### Duplicates",
        "",
        _markdown_table(duplicates),
        "",
        "The processor already drops rows that share ICAO24, position time, longitude, and latitude before saving the Parquet file.",
        "Counts above are what remain in the saved file.",
        "",
        "## Measurement distributions",
        "",
        "Histograms show the 1st through 99th percentile so the center of the distribution is visible.",
        "Box plots use every finite value, including extremes.",
        "Separate airborne and on-ground figures use `on_ground`.",
        "",
        _markdown_table(distributions),
        "",
        "## Observation frequency",
        "",
        "Counts are saved samples for an ICAO24 address. They are not flights.",
        "",
        _markdown_table(frequency),
        "",
        "### Elapsed time between successive saved samples",
        "",
        "Gaps are the difference in `observed_at` after sorting each ICAO24 by that timestamp.",
        "A long gap means the dataset did not contain an intermediate sample. It does not identify the start or end of a flight.",
        "",
        _markdown_table(gaps),
        "",
        "## Data quality",
        "",
        f"The bounding box is the project default: latitude {BOX['lamin']} to {BOX['lamax']}, longitude {BOX['lomin']} to {BOX['lomax']}.",
        "A position older than five minutes is a stale-position screen, not a verdict that the aircraft report is unusable.",
        "",
        "### Airborne and on-ground counts",
        "",
        _markdown_table(ground_counts),
        "",
        "On-ground rows usually have no barometric altitude. A single on-ground altitude far above cruise level is a bad altitude or a bad ground flag, not an aircraft sitting on the airport at that height.",
        "",
        "### Position age",
        "",
        "`position_age_seconds` is the snapshot time minus the position time. Units are seconds.",
        "",
        _markdown_table(position_age),
        "",
        _markdown_table(quality),
        "",
        "### Unit check",
        "",
        "The median ratio of each derived column to its OpenSky source should match the processor factor.",
        "",
        _markdown_table(unit_check),
        "",
        "## Experimental screening thresholds",
        "",
        "Thresholds were applied after confirming units:",
        "",
        f"- Ground speed above {SCREEN_SPEED_KNOTS:.0f} knots uses `speed_knots`, not `velocity` in meters per second.",
        f"- Barometric altitude above {SCREEN_ALTITUDE_FT:.0f} feet uses `altitude_ft`, not `baro_altitude` in meters.",
        f"- Reported vertical rate beyond plus or minus {SCREEN_VERTICAL_FPM:.0f} feet per minute uses `vertical_rate_fpm`, not `vertical_rate` in meters per second.",
        "",
        _markdown_table(screening),
        "",
        "A civil jet cruise ground speed is often about 400 to 500 knots, so a value above 700 knots is unusual for airline traffic.",
        "It can still be a sensor spike, a unit mix-up, a fast military aircraft, or a strong tailwind added to an already high true airspeed.",
        "Airline cruise altitude is commonly 30,000 to 43,000 feet. Business jets and some military aircraft operate near or above 50,000 feet.",
        "A single OpenSky vertical-rate sample can jump because the rate is noisy and the position underneath it may be several seconds old.",
        "A steep descent can also be a normal operational descent. None of these screens identify an emergency.",
        "",
        "The most extreme saved rows are listed in `screening_examples.csv`.",
        "",
        "## Isolation Forest feasibility",
        "",
        "Isolation Forest can rank unusual saved snapshots. It cannot, by itself, decide that an aircraft is in distress, and this dataset does not contain labels for that decision.",
        "",
        "Suitable features for an airborne-only model are `altitude_ft`, `speed_knots`, `vertical_rate_fpm`, `latitude`, `longitude`, and `position_age_seconds`.",
        "Leave `calculated_vertical_rate_fpm` out of the first model. The 60-second rule leaves it missing for almost every pair created by a 30-minute ingestion schedule, so a missingness indicator would mostly rediscover the sampling interval.",
        "Drop rows with missing coordinates. Keep rows with missing altitude or speed only if the model is fit separately with a simple imputed value, such as the airborne median, and a missingness flag.",
        "Fit airborne and on-ground observations separately. Ground traffic clusters near the airport with low speed and low altitude, so a single model treats ordinary airborne flight as the unusual class.",
        "",
        "Validation has to be manual and temporal. Hold out a later day, inspect the highest scores with callsign, altitude, speed, and vertical rate, and check whether the same aircraft is scored extremely on neighboring samples.",
        "There is no emergency label, so accuracy, precision, and recall cannot be calculated yet. The contamination setting is a modeling choice, not a measured rate.",
        "",
        "The 30-minute schedule is the main limitation. Events that start and end between samples are invisible.",
        "Two successive rows for one ICAO24 are often different passes through the county, not one continuous flight.",
        "Isolation Forest on one row at a time does not see a trajectory unless the trajectory features already exist, and the calculated vertical rate usually does not.",
        "",
        "## Files",
        "",
        "Tables are CSV files in this directory. Plots are PNG files in `plots/`.",
        "",
    ]
    (REPORT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _format_cell(value) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if number.is_integer() and abs(number) < 1_000_000_000:
            return str(int(number))
        return f"{number:.4g}"
    text = str(value)
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer() and abs(number) < 1_000_000_000 and "e" not in text.lower():
        return str(int(number))
    return f"{number:.4g}"


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(_format_cell)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join("---" for _ in display.columns) + " |"
    body = ["| " + " | ".join(row) + " |" for row in display.astype(str).to_numpy()]
    return "\n".join([header, separator, *body])


def _timestamp_text(value) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y-%m-%d %H:%M:%S UTC")


if __name__ == "__main__":
    main()

"""Train the local Isolation Forest artifacts and write the evaluation report.

Azure access reads the committed dataset pointer when current.json exists,
and otherwise reads the legacy aircraft.parquet blob. It does not read
bootstrap.json. This command does not upload
blobs, call OpenSky, or start a model from the Streamlit dashboard.

From the project root:

    .\\.venv\\Scripts\\python.exe scripts\\train_anomaly_models.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from analysis.evaluation import assert_split_integrity, evaluate_frame  # noqa: E402
from analysis.isolation_forest import MODEL_A, MODEL_B, save_artifact  # noqa: E402
from dashboard.azure_data import download_committed_dataset, read_parquet_bytes  # noqa: E402
from dashboard.app import prepare_frame  # noqa: E402

REPORT_DIR = ROOT / "reports" / "anomaly"
MODEL_DIR = ROOT / "models" / "anomaly"
EDA_BASELINE = {
    "observations": 22349,
    "unique_icao24": 7401,
    "airborne": 21522,
    "on_ground": 827,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SkySafe anomaly screens on a local or Azure Parquet file.")
    parser.add_argument("--local", type=Path, help="Read this Parquet file instead of the Azure blob.")
    args = parser.parse_args()
    frame, modified = _load(args.local)
    prepared = prepare_frame(frame)
    evaluation = evaluate_frame(prepared, dataset_modified_at=modified)
    assert_split_integrity(evaluation.split_labels, prepared["observed_at"])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "plots").mkdir(parents=True, exist_ok=True)
    for artifact in evaluation.artifacts.values():
        save_artifact(artifact, MODEL_DIR)
    stats = _dataset_stats(prepared, modified)
    stats.to_csv(REPORT_DIR / "dataset_stats.csv", index=False)
    evaluation.rule_summary.to_csv(REPORT_DIR / "rule_summary.csv", index=False)
    evaluation.exclusions.to_csv(REPORT_DIR / "exclusions.csv", index=False)
    evaluation.score_summary.to_csv(REPORT_DIR / "score_distributions.csv", index=False)
    evaluation.sensitivity.to_csv(REPORT_DIR / "threshold_sensitivity.csv", index=False)
    evaluation.overlap.to_csv(REPORT_DIR / "overlap.csv", index=False)
    evaluation.correlations.to_csv(REPORT_DIR / "feature_correlations.csv", index=False)
    tops = _with_explanations(evaluation.top_observations)
    tops.to_csv(REPORT_DIR / "top_anomalies.csv", index=False)
    examples = _example_rows(evaluation)
    examples.to_csv(REPORT_DIR / "known_examples.csv", index=False)
    _split_table(evaluation.observations).to_csv(REPORT_DIR / "split_ranges.csv", index=False)
    _plots(evaluation)
    _write_report(stats, evaluation, tops, examples)
    print(f"Wrote {REPORT_DIR / 'evaluation.md'}")
    print(f"Saved models in {MODEL_DIR}")


def _load(local_path: Path | None) -> tuple[pd.DataFrame, str]:
    if local_path is not None:
        frame = pd.read_parquet(local_path, engine="pyarrow")
        modified = pd.Timestamp(local_path.stat().st_mtime, unit="s", tz="UTC").isoformat()
        print(f"Loaded local file {local_path} ({len(frame)} rows).")
        return frame, modified
    content, blob_updated, blob_name = download_committed_dataset()
    frame = read_parquet_bytes(content)
    print(
        f"Downloaded {blob_name} ({len(frame)} rows, blob last modified {blob_updated.isoformat()})."
    )
    return frame, blob_updated.isoformat()


def _dataset_stats(frame: pd.DataFrame, modified: str) -> pd.DataFrame:
    airborne = int(frame["on_ground"].eq(False).sum()) if "on_ground" in frame.columns else 0
    on_ground = int(frame["on_ground"].eq(True).sum()) if "on_ground" in frame.columns else 0
    unique = int(frame["icao24"].nunique(dropna=True)) if "icao24" in frame.columns else 0
    calculated_missing = (
        int(frame["calculated_vertical_rate_fpm"].isna().sum())
        if "calculated_vertical_rate_fpm" in frame.columns
        else len(frame)
    )
    rows = [
        ("dataset_modified_at", modified),
        ("observations", len(frame)),
        ("unique_icao24", unique),
        ("airborne", airborne),
        ("on_ground", on_ground),
        ("columns", len(frame.columns)),
        ("calculated_vertical_rate_missing", calculated_missing),
        ("eda_observations", EDA_BASELINE["observations"]),
        ("eda_unique_icao24", EDA_BASELINE["unique_icao24"]),
        ("eda_airborne", EDA_BASELINE["airborne"]),
        ("eda_on_ground", EDA_BASELINE["on_ground"]),
        ("observation_delta_from_eda", len(frame) - EDA_BASELINE["observations"]),
        ("aircraft_delta_from_eda", unique - EDA_BASELINE["unique_icao24"]),
    ]
    return pd.DataFrame(rows, columns=["item", "value"])


def _split_table(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, subset in observations.groupby("split", sort=False):
        stamps = pd.to_datetime(subset["observed_at"], utc=True, errors="coerce")
        rows.append(
            {
                "split": name,
                "observations": len(subset),
                "snapshot_timestamps": int(stamps.nunique(dropna=True)),
                "start": pd.Timestamp(stamps.min()).isoformat() if stamps.notna().any() else "",
                "end": pd.Timestamp(stamps.max()).isoformat() if stamps.notna().any() else "",
            }
        )
    return pd.DataFrame(rows)


def _with_explanations(tops: pd.DataFrame) -> pd.DataFrame:
    if tops.empty:
        return tops
    explained = tops.copy()
    explained["possible_explanation"] = explained.apply(_explain, axis=1)
    return explained


def _explain(row: pd.Series) -> str:
    notes: list[str] = []
    vertical = pd.to_numeric(row.get("vertical_rate_fpm"), errors="coerce")
    speed = pd.to_numeric(row.get("speed_knots"), errors="coerce")
    altitude = pd.to_numeric(row.get("altitude_ft"), errors="coerce")
    age = pd.to_numeric(row.get("position_age_seconds"), errors="coerce")
    on_ground = bool(row.get("on_ground")) if pd.notna(row.get("on_ground")) else False
    if pd.notna(age) and age > 300:
        notes.append(
            "The position is more than five minutes older than the snapshot. Model B can rank that age because position age is one of its features."
        )
    if pd.notna(altitude) and pd.notna(speed) and altitude >= 30000 and speed >= 450:
        notes.append(
            "High altitude and high ground speed are less common in this county sample than lower, slower traffic, so ordinary jet cruise can sit in the tail of the forest."
        )
    if pd.notna(vertical) and vertical > 6000:
        notes.append(
            "The reported climb rate is above the experimental screen. One OpenSky sample can spike, and a business jet can climb steeply while still low."
        )
    if pd.notna(vertical) and vertical < -6000:
        notes.append("The reported descent rate is below the experimental screen. A steep jet descent can also be a normal procedure.")
    if pd.notna(speed) and speed > 700:
        notes.append("Ground speed is above 700 knots, which is unusual for civil traffic and can be a bad sample or a very strong tailwind.")
    if pd.notna(speed) and 500 <= speed <= 700:
        notes.append("Ground speed in the 500s can be a jet cruise speed plus a strong tailwind.")
    if on_ground and pd.notna(altitude) and altitude > 5000:
        notes.append("An on-ground flag with a high altitude is an inconsistent saved row, not an aircraft parked at that height.")
    if (not on_ground) and pd.notna(altitude) and altitude > 45000:
        notes.append("Altitude near 47,000 to 50,000 feet can be a business-jet cruise level.")
    if on_ground and pd.notna(speed) and speed > 100:
        notes.append("On-ground speed above 100 knots can be a takeoff roll or a ground flag that does not match the movement.")
    if not notes:
        notes.append(
            "This snapshot is far from the airborne training rows on the selected features. The rank is not evidence of an emergency."
        )
    return " ".join(notes)


def _example_rows(evaluation) -> pd.DataFrame:
    """Find the callsigns reviewed in the December 15 EDA, when they are still present."""

    wanted = {"CNS1510", "EJA549", "FDX619", "LXJ567"}
    observations = evaluation.observations
    if "callsign" not in observations.columns:
        return pd.DataFrame()
    callsigns = observations["callsign"].astype("string").str.strip().str.upper()
    matched = observations.loc[callsigns.isin(wanted)].copy()
    if matched.empty:
        return matched
    rule_ids = (
        evaluation.flags.groupby("observation_id")["rule_id"].agg(lambda values: "; ".join(values.astype(str)))
        if not evaluation.flags.empty
        else pd.Series(dtype="object")
    )
    matched["rule_ids"] = matched["observation_id"].map(rule_ids).fillna("")
    columns = [
        column
        for column in (
            "callsign",
            "icao24",
            "observed_at",
            "split",
            "on_ground",
            "altitude_ft",
            "speed_knots",
            "vertical_rate_fpm",
            "rule_ids",
            "score_measurement",
            "model_flag_measurement",
            "score_contextual",
            "model_flag_contextual",
        )
        if column in matched.columns
    ]
    return matched.loc[:, columns]


def _plots(evaluation) -> None:
    _score_plot(evaluation.score_summary, REPORT_DIR / "plots" / "score_ranges.png")
    _sensitivity_plot(evaluation.sensitivity, REPORT_DIR / "plots" / "threshold_sensitivity.png")
    _correlation_plot(evaluation.correlations, REPORT_DIR / "plots" / "feature_correlations.png")


def _score_plot(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = []
    medians = []
    for _, row in summary.iterrows():
        labels.append(f"{row['model']} {row['split']}")
        medians.append(row.get("median", 0))
    ax.bar(labels, medians, color="#1f4e79")
    ax.set_ylabel("Median unusualness score")
    ax.set_title("Higher score means more unusual")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _sensitivity_plot(sensitivity: pd.DataFrame, path: Path) -> None:
    if sensitivity.empty:
        return
    validation = sensitivity.loc[sensitivity["split"].eq("validation")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for model_name, subset in validation.groupby("model"):
        ax.plot(subset["top_fraction"], subset["flag_rate"], marker="o", label=model_name)
    ax.set_xlabel("Validation cutoff (share of most unusual scores)")
    ax.set_ylabel("Flag rate")
    ax.set_title("Cutoff sensitivity on validation snapshots")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _correlation_plot(correlations: pd.DataFrame, path: Path) -> None:
    if correlations.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    contextual = correlations.loc[correlations["model"].eq(MODEL_B)]
    ax.bar(contextual["feature"], contextual["spearman_with_unusualness"], color="#1f4e79")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Spearman correlation with Model B score")
    ax.set_title("Model B test scores and each feature")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _write_report(stats: pd.DataFrame, evaluation, tops: pd.DataFrame, examples: pd.DataFrame) -> None:
    values = dict(zip(stats["item"], stats["value"], strict=True))
    lines = [
        "# SkySafe hybrid anomaly evaluation",
        "",
        "Scores are experimental unusualness ranks. They are not probabilities and they are not emergency decisions.",
        "SkySafe is not a real-time aviation safety system.",
        "",
        "## Dataset",
        "",
        f"- Blob or file time: {values['dataset_modified_at']}",
        f"- Observations: {values['observations']} (December 15 EDA: {values['eda_observations']}, delta {values['observation_delta_from_eda']})",
        f"- Unique ICAO24: {values['unique_icao24']} (EDA: {values['eda_unique_icao24']}, delta {values['aircraft_delta_from_eda']})",
        f"- Airborne: {values['airborne']} (EDA: {values['eda_airborne']})",
        f"- On ground: {values['on_ground']} (EDA: {values['eda_on_ground']})",
        f"- Missing calculated vertical rate: {values['calculated_vertical_rate_missing']}",
        "",
        "Calculated vertical rate was not used as a feature. The 30-minute schedule leaves that column empty, and a rate was not invented across those gaps.",
        "",
        "## Rules",
        "",
        _markdown(evaluation.rule_summary),
        "",
        "## Eligibility",
        "",
        "Airborne rows with a readable snapshot time, a non-negative position age, finite coordinates, and finite selected features are eligible.",
        "A rule flag does not remove a row. Small negative altitudes stay eligible.",
        "",
        _markdown(evaluation.exclusions),
        "",
        "## Chronological split",
        "",
        _markdown(_split_table(evaluation.observations)),
        "",
        "The scaler and the forest were fit on training snapshots only. The 1% cutoff was taken from validation scores and then applied to the test snapshots.",
        "",
        "## Score distributions",
        "",
        "The displayed score is the negative Isolation Forest decision function after a training-only standard scaler. Higher means more unusual.",
        "",
        _markdown(evaluation.score_summary),
        "",
        "## Threshold sensitivity",
        "",
        "The frozen cutoff is the most unusual 1% of each model's validation scores. The 0.5% and 2% rows show how the flag rate moves. They were not used to pick a cutoff from the test set.",
        "",
        _markdown(evaluation.sensitivity),
        "",
        "## Overlap on the common eligible test rows",
        "",
        _markdown(evaluation.overlap),
        "",
        "## Model B and context features",
        "",
        "Spearman correlations on the common test rows. A larger absolute correlation means that feature moves with the unusualness score.",
        "",
        _markdown(evaluation.correlations),
        "",
        "## Previously reviewed callsigns",
        "",
        "These rows are included when the current file still contains them. A rule or a score is not a confirmed emergency.",
        "",
        _markdown(examples),
        "",
        "## Highest test scores",
        "",
        "Possible explanations are hypotheses about the saved measurements. They are not confirmed events.",
        "",
        _markdown(tops),
        "",
        "## Limits",
        "",
        "There are no verified anomaly labels, so accuracy, precision, recall, F1, and ROC-AUC are not reported.",
        "A 30-minute sample cannot show a maneuver that starts and ends between snapshots.",
        "Successive rows for one ICAO24 are often different passes, not one flight.",
        "",
    ]
    (REPORT_DIR / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def _markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "_No rows._"
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(_cell)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join("---" for _ in display.columns) + " |"
    body = ["| " + " | ".join(row) + " |" for row in display.astype(str).to_numpy()]
    return "\n".join([header, separator, *body])


def _cell(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if number.is_integer() and abs(number) < 1_000_000_000:
            return str(int(number))
        return f"{number:.4g}"
    return str(value)


if __name__ == "__main__":
    main()

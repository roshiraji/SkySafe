"""Anomaly Analysis section for the Streamlit dashboard.

The section scores the table already loaded by the page. It does not train a
model and it does not download a new blob.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from analysis.inference import MODEL_NAMES, detection_label, held_out_summary
from analysis.isolation_forest import MODEL_A, MODEL_B
from dashboard.time_display import (
    EASTERN_ZONE,
    UTC_ZONE,
    active_display_zone,
    format_timestamp,
    inclusive_zone_window,
    zone_name,
    zoned_date,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "anomaly"
MODEL_LABELS = {
    MODEL_A: "Model A measurement",
    MODEL_B: "Model B contextual",
}
FLAG_LABELS = ("Rule only", "Model only", "Overlap")
DETECTION_COLORS = {
    "Rule only": "#d68910",
    "Model only": "#2e5aac",
    "Overlap": "#b03030",
    "No flag": "#9aa3ad",
    "Not model eligible": "#c5c9ce",
}
MAP_COLORS = {
    "Rule only": [214, 137, 16, 220],
    "Model only": [46, 90, 172, 220],
    "Overlap": [176, 48, 48, 220],
}
CATEGORY_LABELS = {
    "Unusual measurement": "unusual_measurement",
    "Data quality": "data_quality",
    "Isolation forest": "isolation_forest",
}


def render_anomaly_section(frame: pd.DataFrame, updated_at: object, box: object | None = None) -> None:
    """Show rule flags and the saved Isolation Forest scores for this table."""

    st.subheader("Anomaly analysis")
    st.caption(
        "Rule screens and Isolation Forest ranks are experimental. "
        "A higher score means the saved airborne snapshot looks less like the training rows. "
        "The score is not a probability of an emergency."
    )
    token = _model_token(MODEL_DIR)
    analysis = _cached_analysis(token, frame)
    table = analysis["table"]
    if not isinstance(table, pd.DataFrame):
        st.error("The anomaly table could not be built.")
        return
    messages = analysis.get("messages", {})
    metadata = analysis.get("metadata", {})
    assert isinstance(messages, dict)
    assert isinstance(metadata, dict)

    available = [name for name in MODEL_NAMES if messages.get(name) is None]
    selected = MODEL_B if MODEL_B in available else (available[0] if available else MODEL_B)
    if available:
        choice = st.segmented_control(
            "Feature configuration",
            [MODEL_LABELS[name] for name in available],
            default=MODEL_LABELS[selected],
            required=True,
            key="anomaly_model_choice",
        )
        selected = next(name for name in available if MODEL_LABELS[name] == choice)
    _show_model_status(messages, metadata, selected, updated_at)
    labeled = _label_table(table, selected)
    _show_metrics(labeled, analysis.get("flags"), selected, metadata)
    filtered = _filter_results(labeled, selected)
    _show_distribution(labeled, selected, metadata)
    _show_categories(labeled)
    _show_scatter(labeled, selected)
    _show_flag_map(filtered, box)
    _show_table(filtered)


@st.cache_data(ttl="5m", show_spinner=False)
def _cached_analysis(token: str, frame: pd.DataFrame) -> dict[str, object]:
    del token
    # Import inside the cached function so a long-running Streamlit session
    # scores with the current explanation text after this module changes.
    import importlib

    import analysis.inference as inference

    importlib.reload(inference)
    return inference.build_analysis_frame(frame, MODEL_DIR)


def _model_token(directory: Path) -> str:
    parts = []
    for name in MODEL_NAMES:
        model_path = directory / f"{name}.joblib"
        meta_path = directory / f"{name}.metadata.json"
        if model_path.is_file() and meta_path.is_file():
            parts.append(f"{name}:{model_path.stat().st_mtime_ns}:{meta_path.stat().st_mtime_ns}")
        else:
            parts.append(f"{name}:missing")
    return "|".join(parts)


def _show_model_status(messages: dict, metadata: dict, selected: str, updated_at: object) -> None:
    message = messages.get(selected)
    if message == "unavailable":
        st.info(
            "No trained model is available for this configuration. "
            "Rule screens still run. Train a local model with scripts/train_anomaly_models.py. "
            "Opening this page does not train a model.",
            title="Model unavailable",
        )
        return
    if isinstance(message, str):
        st.warning(message, title="Model schema")
        return
    details = metadata.get(selected, {})
    if not isinstance(details, dict):
        return
    features = ", ".join(details.get("feature_names", []))
    st.caption(
        f"{MODEL_LABELS[selected]} was fit on snapshots from {format_timestamp(details.get('training_start'))} "
        f"through {format_timestamp(details.get('training_end'))}. "
        f"Features: {features}. "
        f"Frozen unusualness cutoff: {details.get('score_threshold')}. "
        f"Training file time: {format_timestamp(details.get('dataset_modified_at'))}. "
        f"Current table time: {format_timestamp(updated_at)}. "
        "A newer table still uses this saved cutoff until you run the training command again."
    )


def _label_table(table: pd.DataFrame, model_name: str) -> pd.DataFrame:
    labeled = table.copy()
    labeled["detection"] = labeled.apply(lambda row: detection_label(row, model_name), axis=1)
    labeled["unusualness_score"] = pd.to_numeric(labeled.get(f"score_{model_name}"), errors="coerce")
    labeled["model_eligible"] = labeled.get(f"eligible_{model_name}", False)
    return labeled


def _show_metrics(table: pd.DataFrame, flags: object, model_name: str, metadata: dict) -> None:
    flag_frame = flags if isinstance(flags, pd.DataFrame) else pd.DataFrame()
    rule_observations = int(table["rule_flag"].sum()) if "rule_flag" in table.columns else 0
    eligible = int(table["model_eligible"].sum()) if "model_eligible" in table.columns else 0
    excluded = int(len(table) - eligible)
    model_flags = int(table["detection"].isin(["Model only", "Overlap"]).sum())
    overlap = int(table["detection"].eq("Overlap").sum())
    flagged_aircraft = table.loc[table["detection"].isin(FLAG_LABELS), "icao24"] if "icao24" in table.columns else pd.Series(dtype="object")
    st.caption("Full-table inference")
    with st.container(horizontal=True):
        st.metric("Observations evaluated", f"{len(table):,}", border=True)
        st.metric("Rule-flagged observations", f"{rule_observations:,}", border=True)
        st.metric("Model eligible", f"{eligible:,}", border=True)
        st.metric("Model excluded", f"{excluded:,}", border=True)
        flagged_rows = int(table["detection"].isin(FLAG_LABELS).sum()) if "detection" in table.columns else 0
        st.metric("Full-table model flags", f"{model_flags:,}", border=True)
        st.metric("Flagged observations", f"{flagged_rows:,}", border=True)
        st.metric("Unique flagged aircraft", f"{int(flagged_aircraft.nunique(dropna=True)):,}", border=True)
        st.metric("Individual rule flags", f"{len(flag_frame):,}", border=True)
        st.metric("Rule and model overlap", f"{overlap:,}", border=True)
    st.caption(
        "These counts score every saved row in the loaded table. "
        "The Isolation Forest cutoff was frozen on the validation snapshots, then applied to the whole table. "
        "Training-window rows are included in this inference."
    )
    _show_held_out(table, metadata, model_name)


def _show_held_out(table: pd.DataFrame, metadata: dict, model_name: str) -> None:
    summary = held_out_summary(table, metadata, model_name)
    if summary is None:
        return
    st.caption("Held-out test window")
    with st.container(horizontal=True):
        st.metric("Held-out eligible rows", f"{summary['eligible_rows']:,}", border=True)
        st.metric("Held-out model flags", f"{summary['model_flags']:,}", border=True)
        st.metric("Rows before the held-out window", f"{summary['rows_before_window']:,}", border=True)
        st.metric("Rows after the held-out window", f"{summary['rows_after_window']:,}", border=True)
    st.caption(
        f"Held-out test window: {format_timestamp(summary['test_start'])} through {format_timestamp(summary['test_end'])}. "
        f"Observations in that window: {summary['window_rows']}. "
        "The held-out flag count uses only model-eligible rows inside this saved window. "
        "The December 15, 2026 experiment is written in docs/anomaly_evaluation.md. "
        "A loaded table that has grown inside or beyond that window will show different held-out counts here."
    )


def _filter_results(table: pd.DataFrame, model_name: str) -> pd.DataFrame:
    del model_name
    working = table
    stamps = pd.to_datetime(working["observed_at"], utc=True, errors="coerce") if "observed_at" in working.columns else pd.Series(dtype="datetime64[ns, UTC]")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        zone = active_display_zone()
        if stamps.notna().any():
            start_default = zoned_date(stamps.min(), zone)
            end_default = zoned_date(stamps.max(), zone)
            selected_dates = st.date_input(
                f"Dates ({zone_name(zone)})",
                value=(start_default, end_default),
                min_value=start_default,
                max_value=end_default,
                key=f"anomaly_dates_{zone}_{start_default}_{end_default}",
                help="Inclusive calendar days in the selected time zone. The boundaries are converted to UTC before rows are kept. Model window counts stay on the saved UTC boundaries.",
            )
        else:
            selected_dates = None
            zone = active_display_zone()
        identifier = st.text_input("Aircraft identifier", key="anomaly_icao", placeholder="ICAO24")
        method = st.segmented_control(
            "Detection method",
            ["All flagged", *FLAG_LABELS],
            default="All flagged",
            required=True,
            key="anomaly_method",
        )
    categories = st.pills(
        "Anomaly category",
        list(CATEGORY_LABELS),
        selection_mode="multi",
        default=list(CATEGORY_LABELS),
        key="anomaly_categories",
    )
    filtered = working
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2 and stamps.notna().any():
        start, end = inclusive_zone_window(selected_dates[0], selected_dates[1], zone)
        filtered = filtered.loc[stamps.loc[filtered.index].ge(start) & stamps.loc[filtered.index].lt(end)]
    query = identifier.strip().lower()
    if query and "icao24" in filtered.columns:
        filtered = filtered.loc[filtered["icao24"].astype("string").str.lower().str.contains(query, na=False)]
    if method != "All flagged":
        filtered = filtered.loc[filtered["detection"].eq(method)]
    else:
        filtered = filtered.loc[filtered["detection"].isin(FLAG_LABELS)]
    selected_categories = set(categories or [])
    if selected_categories and selected_categories != set(CATEGORY_LABELS):
        filtered = filtered.loc[filtered.apply(lambda row: _category_match(row, selected_categories), axis=1)]
    return filtered


def _category_match(row: pd.Series, selected: set[str]) -> bool:
    text = str(row.get("rule_categories") or "")
    if "Unusual measurement" in selected and "unusual_measurement" in text:
        return True
    if "Data quality" in selected and "data_quality" in text:
        return True
    if "Isolation forest" in selected and row.get("detection") in {"Model only", "Overlap"}:
        return True
    return False


def _show_distribution(table: pd.DataFrame, model_name: str, metadata: dict) -> None:
    scores = pd.to_numeric(table.get("unusualness_score"), errors="coerce").dropna()
    st.markdown(f"**Unusualness scores, {MODEL_LABELS[model_name]}**")
    if scores.empty:
        st.info("No model scores are available for this table.")
        return
    details = metadata.get(model_name, {})
    threshold = pd.to_numeric(details.get("score_threshold") if isinstance(details, dict) else None, errors="coerce")
    bars = (
        alt.Chart(pd.DataFrame({"unusualness_score": scores}))
        .mark_bar(color="#5b7c99")
        .encode(
            alt.X("unusualness_score:Q", bin=alt.Bin(maxbins=40), title="Unusualness score (higher means more unusual)"),
            alt.Y("count()", title="Eligible observations"),
        )
    )
    chart = bars
    if pd.notna(threshold):
        cutoff = alt.Chart(pd.DataFrame({"cutoff": [float(threshold)], "label": ["Frozen cutoff"]})).mark_rule(
            color=DETECTION_COLORS["Overlap"],
            strokeWidth=2,
        ).encode(x=alt.X("cutoff:Q", title="Unusualness score (higher means more unusual)"))
        chart = alt.layer(bars, cutoff)
    chart = chart.properties(title="Unusualness score distribution", height=240)
    st.altair_chart(chart, width="stretch", alt="Distribution of Isolation Forest unusualness scores")
    if pd.notna(threshold):
        st.caption(
            f"The vertical line is the frozen cutoff at {float(threshold):.4f}. "
            "Scores at or above that line are model flags. The score is a relative rank. It is not a probability."
        )
    else:
        st.caption("The score is a relative rank. It is not a probability.")


def _show_categories(table: pd.DataFrame) -> None:
    flagged = table.loc[table["detection"].isin(FLAG_LABELS)]
    if flagged.empty:
        return
    counts = flagged["detection"].value_counts().rename_axis("detection").reset_index(name="observations")
    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            alt.X("detection:N", title="Detection method", sort=list(FLAG_LABELS)),
            alt.Y("observations:Q", title="Flagged observations"),
            alt.Color(
                "detection:N",
                scale=alt.Scale(domain=list(DETECTION_COLORS), range=list(DETECTION_COLORS.values())),
                title="Detection",
            ),
        )
        .properties(title="Flagged observations by detection method", height=220)
    )
    st.altair_chart(chart, width="stretch", alt="Counts of rule-only, model-only, and overlapping flags")


def _show_scatter(table: pd.DataFrame, model_name: str) -> None:
    del model_name
    needed = {"altitude_ft", "speed_knots", "detection"}
    if not needed.issubset(table.columns):
        return
    points = table.dropna(subset=["altitude_ft", "speed_knots"]).copy()
    eligible = points.loc[points["model_eligible"].eq(True)] if "model_eligible" in points.columns else points
    flagged = eligible.loc[eligible["detection"].isin(FLAG_LABELS)]
    background = eligible.loc[~eligible["detection"].isin(FLAG_LABELS)]
    if len(background) > 4000:
        background = background.sample(4000, random_state=42)
    plotted = pd.concat([background, flagged], ignore_index=True)
    if plotted.empty:
        st.info("Altitude and ground speed are not available for a scatter plot.")
        return
    tooltip = [
        alt.Tooltip("icao24:N", title="ICAO24"),
        alt.Tooltip("callsign:N", title="Callsign"),
        alt.Tooltip("altitude_ft:Q", title="Altitude (ft)", format=",.1f"),
        alt.Tooltip("speed_knots:Q", title="Ground speed (knots)", format=",.1f"),
        alt.Tooltip("detection:N", title="Detection"),
        alt.Tooltip("unusualness_score:Q", title="Unusualness score", format=".4f"),
    ]
    if "observed_at" in plotted.columns:
        plotted["observed_label"] = plotted["observed_at"].map(format_timestamp)
        tooltip.append(
            alt.Tooltip("observed_label:N", title=f"Observed at ({zone_name(active_display_zone())})")
        )
    chart = (
        alt.Chart(plotted)
        .mark_circle(size=40, opacity=0.7)
        .encode(
            alt.X("speed_knots:Q", title="Ground speed (knots)"),
            alt.Y("altitude_ft:Q", title="Barometric altitude (feet)"),
            alt.Color(
                "detection:N",
                scale=alt.Scale(domain=list(DETECTION_COLORS), range=list(DETECTION_COLORS.values())),
                title="Detection",
            ),
            tooltip=tooltip,
        )
        .properties(title="Altitude versus ground speed", height=320)
    )
    st.altair_chart(chart, width="stretch", alt="Altitude versus ground speed with detection labels")
    st.caption("Unflagged points may be sampled so the flagged points stay visible. The table below lists every filtered flag.")


def _show_flag_map(filtered: pd.DataFrame, box: object | None) -> None:
    from dashboard.app import MAP_PIXEL_HEIGHT, MAP_PIXEL_WIDTH, bounding_polygon_layer, map_view_state

    st.markdown("**Flagged observation map**")
    st.caption("Markers are saved positions that match the filters. They are not live tracking.")
    st.markdown(
        ":orange[Rule only] · :blue[Model only] · :red[Overlap]. "
        "The outline is the monitored bounding box."
    )
    if filtered.empty or not {"latitude", "longitude"}.issubset(filtered.columns):
        st.info("No flagged rows in the current filter have a map point.")
        return
    points = filtered.dropna(subset=["latitude", "longitude"]).copy()
    usable = points["latitude"].between(-90, 90) & points["longitude"].between(-180, 180)
    points = points.loc[usable]
    if points.empty:
        st.info("The filtered flags do not have usable coordinates.")
        return
    points["color"] = points["detection"].map(MAP_COLORS)
    points["color"] = points["color"].apply(lambda value: value if isinstance(value, list) else [154, 163, 173, 180])
    layers: list[pdk.Layer] = []
    if box is not None:
        layers.append(bounding_polygon_layer(box))
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[longitude, latitude]",
            get_fill_color="color",
            get_radius=120,
            radius_min_pixels=5,
            radius_max_pixels=10,
            pickable=True,
        )
    )
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=map_view_state(box),
        map_provider="carto",
        map_style="light",
        tooltip={"text": "{callsign} {icao24}\n{detection}\n{rule_explanation}"},
    )
    st.pydeck_chart(
        deck,
        height=MAP_PIXEL_HEIGHT,
        width=MAP_PIXEL_WIDTH,
        alt="Map of filtered anomaly flags inside the monitored bounding box",
    )


def _show_table(filtered: pd.DataFrame) -> None:
    columns = [
        column
        for column in (
            "icao24",
            "callsign",
            "observed_at",
            "detection",
            "rule_explanation",
            "unusualness_score",
            "altitude_ft",
            "speed_knots",
            "vertical_rate_fpm",
            "latitude",
            "longitude",
            "position_age_seconds",
            "rule_ids",
            "rule_categories",
        )
        if column in filtered.columns
    ]
    display = filtered.loc[:, columns].copy() if columns else filtered.copy()
    if "observed_at" in display.columns:
        stamps = pd.to_datetime(display["observed_at"], utc=True, errors="coerce")
        utc_times = stamps.map(lambda value: format_timestamp(value, UTC_ZONE))
        eastern_times = stamps.map(lambda value: format_timestamp(value, EASTERN_ZONE))
        display = display.drop(columns=["observed_at"])
        insert_at = 2 if "callsign" in display.columns else 1
        display.insert(insert_at, "Observed at (Eastern Time)", eastern_times)
        display.insert(insert_at, "Observed at (UTC)", utc_times)
    for column, digits in (("latitude", 5), ("longitude", 5), ("unusualness_score", 4)):
        if column in display.columns:
            numbers = pd.to_numeric(display[column], errors="coerce")
            display[column] = numbers.map(lambda value, places=digits: "" if pd.isna(value) else f"{float(value):.{places}f}")
    for column in ("altitude_ft", "speed_knots", "vertical_rate_fpm", "position_age_seconds"):
        if column in display.columns:
            numbers = pd.to_numeric(display[column], errors="coerce")
            display[column] = numbers.map(lambda value: "" if pd.isna(value) else f"{float(value):,.1f}")
    display = display.rename(
        columns={
            "icao24": "ICAO24",
            "callsign": "Callsign",
            "detection": "Detection",
            "rule_explanation": "Rule explanation",
            "unusualness_score": "Unusualness score",
            "altitude_ft": "Altitude (ft)",
            "speed_knots": "Ground speed (knots)",
            "vertical_rate_fpm": "Vertical rate (ft/min)",
            "latitude": "Latitude",
            "longitude": "Longitude",
            "position_age_seconds": "Position age (seconds)",
            "rule_ids": "Rule ids",
            "rule_categories": "Rule categories",
        }
    )
    if "Unusualness score" in display.columns:
        display = display.sort_values("Unusualness score", ascending=False, na_position="last")
    aircraft = int(display["ICAO24"].nunique(dropna=True)) if "ICAO24" in display.columns else 0
    st.caption(f"Filtered results: {len(display):,} flagged observations for {aircraft:,} aircraft.")
    st.dataframe(display, width="stretch", hide_index=True, alt="Filtered anomaly results sorted by unusualness score")
    st.download_button(
        "Download filtered results",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="skysafe_anomaly_results.csv",
        mime="text/csv",
        key="anomaly_csv",
    )

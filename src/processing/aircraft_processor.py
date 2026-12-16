
import io
import json
from pathlib import Path

import pandas as pd

from ingestion.opensky_client import state_vectors_to_records

# Columns that participate in unit conversion and time ordering.
_NUMERIC_COLUMNS = (
    "time",
    "time_position",
    "last_contact",
    "longitude",
    "latitude",
    "baro_altitude",
    "velocity",
    "true_track",
    "vertical_rate",
    "geo_altitude",
)


def load_aircraft_data(raw_directory="data/raw"):
    """
    Load all saved OpenSky snapshots into a DataFrame.
    """

    records = []

    # Find all saved aircraft JSON files
    files = sorted(
        Path(raw_directory).glob("states_*.json")
    )

    # Read each snapshot. One bad file does not discard the others.
    for file_path in files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
            records.extend(records_from_snapshot(payload))
        except (OSError, json.JSONDecodeError, UnicodeError, ValueError, TypeError):
            continue

    # Convert records into a Pandas DataFrame
    df = pd.DataFrame(records)

    return df


def clean_aircraft_data(df):
    """
    Clean observations and convert aviation units.
    """

    if df.empty:
        return df.copy()

    df = df.copy()

    # Convert meters to feet
    df["altitude_ft"] = df["baro_altitude"] * 3.28084

    # Convert meters/second to knots
    df["speed_knots"] = df["velocity"] * 1.94384

    # Convert vertical rate to feet/minute
    df["vertical_rate_fpm"] = (
        df["vertical_rate"] * 196.8504
    )

    # Convert Unix timestamps to UTC datetimes
    df["observed_at"] = pd.to_datetime(
        df["time"],
        unit="s",
        utc=True
    )

    df["position_at"] = pd.to_datetime(
        df["time_position"],
        unit="s",
        utc=True
    )

    # Calculate how old each reported position is
    df["position_age_seconds"] = (
        df["observed_at"] - df["position_at"]
    ).dt.total_seconds()

    # Repeated copies of the same position inside one snapshot keep the first row.
    # source_snapshot is part of the key when it is present, so the same
    # position reported by two different snapshots stays two observations.
    identity = ["icao24", "time_position", "longitude", "latitude"]
    if "source_snapshot" in df.columns:
        identity = ["source_snapshot", *identity]
    present = [column for column in identity if column in df.columns]
    df = df.drop_duplicates(subset=present)

    # Organize by aircraft and observation time
    df = df.sort_values(
        by=["icao24", "observed_at"],
        kind="mergesort",
    )

    return df


def calculate_trajectory_changes(df):
    """
    Calculate changes between successive aircraft observations.
    """

    df = df.copy()

    # Order observations by aircraft and position time
    df = df.sort_values(
        ["icao24", "position_at"],
        kind="mergesort",
    )

    aircraft = df.groupby("icao24")

    # Time difference between positions
    df["time_delta_seconds"] = (
        aircraft["position_at"]
        .diff()
        .dt.total_seconds()
    )

    # Altitude change
    df["altitude_change_ft"] = (
        aircraft["altitude_ft"].diff()
    )

    # Ground speed change
    df["speed_change_knots"] = (
        aircraft["speed_knots"].diff()
    )

    # Average altitude change per minute
    valid_interval = (
        df["time_delta_seconds"].gt(0)
        & df["time_delta_seconds"].le(60)
    )

    df["calculated_vertical_rate_fpm"] = (
        df["altitude_change_ft"]
        / df["time_delta_seconds"]
        * 60
    ).where(valid_interval)

    return df


def records_from_snapshot(payload):
    """Return state-vector records from one OpenSky JSON object.

    Raises ValueError when the document is not a JSON object. Individual
    state entries that are not lists are ignored by the existing parser.
    """

    if not isinstance(payload, dict):
        raise ValueError("OpenSky snapshot must be a JSON object.")
    return state_vectors_to_records(payload)


def _usable_icao24(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def transform_aircraft_frame(df):
    """Clean one observation table and calculate movement between positions.

    Rows without an ICAO24 are dropped so missing identifiers are not grouped
    together as one aircraft. Numeric fields that cannot be parsed become
    missing values and do not stop the rest of the table.
    """

    if df.empty or "icao24" not in df.columns:
        return df.iloc[0:0].copy()

    working = df.copy()
    ident = working["icao24"].map(_usable_icao24)
    working = working.loc[ident.notna()].copy()
    if working.empty:
        return working
    working["icao24"] = ident.loc[ident.notna()]

    for column in _NUMERIC_COLUMNS:
        if column in working.columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")

    return calculate_trajectory_changes(clean_aircraft_data(working))


def process_observation_records(records):
    """Turn parsed state-vector records into the dashboard table."""

    if not records:
        return pd.DataFrame()
    return transform_aircraft_frame(pd.DataFrame(records))


def dataframe_to_parquet_bytes(df):
    """Serialize a processed table with the same Parquet settings as local saves."""

    buffer = io.BytesIO()
    df.to_parquet(buffer, engine="pyarrow", index=False)
    return buffer.getvalue()


def save_processed_data(df, output_path="data/processed/aircraft.parquet"):
    """
    Save the cleaned DataFrame as a Parquet file.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        output,
        engine="pyarrow",
        index=False
    )

    return output


def main():
    df = load_aircraft_data()

    if df.empty:
        print("No aircraft observations found.")
        return

    trajectory_df = transform_aircraft_frame(df)
    if trajectory_df.empty:
        print("No aircraft observations found.")
        return

    output = save_processed_data(trajectory_df)

    print(f"Processed {len(trajectory_df)} observations.")
    print(f"Saved processed data to {output}")

    print(
        trajectory_df[
            ["icao24", "callsign", "altitude_ft", "speed_knots"]
        ].head()
    )


if __name__ == "__main__":
    main()

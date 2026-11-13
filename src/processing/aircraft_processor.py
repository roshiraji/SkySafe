
import json
from pathlib import Path

import pandas as pd

from ingestion.opensky_client import state_vectors_to_records


def load_aircraft_data(raw_directory="data/raw"):
    """
    Load all saved OpenSky snapshots into a DataFrame.
    """

    records = []

    # Find all saved aircraft JSON files
    files = sorted(
        Path(raw_directory).glob("states_*.json")
    )

    # Read each snapshot
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        aircraft = state_vectors_to_records(payload)
        records.extend(aircraft)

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

    # Remove duplicate observations
    df = df.drop_duplicates(
        subset=["icao24", "time_position", "longitude", "latitude"]
    )

    # Organize by aircraft and observation time
    df = df.sort_values(
        by=["icao24", "observed_at"]
    )

    return df


def calculate_trajectory_changes(df):
    """
    Calculate changes between successive aircraft observations.
    """

    df = df.copy()

    # Order observations by aircraft and position time
    df = df.sort_values(
        ["icao24", "position_at"]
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

    cleaned_df = clean_aircraft_data(df)

    trajectory_df = calculate_trajectory_changes(cleaned_df)

    output = save_processed_data(trajectory_df)

    print(f"Processed {len(cleaned_df)} observations.")
    print(f"Saved processed data to {output}")

    print(
        cleaned_df[
            ["icao24", "callsign", "altitude_ft", "speed_knots"]
        ].head()
    )


if __name__ == "__main__":
    main()

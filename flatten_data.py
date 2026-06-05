import pandas as pd
import json
from db_connection import engine

def get_flattened_data():

    df = pd.read_sql("""
    SELECT der_name, mqtt_time, readings_data
    FROM der_readings_new
    """, engine)

    json_df = pd.json_normalize(
        df["readings_data"].apply(json.loads)
    )

    final_df = pd.concat(
        [df[["der_name", "mqtt_time"]], json_df],
        axis=1
    )

    final_df.columns = (
        final_df.columns
        .str.replace("Data.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace(" ", "_", regex=False)
        .str.strip()
        .str.lower()
    )

    phase_cols = [
        "current_phase_1",
        "current_phase_2",
        "current_phase_3"
    ]

    final_df["current_max"] = final_df[phase_cols].max(axis=1)
    final_df["current_min"] = final_df[phase_cols].min(axis=1)

    final_df["current_imbalance"] = (
        final_df["current_max"] -
        final_df["current_min"]
    )

    final_df["calc_current_avg"] = (
        final_df[phase_cols].mean(axis=1)
    )

    final_df["avg_diff"] = (
        final_df["current_average"] -
        final_df["calc_current_avg"]
    )

    final_df["mqtt_time"] = pd.to_datetime(
        final_df["mqtt_time"]
    )

    final_df["datetime"] = pd.to_datetime(
        final_df["datetime"]
    )

    return final_df
import pandas as pd
import numpy as np

from flatten_data import get_flattened_data

# --------------------------------------------------
# Load Data
# --------------------------------------------------

df = get_flattened_data()

print("Rows:", len(df))

df["date"] = df["datetime"].dt.date

# --------------------------------------------------
# Daily Features
# --------------------------------------------------

daily = (
    df.groupby(["der_name", "date"])
      .agg(
          start_time=("datetime", "min"),
          stop_time=("datetime", "max"),
          avg_power=("active_power_total", "mean"),
          avg_current=("current_average", "mean"),
          energy_start=("forward_active_energy", "min"),
          energy_end=("forward_active_energy", "max"),
          records=("datetime", "count")
      )
      .reset_index()
)

daily["runtime_minutes"] = (
    daily["stop_time"] -
    daily["start_time"]
).dt.total_seconds() / 60

daily["daily_energy"] = (
    daily["energy_end"] -
    daily["energy_start"]
)

# --------------------------------------------------
# Baseline Creation
# --------------------------------------------------

daily = daily.sort_values(
    ["der_name", "date"]
)

baseline_cols = [
    "runtime_minutes",
    "avg_power",
    "avg_current",
    "daily_energy"
]

for col in baseline_cols:

    daily[f"baseline_{col}"] = (
        daily.groupby("der_name")[col]
        .transform(
            lambda x:
            x.shift(1)
             .rolling(
                 window=30,
                 min_periods=7
             )
             .median()
        )
    )

# --------------------------------------------------
# Start / Stop Baselines
# --------------------------------------------------

daily["start_minutes"] = (
    daily["start_time"].dt.hour * 60 +
    daily["start_time"].dt.minute
)

daily["stop_minutes"] = (
    daily["stop_time"].dt.hour * 60 +
    daily["stop_time"].dt.minute
)

daily["baseline_start"] = (
    daily.groupby("der_name")["start_minutes"]
    .transform(
        lambda x:
        x.shift(1)
         .rolling(30, min_periods=7)
         .median()
    )
)

daily["baseline_stop"] = (
    daily.groupby("der_name")["stop_minutes"]
    .transform(
        lambda x:
        x.shift(1)
         .rolling(30, min_periods=7)
         .median()
    )
)

# --------------------------------------------------
# Data Quality Score
# --------------------------------------------------

dq_results = []

for (der, day), g in df.groupby(
    ["der_name", "date"]
):

    g = g.sort_values("datetime")

    interval_series = (
        g["datetime"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    if len(interval_series):
        interval_minutes = (
            interval_series.mode().iloc[0]
            / 60
        )
    else:
        interval_minutes = 15

    expected_records = max(
        int(1440 / interval_minutes),
        1
    )

    received_records = len(g)

    completeness = min(
        (received_records / expected_records) * 100,
        100
    )

    gaps = (
        g["datetime"]
        .diff()
        .dt.total_seconds()
        .div(60)
        .fillna(interval_minutes)
    )

    missing = (
        gaps - interval_minutes
    ).clip(lower=0)

    total_missing = missing.sum()

    largest_missing = missing.max()

    total_gap_penalty = (
        total_missing / 1440
    ) * 100

    largest_gap_penalty = (
        largest_missing / 1440
    ) * 100

    gap_score = (
        100 -
        (
            0.7 * total_gap_penalty +
            0.3 * largest_gap_penalty
        )
    )

    gap_score = max(
        min(gap_score, 100),
        0
    )

    dq_score = (
        0.7 * completeness +
        0.3 * gap_score
    )

    dq_score = min(dq_score, 100)

    dq_results.append(
        [der, day, dq_score]
    )

dq_df = pd.DataFrame(
    dq_results,
    columns=[
        "der_name",
        "date",
        "DataQualityScore"
    ]
)

daily = daily.merge(
    dq_df,
    on=["der_name", "date"],
    how="left"
)

# --------------------------------------------------
# Timing Score
# --------------------------------------------------

daily["baseline_runtime_minutes"] = (
    daily["baseline_runtime_minutes"]
    .replace(0, np.nan)
)

daily["start_dev"] = (
    abs(
        daily["start_minutes"] -
        daily["baseline_start"]
    )
    /
    daily["baseline_runtime_minutes"]
) * 100

daily["stop_dev"] = (
    abs(
        daily["stop_minutes"] -
        daily["baseline_stop"]
    )
    /
    daily["baseline_runtime_minutes"]
) * 100

daily["runtime_dev"] = (
    abs(
        daily["runtime_minutes"] -
        daily["baseline_runtime_minutes"]
    )
    /
    daily["baseline_runtime_minutes"]
) * 100

daily["TimingScore"] = (
    100 -
    (
        0.3 * daily["start_dev"] +
        0.3 * daily["stop_dev"] +
        0.4 * daily["runtime_dev"]
    )
)

daily["TimingScore"] = (
    daily["TimingScore"]
    .clip(0, 100)
)

# --------------------------------------------------
# Energy Score
# --------------------------------------------------

import numpy as np

# --------------------------------------------------
# Power Deviation
# --------------------------------------------------

power_dev = np.where(
    daily["baseline_avg_power"].isna(),
    np.nan,
    np.where(
        daily["baseline_avg_power"] <= 0,
        0,
        np.minimum(
            (
                np.abs(
                    daily["avg_power"]
                    - daily["baseline_avg_power"]
                )
                / daily["baseline_avg_power"]
            ) * 100,
            100
        )
    )
)

# --------------------------------------------------
# Current Deviation
# --------------------------------------------------

current_dev = np.where(
    daily["baseline_avg_current"].isna(),
    np.nan,
    np.where(
        daily["baseline_avg_current"] <= 0,
        0,
        np.minimum(
            (
                np.abs(
                    daily["avg_current"]
                    - daily["baseline_avg_current"]
                )
                / daily["baseline_avg_current"]
            ) * 100,
            100
        )
    )
)

# --------------------------------------------------
# Energy Deviation
# --------------------------------------------------

energy_dev = np.where(
    daily["baseline_daily_energy"].isna(),
    np.nan,
    np.where(
        daily["baseline_daily_energy"] <= 0,
        0,
        np.minimum(
            (
                np.abs(
                    daily["daily_energy"]
                    - daily["baseline_daily_energy"]
                )
                / daily["baseline_daily_energy"]
            ) * 100,
            100
        )
    )
)

daily["power_dev"] = power_dev
daily["current_dev"] = current_dev
daily["energy_dev"] = energy_dev

# --------------------------------------------------
# Energy Score
# --------------------------------------------------

daily["EnergyScore"] = (
    100
    - (
        0.35 * daily["power_dev"]
        + 0.25 * daily["current_dev"]
        + 0.40 * daily["energy_dev"]
    )
).clip(0, 100)
# --------------------------------------------------
# Remove Rows Without Baseline
# --------------------------------------------------

daily = daily.dropna(
    subset=[
        "TimingScore",
        "EnergyScore"
    ]
)

# --------------------------------------------------
# Final QoS
# --------------------------------------------------

daily["QoS"] = (
      0.20 * daily["DataQualityScore"]
    + 0.40 * daily["TimingScore"]
    + 0.40 * daily["EnergyScore"]
)

daily["QoS"] = (
    daily["QoS"]
    .clip(0, 100)
    .round(2)
)

# --------------------------------------------------
# Output
# --------------------------------------------------

result = daily[
    [
        "der_name",
        "date",
        "DataQualityScore",
        "TimingScore",
        "EnergyScore",
        "QoS"
    ]
]

print(result.head(20))

result.to_csv(
    "daily_qos_score.csv",
    index=False
)

print("\nQoS score saved to daily_qos_score.csv")

print("\nQoS Statistics")
print(
    result[
        [
            "DataQualityScore",
            "TimingScore",
            "EnergyScore",
            "QoS"
        ]
    ].describe()
)

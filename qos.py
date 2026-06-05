import pandas as pd
import numpy as np

from flatten_data import get_flattened_data

# ==================================================
# CONFIGURATION
# ==================================================

POWER_ON_THRESHOLD = 5

ROLLING_HISTORY = 8
MIN_HISTORY = 4

# ==================================================
# LOAD DATA
# ==================================================

df = get_flattened_data()

print("Rows:", len(df))

df["datetime"] = pd.to_datetime(df["datetime"])

# ==================================================
# CREATE 5-MINUTE SLOTS
# ==================================================

df["slot_time"] = df["datetime"].dt.floor("5min")

df["date"] = df["slot_time"].dt.date

df["weekday"] = df["slot_time"].dt.dayofweek

df["slot"] = df["slot_time"].dt.strftime("%H:%M")

# ==================================================
# SLOT AGGREGATION
# ==================================================

slot_df = (
    df.groupby(
        [
            "der_name",
            "date",
            "weekday",
            "slot"
        ]
    )
    .agg(
        avg_power=(
            "active_power_total",
            "mean"
        ),
        avg_current=(
            "current_average",
            "mean"
        ),
        energy_start=(
            "forward_active_energy",
            "min"
        ),
        energy_end=(
            "forward_active_energy",
            "max"
        ),
        records=(
            "datetime",
            "count"
        )
    )
    .reset_index()
)

slot_df["slot_energy"] = (
    slot_df["energy_end"]
    -
    slot_df["energy_start"]
)

# ==================================================
# ON / OFF STATE
# ==================================================

slot_df["actual_on"] = (
    slot_df["avg_power"]
    > POWER_ON_THRESHOLD
).astype(int)

# ==================================================
# SORT
# ==================================================

slot_df = slot_df.sort_values(
    [
        "der_name",
        "weekday",
        "slot",
        "date"
    ]
)

# ==================================================
# BASELINES
# ==================================================

baseline_cols = [
    "avg_power",
    "avg_current",
    "slot_energy",
    "actual_on"
]

for col in baseline_cols:

    slot_df[f"baseline_{col}"] = (
        slot_df.groupby(
            [
                "der_name",
                "weekday",
                "slot"
            ]
        )[col]
        .transform(
            lambda x:
            x.shift(1)
             .rolling(
                 window=ROLLING_HISTORY,
                 min_periods=MIN_HISTORY
             )
             .median()
        )
    )

# ==================================================
# POWER SCORE
# ==================================================

slot_df["PowerScore"] = np.where(
    slot_df["baseline_avg_power"] > 0,
    (
        100
        *
        (
            1
            -
            np.minimum(
                np.abs(
                    slot_df["avg_power"]
                    -
                    slot_df["baseline_avg_power"]
                )
                /
                slot_df["baseline_avg_power"],
                1
            )
        )
    ),
    np.nan
)

# ==================================================
# CURRENT SCORE
# ==================================================

slot_df["CurrentScore"] = np.where(
    slot_df["baseline_avg_current"] > 0,
    (
        100
        *
        (
            1
            -
            np.minimum(
                np.abs(
                    slot_df["avg_current"]
                    -
                    slot_df["baseline_avg_current"]
                )
                /
                slot_df["baseline_avg_current"],
                1
            )
        )
    ),
    np.nan
)

# ==================================================
# ENERGY SCORE
# ==================================================

slot_df["EnergyComponent"] = np.where(
    slot_df["baseline_slot_energy"] > 0,
    (
        100
        *
        (
            1
            -
            np.minimum(
                np.abs(
                    slot_df["slot_energy"]
                    -
                    slot_df["baseline_slot_energy"]
                )
                /
                slot_df["baseline_slot_energy"],
                1
            )
        )
    ),
    np.nan
)

# ==================================================
# FINAL ENERGY SCORE
# ==================================================

slot_df["EnergyScore"] = (
      0.40 * slot_df["PowerScore"]
    + 0.20 * slot_df["CurrentScore"]
    + 0.40 * slot_df["EnergyComponent"]
)

slot_df["EnergyScore"] = (
    slot_df["EnergyScore"]
    .clip(0, 100)
)

# ==================================================
# TIMING SCORE
# ==================================================

slot_df["on_probability"] = (
    slot_df["baseline_actual_on"]
    .fillna(0)
)

slot_df["TimingScore"] = np.where(
    slot_df["actual_on"] == 1,
    slot_df["on_probability"] * 100,
    (1 - slot_df["on_probability"]) * 100
)

slot_df["TimingScore"] = (
    slot_df["TimingScore"]
    .clip(0, 100)
)

# ==================================================
# DATA QUALITY SCORE
# ==================================================

slot_df["Completeness"] = np.where(
    slot_df["records"] >= 1,
    100,
    0
)

slot_df["Validity"] = 100

slot_df["DataQualityScore"] = (
      0.7 * slot_df["Completeness"]
    + 0.3 * slot_df["Validity"]
)

# ==================================================
# SLOT QoS
# ==================================================

slot_df["QoS"] = (
      0.20 * slot_df["DataQualityScore"]
    + 0.40 * slot_df["TimingScore"]
    + 0.40 * slot_df["EnergyScore"]
)

slot_df["QoS"] = (
    slot_df["QoS"]
    .clip(0, 100)
    .round(2)
)

# ==================================================
# REMOVE NO-BASELINE ROWS
# ==================================================

slot_df = slot_df.dropna(
    subset=[
        "EnergyScore"
    ]
)

# ==================================================
# DAILY QoS
# ==================================================

daily_qos = (
    slot_df.groupby(
        [
            "der_name",
            "date"
        ]
    )
    .agg(
        DataQualityScore=(
            "DataQualityScore",
            "mean"
        ),
        TimingScore=(
            "TimingScore",
            "mean"
        ),
        EnergyScore=(
            "EnergyScore",
            "mean"
        ),
        QoS=(
            "QoS",
            "mean"
        )
    )
    .reset_index()
)

daily_qos["QoS"] = (
    daily_qos["QoS"]
    .round(2)
)

# ==================================================
# WEEKLY QoS
# ==================================================

daily_qos["date"] = pd.to_datetime(
    daily_qos["date"]
)

daily_qos["week"] = (
    daily_qos["date"]
    .dt.isocalendar()
    .week
)

weekly_qos = (
    daily_qos.groupby(
        [
            "der_name",
            "week"
        ]
    )
    .agg(
        QoS=("QoS", "mean")
    )
    .reset_index()
)

weekly_qos["QoS"] = (
    weekly_qos["QoS"]
    .round(2)
)

# ==================================================
# MONTHLY QoS
# ==================================================

daily_qos["month"] = (
    daily_qos["date"]
    .dt.to_period("M")
)

monthly_qos = (
    daily_qos.groupby(
        [
            "der_name",
            "month"
        ]
    )
    .agg(
        QoS=("QoS", "mean")
    )
    .reset_index()
)

monthly_qos["QoS"] = (
    monthly_qos["QoS"]
    .round(2)
)

# ==================================================
# SAVE OUTPUTS
# ==================================================

slot_df.to_csv(
    "slot_qos_score.csv",
    index=False
)

daily_qos.to_csv(
    "daily_qos_score.csv",
    index=False
)

weekly_qos.to_csv(
    "weekly_qos_score.csv",
    index=False
)

monthly_qos.to_csv(
    "monthly_qos_score.csv",
    index=False
)

# ==================================================
# STATS
# ==================================================

print("\nSlot QoS Statistics")
print(
    slot_df[
        [
            "DataQualityScore",
            "TimingScore",
            "EnergyScore",
            "QoS"
        ]
    ].describe()
)

print("\nDaily QoS Statistics")
print(
    daily_qos[
        [
            "DataQualityScore",
            "TimingScore",
            "EnergyScore",
            "QoS"
        ]
    ].describe()
)

print("\nFiles Saved:")
print("slot_qos_score.csv")
print("daily_qos_score.csv")
print("weekly_qos_score.csv")
print("monthly_qos_score.csv")
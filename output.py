import pandas as pd
import numpy as np

from flatten_data import get_flattened_data

# ==========================================
# CONFIG
# ==========================================

POWER_ON_THRESHOLD = 5

ROLLING_WINDOW = 21
MIN_HISTORY = 7

# ==========================================
# LOAD
# ==========================================

df = get_flattened_data()

df["datetime"] = pd.to_datetime(df["datetime"])

# ==========================================
# DATE FIELDS
# ==========================================

df["date"] = df["datetime"].dt.date

df["slot_time"] = (
    df["datetime"]
    .dt.floor("5min")
)

df["slot"] = (
    df["slot_time"]
    .dt.strftime("%H:%M")
)

# ==========================================
# DAILY DATA QUALITY
# ==========================================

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
        interval_minutes = 4

    expected_records = max(
        int(1440 / interval_minutes),
        1
    )

    received_records = len(g)

    completeness = min(
        (
            received_records
            /
            expected_records
        ) * 100,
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
        100
        -
        (
            0.7 * total_gap_penalty
            +
            0.3 * largest_gap_penalty
        )
    )

    dq_score = (
        0.7 * completeness
        +
        0.3 * gap_score
    )

    dq_results.append(
        [
            der,
            day,
            dq_score
        ]
    )

dq_df = pd.DataFrame(
    dq_results,
    columns=[
        "der_name",
        "date",
        "DataQualityScore"
    ]
)

# ==========================================
# SLOT AGGREGATION
# ==========================================

slot_df = (
    df.groupby(
        [
            "der_name",
            "date",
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

# ==========================================
# ON/OFF
# ==========================================

slot_df["actual_on"] = (
    slot_df["avg_power"]
    > POWER_ON_THRESHOLD
).astype(int)

# ==========================================
# BASELINES
# ==========================================

slot_df = slot_df.sort_values(
    [
        "der_name",
        "slot",
        "date"
    ]
)

baseline_cols = [
    "avg_power",
    "avg_current",
    "slot_energy"
]

for col in baseline_cols:

    slot_df[f"baseline_{col}"] = (
        slot_df.groupby(
            ["der_name", "slot"]
        )[col]
        .transform(
            lambda x:
            x.shift(1)
             .rolling(
                 window=ROLLING_WINDOW,
                 min_periods=MIN_HISTORY
             )
             .median()
        )
    )






# ==========================================
# SCORING FUNCTION
# ==========================================

def similarity_score(actual, baseline):

    return np.where(
        baseline > 0.001,
        (
            100
            *
            (
                1
                -
                np.minimum(
                    np.abs(actual - baseline)
                    /
                    baseline,
                    1
                )
            )
        ),
        100
    )

# ==========================================
# ENERGY QoS
# ==========================================

slot_df["PowerScore"] = similarity_score(
    slot_df["avg_power"],
    slot_df["baseline_avg_power"]
)

slot_df["CurrentScore"] = similarity_score(
    slot_df["avg_current"],
    slot_df["baseline_avg_current"]
)

slot_df["EnergyComponent"] = similarity_score(
    slot_df["slot_energy"],
    slot_df["baseline_slot_energy"]
)

slot_df["EnergyQoS"] = (
      0.40 * slot_df["PowerScore"]
    + 0.20 * slot_df["CurrentScore"]
    + 0.40 * slot_df["EnergyComponent"]
)







# ==========================================
# TIMING QoS
# ==========================================

slot_df["on_probability"] = (
    slot_df.groupby(
        ["der_name", "slot"]
    )["actual_on"]
    .transform(
        lambda x:
        x.shift(1)
         .rolling(
             window=ROLLING_WINDOW,
             min_periods=MIN_HISTORY
         )
         .mean()
    )
)

# Neutral probability when history is insufficient

slot_df["on_probability"] = (
    slot_df["on_probability"]
    .fillna(0.5)
)

# Expected state

slot_df["expected_on"] = (
    slot_df["on_probability"] >= 0.6
).astype(int)

# Match expected vs actual

match_mask = (
    slot_df["expected_on"]
    ==
    slot_df["actual_on"]
)

# Confidence weighted mismatch penalty

mismatch_score = (
    100
    *
    (
        1
        -
        (
            np.abs(
                slot_df["on_probability"]
                -
                0.5
            )
            * 2
        )
    )
)

slot_df["TimingQoS"] = np.where(
    match_mask,
    100,
    mismatch_score
)

slot_df["TimingQoS"] = (
    slot_df["TimingQoS"]
    .clip(0, 100)
)

# ==========================================
# TIMING DIAGNOSTICS
# ==========================================

print("\nTiming QoS Statistics")

print(
    slot_df[
        [
            "actual_on",
            "expected_on",
            "on_probability",
            "TimingQoS"
        ]
    ].describe()
)

print(
    "\nExpectation Match Rate (%):",
    round(
        (
            slot_df["actual_on"]
            ==
            slot_df["expected_on"]
        ).mean()
        * 100,
        2
    )
)

# ==========================================
# BASELINE COVERAGE
# ==========================================

print("\nBaseline Coverage (%)")

print(
    (
        slot_df[
            [
                "baseline_avg_power",
                "baseline_avg_current",
                "baseline_slot_energy",
                "on_probability"
            ]
        ]
        .notna()
        .mean()
        * 100
    ).round(2)
)
# ==========================================
# MERGE DAILY DQ
# ==========================================

slot_df = slot_df.merge(
    dq_df,
    on=[
        "der_name",
        "date"
    ],
    how="left"
)

# ==========================================
# SLOT QoS
# ==========================================

slot_df["QoS"] = (
      0.20 * slot_df["DataQualityScore"]
    + 0.40 * slot_df["TimingQoS"]
    + 0.40 * slot_df["EnergyQoS"]
)

slot_df["QoS"] = (
    slot_df["QoS"]
    .clip(0,100)
)
print("\nRows")

print("Raw:", len(df))
print("Slot:", len(slot_df))

print(
    "EnergyQoS NaN:",
    slot_df["EnergyQoS"]
    .isna()
    .sum()
)

print(
    "TimingQoS NaN:",
    slot_df["TimingQoS"]
    .isna()
    .sum()
)


# ==========================================
# DAILY QoS
# ==========================================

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
        TimingQoS=(
            "TimingQoS",
            "mean"
        ),
        EnergyQoS=(
            "EnergyQoS",
            "mean"
        ),
        QoS=(
            "QoS",
            "mean"
        )
    )
    .reset_index()
)

# ==========================================
# WEEKLY QoS
# ==========================================

daily_qos["date"] = pd.to_datetime(
    daily_qos["date"]
)

print(
    daily_qos["date"].dtype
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

# ==========================================
# MONTHLY QoS
# ==========================================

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

# ==========================================
# SAVE
# ==========================================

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
print(
    daily_qos["DataQualityScore"]
    .describe()
)

monthly_qos.to_csv(
    "monthly_qos_score.csv",
    index=False
)

print("\nEnergy QoS Statistics")

print(
    slot_df[
        [
            "PowerScore",
            "CurrentScore",
            "EnergyComponent",
            "EnergyQoS"
        ]
    ].describe()
)
print("Done.")
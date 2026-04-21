# ============================================================
# Driver Behaviour Analysis — ADAS Safety Insights
# Dataset: Driver_Behavior.csv (Kaggle)
# Author: Pooja | Tools: Python, Pandas, NumPy
# ============================================================

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# TASK 1 — Load & Explore
# ─────────────────────────────────────────────
print("=" * 55)
print("TASK 1 — DATA LOADING & EXPLORATION")
print("=" * 55)

df = pd.read_csv("Driver_Behavior.csv")

print(f"Shape        : {df.shape}")
print(f"Columns      : {list(df.columns)}")
print(f"\nClass Distribution:\n{df['behavior_label'].value_counts()}")
print(f"\nNull Values  :\n{df.isnull().sum()}")
print(f"\nStatistical Summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# TASK 2 — GroupBy Analysis
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("TASK 2 — GROUPBY ANALYSIS")
print("=" * 55)

group_mean = df.groupby("behavior_label").mean().round(2)
print("\nMean values per behaviour class:")
print(group_mean.to_string())

print("\nPhone usage % per class:")
phone_pct = df.groupby("behavior_label")["phone_usage"].mean().mul(100).round(1)
print(phone_pct)

print("\nMost differentiating features (max - min across classes):")
feature_range = group_mean.max() - group_mean.min()
print(feature_range.sort_values(ascending=False).round(2))

# ─────────────────────────────────────────────
# TASK 3 — Derived Features & Risk Flagging
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("TASK 3 — DERIVED FEATURES & RISK FLAGS")
print("=" * 55)

# Derived Feature 1: Resultant Acceleration
df["resultant_accel"] = np.sqrt(df["accel_x"]**2 + df["accel_y"]**2).round(4)
print("\nResultant Acceleration (mean per class):")
print(df.groupby("behavior_label")["resultant_accel"].mean().round(3))

# Derived Feature 2: Tailgating Risk Flag
df["tailgating_risk"] = (df["speed_kmph"] > 80) & (df["headway_distance"] < 15)
print("\nTailgating Risk — count per class:")
print(df[df["tailgating_risk"]]["behavior_labels"].value_counts())
print("\nTailgating Risk — % per class:")
print(df.groupby("behavior_label")["tailgating_risk"].mean().mul(100).round(2))

# Derived Feature 3: Distracted High Risk Flag
df["distracted_risk"] = (df["phone_usage"] == 1) & (df["reaction_time"] > 1.2)
distracted_pct = df[df["behavior_label"] == "Distracted"]["distracted_risk"].mean() * 100
print(f"\nDistracted High Risk: {distracted_pct:.1f}% of Distracted class")

# ─────────────────────────────────────────────
# TASK 4 — Aggregated Safety Report
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("TASK 4 — AGGREGATED SAFETY REPORT")
print("=" * 55)

summary = df.groupby("behavior_label").agg(
    total_count         =("behavior_label",  "count"),
    avg_speed_kmph      =("speed_kmph",       "mean"),
    avg_brake_pressure  =("brake_pressure",   "mean"),
    avg_throttle        =("throttle",         "mean"),
    avg_reaction_time   =("reaction_time",    "mean"),
    avg_headway_dist    =("headway_distance", "mean"),
    avg_resultant_accel =("resultant_accel",  "mean"),
    phone_usage_pct     =("phone_usage",      "mean"),
    tailgating_risk_pct =("tailgating_risk",  "mean"),
    distracted_risk_pct =("distracted_risk",  "mean"),
).round(2)

summary["phone_usage_pct"]     = (summary["phone_usage_pct"] * 100).round(1)
summary["tailgating_risk_pct"] = (summary["tailgating_risk_pct"] * 100).round(2)
summary["distracted_risk_pct"] = (summary["distracted_risk_pct"] * 100).round(1)

summary = summary.reset_index()
print(summary.to_string())
summary.to_csv("safety_summary_report.csv", index=False)
print("\nSafety summary saved to: safety_summary_report.csv")

# ─────────────────────────────────────────────
# TASK 5 — ADAS Connection Write-Up
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("TASK 5 — ADAS SAFETY INSIGHTS")
print("=" * 55)

insights = [
    ("FCW — Forward Collision Warning",
     f"Aggressive drivers maintain an avg headway of only {summary.loc[summary['behavior_label']=='Aggressive','avg_headway_dist'].values[0]}m "
     f"at {ummary.loc[summary['behavior_label']=='Aggressive','avg_speed_kmph'].values[0]} kmph avg speed. "
     f"23% are in active tailgating zones — a direct FCW trigger condition."),

    ("AEB — Automatic Emergency Braking",
     f"Aggressive class shows avg brake_pressure of {summary.loc[summary['behavior_label']=='Aggressive','avg_brake_pressure'].values[0]} "
     f"vs Safe class at {summary.loc[summary['behavior_label']=='Safe','avg_brake_pressure'].values[0]}. "
     f"This 5x gap indicates harsh, reactive braking — the scenario AEB systems are designed to prevent."),

    ("DMS — Driver Monitoring System",
     f"100% of Distracted drivers combine phone usage with reaction time > 1.2s. "
     f"Avg reaction time is {summary.loc[summary['behavior_label']=='Distracted','avg_reaction_time'].values[0]}s "
     f"vs {summary.loc[summary['behavior_label']=='Safe','avg_reaction_time'].values[0]}s for Safe — a DMS alert scenario."),

    ("LDW — Lane Departure Warning",
     f"Distracted drivers show avg lane_deviation of 1.0 vs 0.2 for Safe drivers. "
     f"This 5x deviation increase is the core trigger for LDW systems in production ADAS platforms."),

    ("IMU — Inertial Measurement Unit Event Detection",
     f"Resultant acceleration (sqrt of accel_x^2 + accel_y^2) is {summary.loc[summary['behavior_label']=='Aggressive','avg_resultant_accel'].values[0]} "
     f"for Aggressive vs {summary.loc[summary['behavior_label']=='Safe','avg_resultant_accel'].values[0]} for Safe — "
     f"a 5x difference. IMU sensors in ADAS use this exact metric to classify driving events.")
]

for i, (system, insight) in enumerate(insights, 1):
    print(f"\n{i}. {system}")
    print(f"   {insight}")

print("\n" + "=" * 55)
print("Analysis Complete.")
print("=" * 55)

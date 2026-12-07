
"""Shared feature engineering for Part B and the Retention Copilot."""

import numpy as np
import pandas as pd


CUTOFF_DATE = pd.Timestamp("2026-03-31")

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_columns = numeric_features + categorical_features


def build_feature_table(subscribers=None, recharges=None):
    """Build the same subscriber features used by the Part B churn model."""

    if subscribers is None:
        subscribers = pd.read_csv("data/clean/subscribers.csv")

    if recharges is None:
        recharges = pd.read_csv("data/clean/recharges.csv")

    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Consider only recharge records up to March 31, 2026.
    recharges_6m = recharges[
        recharges["recharge_date"] <= CUTOFF_DATE
    ].copy()

    # Count successful and failed recharges.
    recharge_counts = (
        recharges_6m[
            recharges_6m["status"].isin(["success", "failed"])
        ]
        .pivot_table(
            index="subscriber_id",
            columns="status",
            values="recharge_id",
            aggfunc="count",
            fill_value=0
        )
        .reindex(columns=["success", "failed"], fill_value=0)
        .rename(columns={
            "success": "n_success_6m",
            "failed": "n_failed_6m"
        })
    )

    # Calculate days since the last successful recharge.
    last_success = (
        recharges_6m[recharges_6m["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency_days = (CUTOFF_DATE - last_success).dt.days

    # Combine recharge features.
    recharge_features = recharge_counts.join(
        recency_days.rename("recency_days")
    )

    # Add recharge features to every subscriber.
    model_data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharge rows get zero counts.
    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0).astype(int)
    )
    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0).astype(int)
    )

    # Keep missing values as NaN for model preprocessing.
    model_data = model_data.replace({None: np.nan})

    return model_data


def get_model_features(subscriber_id, subscribers=None, recharges=None):
    """Return one subscriber's 16 churn-model features."""

    model_data = build_feature_table(subscribers, recharges)

    subscriber = model_data[
        model_data["subscriber_id"] == subscriber_id
    ]

    if subscriber.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return subscriber[feature_columns].copy()

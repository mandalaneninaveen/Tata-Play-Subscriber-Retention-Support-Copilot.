
# ==========================================
# PART C: SEGMENTS, SPEND MODEL AND REVENUE AT RISK
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# Project folders
BASE_DIR = Path(__file__).resolve().parent

CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# Load Part A and Part B datasets
subscribers = pd.read_csv(
    CLEAN_DIR / "subscribers.csv"
)

test_scores = pd.read_csv(
    OUTPUT_DIR / "test_scores.csv"
)


# Display dataset information
print("Subscribers dataset shape:", subscribers.shape)
print("Test scores dataset shape:", test_scores.shape)

print("\nSubscriber columns:")
print(subscribers.columns.tolist())

print("\nTest scores columns:")
print(test_scores.columns.tolist())


# Check important columns
print("\nMissing values in clustering features:")

clustering_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

print(subscribers[clustering_features].isnull().sum())


# ==========================================
# TASK 1: K-MEANS CLUSTERING
# ==========================================

# Select the three required features
X_cluster = subscribers[clustering_features].copy()

# Standardise the features
cluster_scaler = StandardScaler()

X_scaled = cluster_scaler.fit_transform(X_cluster)

print("\nScaled clustering data shape:", X_scaled.shape)


# Test K values from 2 to 8
cluster_results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(
        X_scaled,
        cluster_labels
    )

    cluster_results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })


# Display results
cluster_results_df = pd.DataFrame(cluster_results)

print("\nK-MEANS CLUSTERING RESULTS")
print(cluster_results_df.round(4).to_string(index=False))

# ==========================================
# TASK 2: PROFILE, NAME AND ASSIGN SEGMENTS
# ==========================================

# Choose K = 4
final_kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

# Fit the final model and assign segment IDs
subscribers["segment_id"] = final_kmeans.fit_predict(X_scaled)

# Calculate segment profiles
segment_profile = subscribers.groupby("segment_id").agg(
    segment_size=("subscriber_id", "count"),
    average_tenure=("tenure_months", "mean"),
    average_weekly_hours=("hours_watched_per_week", "mean"),
    average_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\nTASK 2: SEGMENT PROFILES")

print(
    segment_profile.round(2).to_string(index=False)
)
print(
    segment_profile.round(2).to_string(index=False)
)

# ==========================================
# ASSIGN BUSINESS NAMES TO SEGMENTS
# ==========================================

segment_names = {
    0: "Casual Viewers",
    1: "Regular Subscribers",
    2: "Premium Subscribers",
    3: "At-Risk Subscribers"
}

# Add segment names
subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

# Create the required output file
segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False
)

print("\nSEGMENT FILE SAVED SUCCESSFULLY")
print("File: outputs/segments.csv")
print("Total subscribers:", len(segments_output))
print("\nSegment name counts:")
print(segments_output["segment_name"].value_counts())

# ==========================================
# NEW SUBSCRIBER SEGMENT PREDICTION
# ==========================================

# Details of a new subscriber
new_subscriber = pd.DataFrame(
    [[4, 15, 520]],
    columns=clustering_features
)

# Scale using the existing fitted scaler
new_subscriber_scaled = cluster_scaler.transform(
    new_subscriber
)

# Calculate distance from each cluster centroid
distances = np.linalg.norm(
    final_kmeans.cluster_centers_ - new_subscriber_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER SEGMENT DISTANCES")

for segment_id, distance in enumerate(distances):
    print(
        f"Segment {segment_id}: Distance = {distance:.4f}"
    )

# Find nearest segment manually
nearest_segment = np.argmin(distances)

# Confirm using KMeans predict
predicted_segment = final_kmeans.predict(
    new_subscriber_scaled
)[0]

print("\nNearest segment:", nearest_segment)
print("KMeans predicted segment:", predicted_segment)
print("Business name:", segment_names[predicted_segment])

# ==========================================
# TASK 3A: CORRELATION ANALYSIS
# ==========================================

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Calculate correlation matrix
correlation_matrix = subscribers[
    correlation_features
].corr()

print("\nTASK 3A: CORRELATION MATRIX")

print(correlation_matrix.round(3))

# Find highly correlated feature pairs
print("\nFEATURE PAIRS WITH ABSOLUTE CORRELATION ABOVE 0.90")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):

        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]

        correlation = correlation_matrix.loc[
            feature_1, feature_2
        ]

        if abs(correlation) > 0.90:
            print(
                f"{feature_1} and {feature_2}: {correlation:.3f}"
            )

# ==========================================
# TASK 3B: SPEND PREDICTION MODELS
# ==========================================

# Use only subscribers who have not churned
active_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

# Select the seven required features
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X_spend = active_subscribers[spend_features]
y_spend = active_subscribers["next_cycle_recharge_inr"]

# Split into training and testing data
X_train_spend, X_test_spend, y_train_spend, y_test_spend = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)

print("\nTASK 3B: SPEND MODEL DATA")
print("Training rows:", len(X_train_spend))
print("Testing rows:", len(X_test_spend))


# ==========================================
# LINEAR REGRESSION
# ==========================================

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train_spend, y_train_spend)

linear_predictions = linear_pipeline.predict(X_test_spend)


# ==========================================
# RIDGE REGRESSION WITH GRID SEARCH
# ==========================================

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {
        "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    },
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train_spend, y_train_spend)

best_ridge = ridge_grid.best_estimator_

ridge_predictions = best_ridge.predict(X_test_spend)


# ==========================================
# LASSO REGRESSION WITH GRID SEARCH
# ==========================================

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {
        "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    },
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train_spend, y_train_spend)

best_lasso = lasso_grid.best_estimator_

lasso_predictions = best_lasso.predict(X_test_spend)


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_spend_model(name, predictions, best_alpha=None, cv_score=None):

    r2 = r2_score(y_test_spend, predictions)

    mae = mean_absolute_error(y_test_spend, predictions)

    rmse = np.sqrt(mean_squared_error(y_test_spend, predictions))

    print(f"\n{name}")
    print("Test R2:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    if best_alpha is not None:
        print("Best alpha:", best_alpha)
        print("Best CV R2:", round(cv_score, 4))


evaluate_spend_model(
    "LINEAR REGRESSION",
    linear_predictions
)

evaluate_spend_model(
    "RIDGE REGRESSION",
    ridge_predictions,
    ridge_grid.best_params_["model__alpha"],
    ridge_grid.best_score_
)

evaluate_spend_model(
    "LASSO REGRESSION",
    lasso_predictions,
    lasso_grid.best_params_["model__alpha"],
    lasso_grid.best_score_
)

# ==========================================
# TASK 3C: LASSO COEFFICIENT ANALYSIS
# ==========================================

# Get the trained Lasso model
lasso_model = best_lasso.named_steps["model"]

# Display feature coefficients
lasso_coefficients = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": lasso_model.coef_
})

print("\nTASK 3C: LASSO COEFFICIENTS")

print(
    lasso_coefficients.round(4).to_string(index=False)
)

# Identify features with exactly zero coefficients
zero_features = lasso_coefficients[
    lasso_coefficients["Coefficient"] == 0
]["Feature"].tolist()

print("\nFEATURES WITH ZERO COEFFICIENTS")

print(zero_features)

# ==========================================
# TASK 3D: COEFFICIENT STABILITY
# ==========================================

linear_coefficients = []
ridge_coefficients = []

# Five different 80% training samples
for random_state in range(5):

    sample_X = X_train_spend.sample(
        frac=0.8,
        random_state=random_state
    )

    sample_y = y_train_spend.loc[sample_X.index]

    # Linear Regression pipeline
    stability_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    stability_linear.fit(sample_X, sample_y)

    linear_coefficients.append(
        stability_linear.named_steps["model"].coef_[
            spend_features.index("hours_watched_per_week")
        ]
    )

    # Ridge Regression with alpha = 30
    stability_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    stability_ridge.fit(sample_X, sample_y)

    ridge_coefficients.append(
        stability_ridge.named_steps["model"].coef_[
            spend_features.index("hours_watched_per_week")
        ]
    )


# Calculate population standard deviation
linear_std = np.std(linear_coefficients, ddof=0)

ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nTASK 3D: COEFFICIENT STABILITY")

print("Linear Regression coefficients:")
print(np.round(linear_coefficients, 4))

print("Ridge Regression coefficients:")
print(np.round(ridge_coefficients, 4))

print("\nPopulation standard deviation:")

print("Linear Regression:", round(linear_std, 4))
print("Ridge Regression:", round(ridge_std, 4))

# ==========================================
# TASK 4: REVENUE AT RISK
# ==========================================

# Combine Part B test scores with subscriber features
risk_test = test_scores.merge(
    subscribers[
        ["subscriber_id"] + spend_features + ["segment_name"]
    ],
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge for all 480 test subscribers
risk_test["predicted_next_recharge_inr"] = best_ridge.predict(
    risk_test[spend_features]
)

# Calculate revenue at risk
risk_test["revenue_at_risk_inr"] = (
    risk_test["churn_probability"]
    * risk_test["predicted_next_recharge_inr"]
)

# Select the 15 subscribers with the highest revenue at risk
retention_priority = risk_test.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

# Keep the required columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save the priority list
priority_file = OUTPUT_DIR / "retention_priority.csv"

retention_priority.to_csv(priority_file, index=False)

# Display results
print("\nTASK 4: TOP 15 RETENTION PRIORITY SUBSCRIBERS")

print(retention_priority.round(2).to_string(index=False))

# Calculate total revenue at risk
total_revenue_at_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

# Count actual churners among the top 15
actual_churners = retention_priority["churned"].sum()

print("\nTOTAL REVENUE AT RISK:")
print("INR", round(total_revenue_at_risk, 2))

print("\nACTUAL CHURNERS IN TOP 15:")
print(actual_churners, "out of 15")

print("\nPriority file saved successfully:")
print(priority_file)






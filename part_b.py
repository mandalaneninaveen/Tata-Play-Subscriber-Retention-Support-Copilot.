
import pandas as pd
import numpy as np
from pathlib import Path
from features import build_feature_table, numeric_features, categorical_features

# Project folders
BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "clean"

# Prediction cutoff date
CUTOFF_DATE = pd.Timestamp("2026-03-31")

# Load cleaned datasets
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

# Convert recharge_date into datetime format
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Display basic information
print("Subscribers dataset shape:", subscribers.shape)
print("Recharges dataset shape:", recharges.shape)

print("\nSubscriber columns:")
print(subscribers.columns.tolist())

print("\nRecharge columns:")
print(recharges.columns.tolist())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

print("\nRecharge date range:")
print(recharges["recharge_date"].min())
print(recharges["recharge_date"].max())

# ==========================================
# TASK 2: CREATE RECHARGE FEATURES
# ==========================================

model_data = build_feature_table(subscribers, recharges)

print("\nModelling table shape:", model_data.shape)

print("\nRecharge feature summary:")
print(
    model_data[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print(
    "\nMissing recency_days:",
    model_data["recency_days"].isna().sum()
)


# ==========================================
# TASK 2: SELECT MODEL FEATURES
# ==========================================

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

target = "churned"

X = model_data[numeric_features + categorical_features].copy()
y = model_data[target].copy()

print("\nNumber of numeric features:", len(numeric_features))
print("Number of categorical features:", len(categorical_features))
print("Total model features:", X.shape[1])

print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("\nFeature table shape:", X.shape)
print("Target shape:", y.shape)
# ==========================================
# TASK 2: TRAIN, VALIDATION AND TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

# First: separate the test set (20%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: split remaining data into training (75%) and validation (25%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

print("\nDataset split results:")
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)

print("\nChurn distribution:")
print("Training:", y_train.value_counts().sort_index().to_dict())
print("Validation:", y_val.value_counts().sort_index().to_dict())
print("Testing:", y_test.value_counts().sort_index().to_dict())
# ==========================================
# TASK 3: PREPROCESSING PIPELINE
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numeric preprocessing:
# 1. Fill missing values using median
# 2. Scale numeric values
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing:
# 1. Fill missing values using most frequent value
# 2. Convert categories into numeric columns
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation data using training-learned values
X_val_processed = preprocessor.transform(X_val)

print("\nPreprocessing results:")
print("Training processed shape:", X_train_processed.shape)
print("Validation processed shape:", X_val_processed.shape)

print(
    "\nMissing values after training transformation:",
    np.isnan(X_train_processed).sum()
)

print(
    "Missing values after validation transformation:",
    np.isnan(X_val_processed).sum()
)

# Check learned median age
age_median = preprocessor.named_transformers_["num"].named_steps[
    "imputer"
].statistics_[numeric_features.index("age")]

print("\nLearned median age:", age_median)

# Check learned scaler mean for tenure
tenure_mean = preprocessor.named_transformers_["num"].named_steps[
    "scaler"
].mean_[numeric_features.index("tenure_months")]

print("Training scaler mean for tenure_months:", round(tenure_mean, 2))

# Get all transformed feature names
feature_names = preprocessor.get_feature_names_out()

print("Total transformed feature columns:", len(feature_names))
# ==========================================
# TASK 4: DEMONSTRATE DATA LEAKAGE
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Columns that cause data leakage
leakage_features = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

# Model WITH leakage columns
X_leak_train = model_data.loc[
    X_train.index,
    numeric_features + categorical_features + leakage_features
]

X_leak_val = model_data.loc[
    X_val.index,
    numeric_features + categorical_features + leakage_features
]

leak_numeric = numeric_features + ["next_cycle_recharge_inr"]
leak_categorical = categorical_features + ["closure_request_logged"]

leak_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, leak_numeric),
    ("cat", categorical_transformer, leak_categorical)
])

leak_model = Pipeline(steps=[
    ("preprocessor", leak_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leak_model.fit(X_leak_train, y_train)
leak_predictions = leak_model.predict(X_leak_val)

# Model WITHOUT leakage columns
normal_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

normal_model.fit(X_train, y_train)
normal_predictions = normal_model.predict(X_val)

# Compare results
print("\nLeakage demonstration:")

print("\nWITH leakage columns:")
print("Accuracy:", round(
    accuracy_score(y_val, leak_predictions), 3
))
print("F1 score:", round(
    f1_score(y_val, leak_predictions), 3
))

print("\nWITHOUT leakage columns:")
print("Accuracy:", round(
    accuracy_score(y_val, normal_predictions), 3
))
print("F1 score:", round(
    f1_score(y_val, normal_predictions), 3
))
# ==========================================
# TASK 5: BASELINE AND SIMPLE MODELS
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score

# 1. Majority baseline: predict every subscriber will stay
baseline_predictions = np.zeros(len(y_val), dtype=int)

print("\nMAJORITY BASELINE")
print("Accuracy:", round(
    accuracy_score(y_val, baseline_predictions), 3
))
print("F1 score:", round(
    f1_score(y_val, baseline_predictions), 3
))

# 2. Logistic Regression
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", round(
    accuracy_score(y_val, logistic_predictions), 3
))
print("Precision:", round(
    precision_score(y_val, logistic_predictions), 3
))
print("Recall:", round(
    recall_score(y_val, logistic_predictions), 3
))
print("F1 score:", round(
    f1_score(y_val, logistic_predictions), 3
))

# 3. Unrestricted Decision Tree
tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

print("\nUNRESTRICTED DECISION TREE")
print("Training accuracy:", round(
    accuracy_score(y_train, tree_train_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_val, tree_val_predictions), 3
))

# 4. Unrestricted Random Forest
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_train_predictions = rf_model.predict(X_train)
rf_val_predictions = rf_model.predict(X_val)

print("\nUNRESTRICTED RANDOM FOREST")
print("Training accuracy:", round(
    accuracy_score(y_train, rf_train_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_val, rf_val_predictions), 3
))
# ==========================================
# TASK 5: DECISION TREE DEPTH EXPERIMENT
# ==========================================

print("\nDECISION TREE DEPTH EXPERIMENT")

depth_results = []

for depth in range(1, 11):

    depth_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    val_predictions = depth_model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions
    )

    depth_results.append({
        "Depth": depth,
        "Training Accuracy": round(train_accuracy, 3),
        "Validation F1": round(val_f1, 3)
    })

depth_table = pd.DataFrame(depth_results)

print(depth_table.to_string(index=False))

best_depth_row = depth_table.loc[
    depth_table["Validation F1"].idxmax()
]

print("\nBest tree depth:", best_depth_row["Depth"])
print("Best validation F1:", best_depth_row["Validation F1"])
from sklearn.model_selection import StratifiedKFold, GridSearchCV
# ==========================================
# TASK 6: CROSS-VALIDATION AND HYPERPARAMETER TUNING
# ==========================================

# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# LOGISTIC REGRESSION GRID SEARCH
lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

lr_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    lr_pipeline,
    lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION GRID SEARCH")
print("Best parameters:", lr_search.best_params_)
print("Best mean CV F1:", round(lr_search.best_score_, 3))

# RANDOM FOREST GRID SEARCH
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

rf_parameters = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("\nRANDOM FOREST GRID SEARCH")
print("Best parameters:", rf_search.best_params_)
print("Best mean CV F1:", round(rf_search.best_score_, 3))

# Calculate standard deviation of best CV scores
lr_best_index = lr_search.best_index_
rf_best_index = rf_search.best_index_

print(
    "Logistic Regression CV standard deviation:",
    round(lr_search.cv_results_["std_test_score"][lr_best_index], 3)
)

print(
    "Random Forest CV standard deviation:",
    round(rf_search.cv_results_["std_test_score"][rf_best_index], 3)
)
# ==========================================
# TASK 7: THRESHOLD TUNING USING BUSINESS COST
# ==========================================

from sklearn.metrics import confusion_matrix

# Get churn probabilities from tuned models
lr_probabilities = lr_search.best_estimator_.predict_proba(X_val)[:, 1]
rf_probabilities = rf_search.best_estimator_.predict_proba(X_val)[:, 1]

# Function to calculate business cost
def calculate_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = (fn * 1200) + (fp * 300)

    return cost, tn, fp, fn, tp


# Test thresholds from 0.10 to 0.90
thresholds = np.arange(0.10, 0.91, 0.05)

# Find best threshold for Logistic Regression
lr_results = []

for threshold in thresholds:

    cost, tn, fp, fn, tp = calculate_cost(
        y_val, lr_probabilities, threshold
    )

    lr_results.append({
        "threshold": round(threshold, 2),
        "cost": cost
    })

lr_results_df = pd.DataFrame(lr_results)

best_lr_row = lr_results_df.loc[
    lr_results_df["cost"].idxmin()
]

# Find best threshold for Random Forest
rf_results = []

for threshold in thresholds:

    cost, tn, fp, fn, tp = calculate_cost(
        y_val, rf_probabilities, threshold
    )

    rf_results.append({
        "threshold": round(threshold, 2),
        "cost": cost
    })

rf_results_df = pd.DataFrame(rf_results)

best_rf_row = rf_results_df.loc[
    rf_results_df["cost"].idxmin()
]

# Display results
print("\nLOGISTIC REGRESSION THRESHOLD RESULTS")
print(lr_results_df.to_string(index=False))
print("Best LR threshold:", best_lr_row["threshold"])
print("Lowest LR validation cost: INR", best_lr_row["cost"])

print("\nRANDOM FOREST THRESHOLD RESULTS")
print(rf_results_df.to_string(index=False))
print("Best RF threshold:", best_rf_row["threshold"])
print("Lowest RF validation cost: INR", best_rf_row["cost"])
# ==========================================
# TASK 8: FINAL TEST SET EVALUATION
# ==========================================

# Use the thresholds selected from validation data
lr_test_probabilities = (
    lr_search.best_estimator_.predict_proba(X_test)[:, 1]
)

rf_test_probabilities = (
    rf_search.best_estimator_.predict_proba(X_test)[:, 1]
)

lr_test_threshold = float(best_lr_row["threshold"])
rf_test_threshold = float(best_rf_row["threshold"])

# Make predictions using selected thresholds
lr_test_predictions = (
    lr_test_probabilities >= lr_test_threshold
).astype(int)

rf_test_predictions = (
    rf_test_probabilities >= rf_test_threshold
).astype(int)


# Function to evaluate each model
def evaluate_test_model(name, y_true, predictions, threshold):

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    cost = (fn * 1200) + (fp * 300)

    print(f"\n{name}")
    print("Threshold:", threshold)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 score:", round(f1, 3))
    print("Total business cost: INR", cost)


# Evaluate both models
print("\nFINAL TEST SET RESULTS")

evaluate_test_model(
    "LOGISTIC REGRESSION",
    y_test,
    lr_test_predictions,
    lr_test_threshold
)

evaluate_test_model(
    "RANDOM FOREST",
    y_test,
    rf_test_predictions,
    rf_test_threshold
)

# Compare with two simple business policies
no_action_cost = int(y_test.sum() * 1200)

offer_everyone_cost = int(
    (len(y_test) - y_test.sum()) * 300
)

print("\nBUSINESS POLICY COMPARISON")
print("No retention offers:", no_action_cost)
print("Offer everyone:", offer_everyone_cost)
# ==========================================
# TASK 9: MODEL FEATURE EXPLANATION
# ==========================================

# Random Forest feature importance
rf_pipeline = rf_search.best_estimator_

rf_feature_names = (
    rf_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

rf_importances = (
    rf_pipeline.named_steps["classifier"]
    .feature_importances_
)

rf_importance_table = pd.DataFrame({
    "Feature": rf_feature_names,
    "Importance": rf_importances
})

rf_importance_table = rf_importance_table.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(rf_importance_table.head(5).to_string(index=False))


# Logistic Regression coefficients
lr_pipeline = lr_search.best_estimator_

lr_feature_names = (
    lr_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

lr_coefficients = (
    lr_pipeline.named_steps["classifier"]
    .coef_[0]
)

lr_coefficient_table = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients
})

# Display three important business features
selected_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

for feature in selected_features:
    result = lr_coefficient_table[
        lr_coefficient_table["Feature"] == feature
    ]

    if not result.empty:
        print(
            feature,
            round(result.iloc[0]["Coefficient"], 3)
        )

# ==========================================
# TASK 9: SAVE MODEL AND TEST SCORES
# ==========================================

import joblib

# Create outputs folder
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Select the Random Forest model
selected_model = rf_search.best_estimator_
selected_threshold = float(best_rf_row["threshold"])

# Save the complete pipeline
model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(selected_model, model_path)

print("\nMODEL SAVED")
print("Model path:", model_path)

# Reload the saved model
loaded_model = joblib.load(model_path)

# Generate test probabilities again
reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

# Apply the selected threshold
reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

# Verify predictions are identical
same_predictions = np.array_equal(
    rf_test_predictions,
    reloaded_predictions
)

print("\nMODEL RELOAD VERIFICATION")
print("Predictions identical:", same_predictions)

# Create test scores file
test_scores = pd.DataFrame({
    "subscriber_id": model_data.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": reloaded_probabilities,
    "churned": reloaded_predictions
})

scores_path = OUTPUT_DIR / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

print("\nTEST SCORES SAVED")
print("File path:", scores_path)
print("Number of test records:", len(test_scores))
print("\nFirst five records:")
print(test_scores.head())

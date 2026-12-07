
import pandas as pd
from pathlib import Path

# =====================================
# PROJECT FOLDERS
# =====================================

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# PART 1: SUBSCRIBER DATA CLEANING
# =====================================

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")

print("Original subscriber shape:", subscribers.shape)

# 1. Remove exact duplicate rows
subscribers = subscribers.drop_duplicates()

# 2. Standardize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# 3. Standardize payment mode
subscribers["payment_mode"] = (
    subscribers["payment_mode"]
    .str.strip()
    .str.title()
)

# 4. Standardize auto_renew
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# 5. Convert invalid ages into missing values
subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# 6. Save cleaned subscriber data
subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)

# 7. Display subscriber cleaning results
print("\nCleaned subscriber shape:", subscribers.shape)

print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing values:")
print(subscribers.isnull().sum())

print("\nChurn count:")
print(subscribers["churned"].sum())

print("\nSubscriber data saved successfully!")


# =====================================
# PART 2: RECHARGE DATA CLEANING
# =====================================

recharges = pd.read_csv(RAW_DIR / "recharges.csv")

print("\nOriginal recharge shape:", recharges.shape)

# 1. Remove exact duplicate rows
recharges = recharges.drop_duplicates()

# 2. Remove invalid subscriber records
valid_subscriber_ids = subscribers["subscriber_id"]

before_filter = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

removed_records = before_filter - len(recharges)

# 3. Convert recharge amounts into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# 4. Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna().sum()

recharges["amount_inr"] = recharges["amount_inr"].fillna(
    recharges["subscriber_id"].map(monthly_amounts)
)

# 5. Standardize recharge status
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

# 6. Standardize recharge channel
recharges["channel"] = (
    recharges["channel"]
    .str.strip()
    .str.title()
)

# 7. Convert recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# 8. Save cleaned recharge data
recharges.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False
)

# 9. Display recharge cleaning results
print("\nCleaned recharge shape:", recharges.shape)

print("Invalid subscriber records removed:", removed_records)

print("Invalid amounts rebuilt:", invalid_amounts)

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

successful = recharges[
    recharges["status"] == "success"
]

print(
    "\nTotal successful recharge amount:",
    successful["amount_inr"].sum()
)

print("\nRecharge data saved successfully!")


# =====================================
# PART 3: PLANS DATA
# =====================================

plans = pd.read_csv(RAW_DIR / "plans.csv")

# Copy plans without modification
plans.to_csv(
    CLEAN_DIR / "plans.csv",
    index=False
)

print("\nPlans data copied successfully!")


# =====================================
# PART 4: PANDAS GROUPBY VERIFICATION
# =====================================

check = (
    successful
    .merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id"
    )
    .merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id"
    )
)

grouped = check.groupby("plan_name")["amount_inr"].agg(
    total_revenue="sum",
    average_recharge="mean"
)

print("\nPandas Groupby Verification:")
print(grouped.loc["Premium"])

print("\nAll data cleaning tasks completed successfully!")

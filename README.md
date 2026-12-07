
# Tata Play Subscriber Retention & Support Copilot

## Overview
The Tata Play Subscriber Retention & Support Copilot is a data science and AI-based project designed to analyze subscriber behaviour, identify customers at risk of churning, and provide intelligent customer support.

The project uses synthetic Tata Play subscriber, recharge, plan, ticket, and policy data.

It is divided into four main parts:

- Part A: Data auditing, cleaning, database creation, and SQL analysis.
- Part B: Machine learning-based subscriber churn prediction.
- Part C: Retrieval-Augmented Generation (RAG) for policy-based information retrieval.
- Part D: An AI-powered support copilot with evaluation.

The main objective is to improve subscriber retention and make customer support more efficient.

## Reproduce

### Requirements

- Python 3.12
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib
- pydantic
- langchain-core
- chromadb

### Setup Instructions

1. Clone or download the project repository.

2. Open the project folder in VS Code.

3. Create a virtual environment:

   ```bash
   py -3.12 -m venv .venv
   ```

4. Activate the virtual environment on Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

5. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

### Run Part A

Generate the synthetic datasets:

```bash
python generate_data.py
```

Clean the datasets:

```bash
python clean_data.py
```

Create the SQLite database:

```bash
python build_database.py
```

Run the SQL queries:

```bash
python sql/run_sql.py
```

The cleaned datasets are stored in `data/clean/`, and the SQLite database is stored at `data/tataplay.db`.


## Part A — Data Foundation: Audit, Clean, Store, Query

### 1. Data Audit

The raw datasets were inspected to understand their structure, data types, missing values, duplicates, and inconsistencies.

**Subscribers dataset:**
- Original records: 2,415
- Exact duplicate rows: 15
- Distinct subscribers after removing duplicates: 2,400
- Missing age values: 99 in the raw data
- Age values outside the valid range (10–100): 6
- Missing payment modes: 116 in the raw data
- Raw city spellings: 22
- Raw auto-renew spellings: 6
- Missing next-cycle recharge amounts: 516

**Recharges dataset:**
- Original records: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Invalid amount values: 366
- Raw status spellings: 6
- Records with subscriber IDs not found in subscribers: 10

### 2. Data Cleaning

**Subscribers cleaning:**
- Removed exact duplicate rows, resulting in 2,400 subscribers.
- Standardized city names into seven cities: Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai, and Pune.
- Standardized auto-renew values into Yes and No.
- Converted invalid ages outside 10–100 into missing values.
- Standardized payment mode text.
- Did not fill missing values.

**Final city distribution:**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution:**
- No: 1,355
- Yes: 1,045

**Other cleaning results:**
- Missing age values: 104
- Missing payment modes: 114
- Churned subscribers: 514 (21.42%)

**Recharges cleaning:**
- Removed 60 exact duplicate rows.
- Removed 10 records with invalid subscriber IDs.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid recharge amounts using the subscriber's monthly recharge amount.
- Converted recharge statuses to lowercase.
- Parsed recharge dates into date format.
- Preserved the plans dataset unchanged.

**Final recharge results:**
- Cleaned recharge records: 12,985
- Successful: 11,442
- Failed: 1,422
- Pending: 121
- Total successful recharge revenue: ₹6,457,573

Missing values were not imputed during Part A because imputation is reserved for the Part B machine learning pipeline after splitting the data.

### 3. Database Creation

Created a SQLite database named `tataplay.db` using Python's sqlite3 library and Pandas `to_sql()` method.

The database contains three tables:
- subscribers
- recharges
- plans

### 4. SQL Analysis

**Query 1: Revenue by Plan**

Calculated total revenue, average recharge amount, and unique subscribers for each plan using INNER JOIN, GROUP BY, SUM, AVG, and COUNT.

| Plan | Total Revenue (INR) |
|---|---:|
| Premium | 1,471,199 |
| Standard | 1,323,622 |
| Standard HD | 1,283,471 |
| Premium Plus | 1,262,398 |
| Basic | 782,554 |
| Basic Lite | 334,329 |

**Query 2: Subscribers Who Never Successfully Recharged**

Used LEFT JOIN to identify subscribers without successful recharge records.

- Subscribers identified: 76
- Subscribers with zero tenure: 68

An INNER JOIN would exclude subscribers without matching successful recharge records. A LEFT JOIN preserves all subscribers and makes it possible to identify those without successful recharges.

**Query 3: Rank Subscribers Within Each City**

Used RANK(), DENSE_RANK(), and ROW_NUMBER() window functions to rank subscribers based on their total successful recharge amount within each city.

Top-ranked subscriber counts using RANK():

| City | Rank 1 Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

ROW_NUMBER() returned exactly one top subscriber per city.

Kolkata top four:
- TP00074: ₹6,876 — RANK 1, DENSE_RANK 1, ROW_NUMBER 1
- TP00917: ₹6,876 — RANK 1, DENSE_RANK 1, ROW_NUMBER 2
- TP00143: ₹6,582 — RANK 3, DENSE_RANK 2, ROW_NUMBER 3
- TP01355: ₹6,582 — RANK 3, DENSE_RANK 2, ROW_NUMBER 4

**Query 4: Running Total**

Calculated the running total of successful recharge amounts for subscriber TP00010 using the SUM() window function.

- Subscriber: TP00010
- Successful recharge records: 5
- Final running total: ₹2,490
### Run Part B — Churn Prediction

Train and evaluate the churn prediction models:

```bash
python part_b.py
```

The trained model and test predictions are saved in `outputs/`.

## Part B — Machine Learning: Churn Prediction

### Task 1: Frame the Churn Prediction Problem

The objective is to identify subscribers who are likely to churn in April 2026 so that the retention team can contact them with suitable retention offers before they leave.

| Question | Answer |
|---|---|
| What decision will the model support? | Whether a subscriber should receive a retention offer. |
| Who will act on the prediction? | The customer retention team. |
| What is the target column? | `churned` |
| What type of problem is this? | Binary classification. |
| What is the business cost of an incorrect prediction? | INR 1,200 for a missed churner and INR 300 for an unnecessary retention offer. |

**Target variable**

- `0` = Subscriber stays.
- `1` = Subscriber churns.

**Class distribution**

| Class | Subscribers | Percentage |
|---|---:|---:|
| Stayed (0) | 1,886 | 78.58% |
| Churned (1) | 514 | 21.42% |
| Total | 2,400 | 100% |

The dataset is imbalanced because only 21.42% of subscribers churned. Therefore, accuracy alone is not sufficient to evaluate the model. Precision, recall, F1 score and business cost are also considered.


### Task 2: Modelling Table and Data Leakage

The modelling table was created by combining the cleaned subscriber and recharge datasets.

Recharge features were calculated using data available up to 31 March 2026:
- `n_success_6m`: Number of successful recharges.
- `n_failed_6m`: Number of failed recharges.
- `recency_days`: Days since the last successful recharge.

Subscribers without recharge records received zero for recharge counts. Their missing recency values were retained for preprocessing.

The final modelling table contained 2,400 subscribers and 20 columns.

**Features used:**
- 12 numerical features: tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m and recency_days.
- 4 categorical features: city, plan_id, payment_mode and auto_renew.
- Target: churned.

**Data leakage prevention**

The columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the final model because they contain information that would not be available at the time of prediction.

A Random Forest experiment demonstrated the impact of leakage:

| Experiment | Validation Accuracy | Validation F1 |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The unusually high scores with leakage are misleading. A real retention system cannot use information that becomes available only after the prediction decision.

### Task 3: Train, Validation and Test Split

The data was divided using stratified sampling with `random_state=42`.

First, 20% was reserved for testing. The remaining 80% was split into training and validation sets.

| Dataset | Records | Churned | Stayed |
|---|---:|---:|---:|
| Training | 1,440 | 308 | 1,132 |
| Validation | 480 | 103 | 377 |
| Testing | 480 | 103 | 377 |

- Training data was used to fit preprocessing and models.
- Validation data was used for model comparison and threshold selection.
- Test data was used only for final evaluation.

### Task 4: Preprocessing

A single `ColumnTransformer` was used inside the model pipelines.

**Numerical preprocessing:**
- Missing values filled using the median.
- Features standardized using `StandardScaler`.

**Categorical preprocessing:**
- Missing values filled using the most frequent value.
- One-hot encoding using `OneHotEncoder(handle_unknown="ignore")`.

Preprocessing was fitted only on the training data.

Results:
- Training transformed shape: 1,440 × 31.
- Validation transformed shape: 480 × 31.
- Missing values after transformation: 0.
- Learned median age: 38.0.
- Training scaler mean for tenure_months: 22.65.
- Full dataset mean for tenure_months: 22.46.

The difference between the training and full dataset means is expected because preprocessing statistics were learned only from the training subset.

### Task 5: Baseline Models and Overfitting

The following models were evaluated using validation data.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 0.785 | — | — | 0.000 |
| Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 |

The unrestricted Decision Tree achieved training accuracy of 1.000 but validation F1 of 0.459.

The unrestricted Random Forest also achieved training accuracy of 1.000 but validation F1 of 0.514.

**Decision Tree depth experiment**

| Maximum Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The best validation F1 was 0.545 at depth 6.

As tree depth increased, training accuracy increased while validation performance eventually declined. This indicates overfitting because the tree began learning training-specific patterns instead of generalizing well.

### Task 6: Cross-Validation and Hyperparameter Tuning

Five-fold Stratified Cross-Validation was used with shuffling and `random_state=42`.

GridSearchCV optimized F1 using training data only.

**Logistic Regression**

- Parameters tested: C = 0.01, 0.1, 1, 10, 100.
- Best parameter: C = 100.
- Best mean CV F1: 0.507.
- CV standard deviation: 0.035.

**Random Forest**

- Estimators: 50, 100, 150.
- Maximum depths: 3, 4, 5, 6, 8.
- Maximum features: 3, 4, 5.
- Total combinations: 45.
- Total cross-validation fits: 225.
- Best parameters: 100 estimators, maximum depth 8, maximum features 5.
- Best mean CV F1: 0.439.
- CV standard deviation: 0.061.

Logistic Regression had a lower CV standard deviation, indicating more consistent fold performance. Random Forest was selected later based on its lower validation business cost.

### Task 7: Business Cost and Threshold Selection

The business cost was calculated as:

- False negative: INR 1,200.
- False positive: INR 300.

Different probability thresholds from 0.10 to 0.90 were evaluated using validation data.

| Model | Best Threshold | Lowest Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest achieved the lower validation cost, so it was selected as the final model with a threshold of 0.30.

### Task 8: Final Test Evaluation

The selected thresholds were applied to the untouched test set.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| True Negatives | 275 | 310 |
| False Positives | 102 | 67 |
| False Negatives | 17 | 29 |
| True Positives | 86 | 74 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 Score | 0.591 | 0.607 |
| Business Cost | INR 51,000 | INR 54,900 |

**Comparison with simple business policies**

| Policy | Business Cost |
|---|---:|
| Make no retention offers | INR 123,600 |
| Offer everyone | INR 113,100 |
| Selected Random Forest | INR 54,900 |

Random Forest was selected using validation cost rather than test performance. Although Logistic Regression had a slightly lower test cost, choosing a model based on test results would introduce test-set selection bias.

The selected Random Forest achieved a test recall of 0.718 and F1 of 0.607, satisfying the project requirements.

### Task 9: Model Interpretation and Persistence

**Top five Random Forest features**

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196 |
| recency_days | 0.091 |
| tenure_months | 0.082 |
| n_success_6m | 0.079 |
| hd_hours_per_week | 0.067 |

Support calls in the last 90 days were the most influential feature in the Random Forest model.

**Logistic Regression coefficients**

| Feature | Coefficient | Interpretation |
|---|---:|---|
| support_calls_90d | +1.075 | More support calls are associated with higher churn probability. |
| tenure_months | -0.511 | Longer tenure is associated with lower churn probability. |
| n_failed_6m | +0.211 | More failed recharges are associated with higher churn probability. |

These coefficients indicate learned associations and do not establish causation.

**Saved model and predictions**

The selected Random Forest pipeline was saved and successfully reloaded.

- Model: `outputs/churn_model.joblib`
- Test predictions: `outputs/test_scores.csv`
- Selected threshold: 0.30
- Test records exported: 480
- Reload verification: True

The reloaded model generated exactly the same test predictions as the original model.

No test rows were used to fit the imputer, scaler or encoder, tune model hyperparameters, or select the probability threshold.


### 1. Problem Framing

The objective is to predict which Tata Play subscribers are likely to churn in April 2026 so that the retention team can take preventive action.

| Framing Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to offer a retention deal to a subscriber before they churn. |
| Who acts on the prediction? | The Tata Play retention desk. |
| What will they do differently? | Contact high-risk subscribers and offer suitable retention deals. |
| What is the target column? | `churned` |
| What type of target is it? | Categorical (binary classification: 0 = stays, 1 = churns). |
| What is the cost of a wrong prediction? | Missing a subscriber who leaves costs INR 1,200. Offering a deal to someone who would have stayed costs INR 300. |

**Class Balance:**

- Total subscribers: 2,400
- Churned subscribers: 514
- Subscribers who stayed: 1,886
- Churn rate: 21.42%
- Stay rate: 78.58%

This is a binary classification problem with an imbalanced target.


Run Part C — Segmentation and Revenue Analysis

Perform subscriber segmentation, spend prediction, and revenue-at-risk analysis:

python part_c.py

The segmentation results and retention priority list are saved in outputs/.

## Part C — Retrieval-Augmented Generation (RAG)

### Task 1 — K-Means Clustering

Used three numerical features for clustering all 2,400 subscribers:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

StandardScaler was used to standardise the features before clustering.

Tested K values from 2 to 8 using KMeans with n_init=10 and random_state=42.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 3728.2189 | 0.4199 |
| 3 | 2812.9584 | 0.3464 |
| 4 | 2193.9332 | 0.3400 |
| 5 | 1781.0921 | 0.3434 |
| 6 | 1502.4758 | 0.3440 |
| 7 | 1292.8304 | 0.3638 |
| 8 | 1191.4169 | 0.3355 |

**Selected K = 4.**

K=8 has lower inertia than K=2 because increasing the number of clusters reduces the distance between observations and their nearest cluster centres. K=2 has the highest silhouette score, indicating better separation in this experiment. However, neither metric alone determines the best business solution, so K=4 was selected by considering the elbow pattern, silhouette score and usefulness of the resulting subscriber segments.

### Task 2 — Segment Profiles, Names and Assignment

Selected K=4 and profiled all 2,400 subscribers using their average tenure, weekly viewing hours, monthly recharge amount and churn rate.

| Segment ID | Size | Avg Tenure (Months) | Avg Weekly Hours | Avg Monthly Recharge (INR) | Churn Rate | Business Name |
|---|---:|---:|---:|---:|---:|---|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22% | Casual Viewers |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13% | Regular Subscribers |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 11% | Premium Subscribers |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 33% | At-Risk Subscribers |

**Business interpretation:**

- Casual Viewers: Lower viewing activity and lower average recharge. Offer suitable engagement campaigns.
- Regular Subscribers: Established subscribers with moderate viewing and recharge activity. Encourage continued subscriptions.
- Premium Subscribers: Highest average monthly recharge and lowest churn rate. Prioritise loyalty and premium service.
- At-Risk Subscribers: Lowest average tenure and highest churn rate. Prioritise retention offers and support.

Premium Subscribers were identified by the highest average monthly recharge. At-Risk Subscribers were identified by the highest churn rate.

**New subscriber assignment:**

A hypothetical subscriber with:
- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: INR 520

The three features were standardised using the fitted scaler. Euclidean distances to all four cluster centres were calculated.

| Segment | Distance |
|---|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest segment was Segment 3, At-Risk Subscribers. The manual nearest-centroid calculation agreed with `KMeans.predict()`.

Saved all 2,400 subscriber assignments to `outputs/segments.csv` with columns `subscriber_id`, `segment_id` and `segment_name`.

### Task 3 — Collinearity, Spend Prediction and Model Stability

#### A. Correlation Analysis

Calculated the correlation matrix for four viewing-related features.

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |
| sports_hours_per_week and channels_watched | 0.891 |

Five feature pairs had absolute correlation greater than 0.90. These strong relationships indicate multicollinearity among viewing-related features.

#### B. Next-Cycle Recharge Prediction

Used only active subscribers (`churned = 0`) to predict `next_cycle_recharge_inr` using seven numerical features:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

Split the data into training and testing sets using test_size=0.2 and random_state=42.

- Training rows: 1,508
- Testing rows: 378

Each model used a StandardScaler followed by its regression algorithm. Ridge and Lasso alpha values were selected using five-fold GridSearchCV with R² scoring.

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

All three models achieved strong test performance, with R² approximately 0.993.

#### C. Lasso Coefficient Analysis

Lasso produced the following exact zero coefficients:

- tenure_months
- hours_watched_per_week
- channels_watched

Lasso uses L1 regularisation, which can shrink less useful coefficients exactly to zero. Since several viewing-related features are highly correlated, they contain overlapping information, allowing Lasso to retain some features while removing others.

#### D. Coefficient Stability

Compared coefficient stability across five different 80% subsamples of the training data. The coefficient examined was `hours_watched_per_week`.

| Model | Population Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha=30) | 0.8955 |

Ridge Regression showed a smaller coefficient standard deviation than Linear Regression. This indicates that Ridge produces a more stable coefficient when the training sample changes, which is useful when interpreting models with highly correlated features.

### Task 4 — Revenue at Risk

Used the 480 subscribers from Part B test scores and the trained Ridge spend prediction model to estimate their next-cycle recharge amounts.

Calculated revenue at risk using:

`revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr`

Ranked subscribers by revenue at risk and selected the top 15 for retention priority.

**Top 15 retention priority results:**

| Subscriber ID | Churn Probability | Predicted Next Recharge (INR) | Revenue at Risk (INR) | Segment | Actual Churn |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.82 | 973.55 | 796.00 | Premium Subscribers | 1 |
| TP02346 | 0.73 | 1012.06 | 735.79 | Premium Subscribers | 1 |
| TP02228 | 0.58 | 1194.10 | 695.89 | Premium Subscribers | 1 |
| TP00923 | 0.53 | 1298.76 | 690.81 | Premium Subscribers | 1 |
| TP00986 | 0.70 | 908.66 | 640.20 | At-Risk Subscribers | 1 |
| TP00453 | 0.58 | 1037.07 | 597.15 | At-Risk Subscribers | 1 |
| TP00061 | 0.69 | 866.39 | 596.67 | At-Risk Subscribers | 1 |
| TP01620 | 0.65 | 893.39 | 583.63 | At-Risk Subscribers | 1 |
| TP00188 | 0.66 | 784.09 | 515.33 | Regular Subscribers | 1 |
| TP02317 | 0.44 | 1116.04 | 494.27 | Premium Subscribers | 1 |
| TP01548 | 0.37 | 1320.75 | 483.71 | Premium Subscribers | 1 |
| TP01015 | 0.40 | 1195.13 | 480.60 | Premium Subscribers | 1 |
| TP00834 | 0.65 | 726.82 | 473.37 | At-Risk Subscribers | 1 |
| TP00447 | 0.44 | 1059.25 | 469.76 | At-Risk Subscribers | 1 |
| TP02113 | 0.75 | 621.59 | 463.35 | Regular Subscribers | 1 |

**Summary:**

- Total revenue at risk among the top 15: INR 8,716.53
- Actual churners among the top 15: 15 out of 15
- Priority list saved to `outputs/retention_priority.csv`.

**Evaluation limitation:** This list uses subscribers from the Part B test set, whose actual churn outcomes are already known. It demonstrates the revenue-at-risk calculation and retention prioritisation method, not a forward-looking evaluation.

Run Part D — Support Copilot

Run ticket classification, structured ticket extraction, and policy retrieval evaluation:

python part_d.py

The ticket extraction results and RAG evaluation are saved in outputs/.

Generate retention briefs for the 15 highest-priority subscribers:

python copilot.py

The validated retention briefs are saved in:

outputs/retention_briefs.jsonl

## Part D — Support Copilot and Evaluation
### Task 1 — Reliable LLM Client

Implemented a reusable LLM client in `llm_client.py` with API authentication, error handling, rate-limit retries, exponential backoff, and token-limit warnings. Tested successful responses, HTTP errors, and retry behaviour.

### Task 2 — Ticket Classification

Implemented weak-prompt, zero-shot, and few-shot classification using LangChain prompts and the LLM client.

| Approach | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak | 0/146 | 0/146 | 0.00% |
| Zero-shot | 146/146 | 123/146 | 84.25% |
| Few-shot | 146/146 | 142/146 | 97.26% |

**Misclassification Analysis**

The few-shot model achieved 97.26% accuracy, correctly classifying 142 out of 146 tickets. Four tickets were classified incorrectly because they contained multiple topics or confusing keywords.

For example, T0041 mentioned a recharge but the actual request was to change the plan. T0110 and T0136 mentioned cancellation but explicitly said the customers did not want to cancel. The model should focus on the customer's main request and understand negative statements.

Chain-of-thought prompting may help with complicated tickets, but it increases token usage and response time. Clear instructions and good examples are sufficient for this classification task.
### Task 3 — Structured Ticket Extraction

Implemented structured ticket extraction using Pydantic and LangChain's `PydanticOutputParser`.

The `TicketRecord` model validates four fields:
- `subscriber_id`: Optional string
- `category`: billing, signal, plan_change, cancellation, or other
- `urgency`: Integer from 1 to 5
- `wants_refund`: Boolean

A retry mechanism handles invalid model responses. It allows up to two retries after the initial attempt. Each retry includes the previous invalid response and a validation error message.

**Evaluation results:**

| Metric | Result |
|---|---:|
| Tickets processed | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review | 4 |
| Total valid records | 146 |
| Refund requests | 31 |
| Missing subscriber IDs | 75 |

Four tickets (T0018, T0059, T0104, T0141) remained invalid after all attempts and were marked for manual review.

In a production system, these tickets should enter a human review queue rather than having missing or invalid information fabricated.

Output saved to `outputs/ticket_extractions.jsonl`.

### Task 4 — RAG Policy Assistant

**1. Policy document chunking**

Loaded five policy documents from `data/policies/` and divided them into overlapping chunks.

- Chunk size: 400 characters
- Overlap: 60 characters
- Total chunks: 14

**2. Semantic retrieval using ChromaDB**

Used the `all-MiniLM-L6-v2` Sentence Transformer embedding model and ChromaDB with cosine distance.

- Top-1 accuracy: 12/12
- Hit-at-3: 12/12
- Keyword baseline accuracy: 9/12

Semantic retrieval performed better than keyword matching because it identifies related meanings rather than relying only on exact shared words.

**3. Grounded policy answering**

Implemented a policy assistant that supplies the top three retrieved chunks to the LLM. A similarity threshold of 0.319 was selected using the midpoint between the minimum answerable similarity (0.334) and maximum unanswerable similarity (0.304).

- Total evaluation questions: 16
- Answerable questions: 12
- Unanswerable questions: 4
- Unanswerable questions correctly returned the fallback: 4/4

The ungrounded LLM generated unsupported answers for the unanswerable questions, demonstrating the importance of retrieval grounding.

**4. Chunk-size experiment**

Compared the original 400/60 configuration with 200-character chunks and 30-character overlap.

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Total chunks | 14 | 25 |
| Hit-at-3 | 12/12 | 12/12 |
| Expected fact in retrieved chunks | 12/12 | 11/12 |
| Expected fact in grounded answers | 12/12 | 8/12 |

Smaller chunks sometimes separated important policy details across multiple chunks. Although retrieval still found the correct policy documents, the retrieved context did not always contain the complete facts needed to answer correctly.

**5. Output**

- `outputs/rag_eval.csv`
### Task 5 — Retention Copilot

Implemented a retention copilot in `copilot.py` to generate personalized retention briefs for the 15 highest-priority subscribers.

**Implementation:**
- Retrieved subscriber tenure and failed recharge counts from the SQLite database.
- Reused the shared feature engineering function from `features.py` to rebuild subscriber features.
- Loaded the trained churn model and verified that rescored probabilities matched the probabilities in `retention_priority.csv` to four decimal places.
- Assigned risk bands: High (probability >= 0.40), Medium (>= 0.20), and Low (below 0.20).
- Retrieved the top three relevant policy chunks from the ChromaDB policy collection.
- Generated structured JSON retention briefs using the LLM and validated them with Pydantic.
- Applied retry and validation checks for subscriber ID, risk band, recommended action, and policy source.

**Retention action rules:**
- High risk with at least 3 failed recharges: auto-renew setup call + grace extension.
- Other High-risk subscribers with at least 12 months tenure: 15% loyalty discount.
- Other High-risk subscribers: free add-on pack for 2 months.
- Medium- and Low-risk subscribers: no offer.

**Evaluation results:**

| Metric | Result |
|---|---:|
| Subscribers processed | 15 |
| Valid briefs | 15 |
| Manual review | 0 |
| Risk band — High | 14 |
| Risk band — Medium | 1 |
| Risk band — Low | 0 |
| Auto-renew setup + grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No offer | 1 |

All 15 retention briefs passed validation on the first attempt. The output was saved to `outputs/retention_briefs.jsonl`.

LLM Configuration

The project uses the mock LLM by default, so an API key is not required for the default experiments.

For live API usage, set LLM_MODE=live and configure the OPENROUTER_API_KEY environment variable before running the relevant scripts.

## Limitations and Next Steps
### Limitations

1. **Synthetic dataset:** The subscriber, recharge, and support ticket data are synthetic. Real customer behavior may differ.
2. **Limited observation period:** The analysis uses a fixed six-month observation window ending on 31 March 2026. Subscriber behavior may change over time.
3. **Mock LLM:** Most experiments use the deterministic mock LLM. Responses from a live LLM may vary in accuracy, consistency, latency, and cost.
4. **Limited retention evaluation:** The retention priority list contains only 15 subscribers selected from the test data. This does not represent a prospective real-world retention campaign.
5. **RAG similarity threshold:** The selected threshold separates answerable and unanswerable questions in the evaluation dataset, but the similarity margin is narrow and requires testing on more questions.
6. **Rule-based retention offers:** Retention actions use predefined business rules. Their actual impact on subscriber retention has not been measured.

### Next Steps

1. Evaluate the churn model using real subscriber data and additional time periods.
2. Monitor model performance and retrain periodically as customer behavior changes.
3. Test the copilot with a live LLM and evaluate response quality, latency, and cost.
4. Expand the policy knowledge base and evaluate retrieval using a larger question set.
5. Conduct controlled retention campaigns to measure whether recommended offers reduce churn.
6. Add monitoring, human approval, and audit logs before deploying the system in production.

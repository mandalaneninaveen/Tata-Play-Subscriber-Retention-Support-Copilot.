
"""Part D Task 5: Subscriber Retention Copilot."""

import os
import json
import sqlite3

import pandas as pd
import numpy as np
import joblib

from typing import Literal
from pydantic import BaseModel, ValidationError

from features import get_model_features
from llm_client import call_llm

from part_d import (
    load_policy_chunks,
    build_policy_collection,
    retrieve_policy
)


# ==========================================
# TASK 5: RETENTION BRIEF MODEL
# ==========================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ==========================================
# LOAD PROJECT DATA AND MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(
    BASE_DIR, "data", "tataplay.db"
)

PRIORITY_PATH = os.path.join(
    BASE_DIR, "outputs", "retention_priority.csv"
)

SEGMENTS_PATH = os.path.join(
    BASE_DIR, "outputs", "segments.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "outputs", "churn_model.joblib"
)

retention_priority = pd.read_csv(PRIORITY_PATH)
segments = pd.read_csv(SEGMENTS_PATH)

churn_model = joblib.load(MODEL_PATH)


# ==========================================
# DATABASE LOOKUP
# ==========================================

def get_subscriber_facts(subscriber_id):
    """Get tenure and failed recharge count from SQLite."""

    conn = sqlite3.connect(DB_PATH)

    query = """
    SELECT
        s.subscriber_id,
        s.tenure_months,
        COALESCE(
            SUM(
                CASE
                    WHEN r.status = 'failed' THEN 1
                    ELSE 0
                END
            ), 0
        ) AS n_failed_6m
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND date(r.recharge_date) <= date('2026-03-31')
    WHERE s.subscriber_id = ?
    GROUP BY s.subscriber_id, s.tenure_months
    """

    try:
        result = pd.read_sql_query(
            query,
            conn,
            params=(subscriber_id,)
        )
    finally:
        conn.close()

    if result.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    return result.iloc[0]


# ==========================================
# CHURN PROBABILITY AND RISK BAND
# ==========================================

def get_risk_band(probability):
    """Assign a risk band based on churn probability."""

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    else:
        return "Low"


def verify_subscriber_risk(subscriber_id):
    """Verify the saved probability using the trained model."""

    row = retention_priority[
        retention_priority["subscriber_id"] == subscriber_id
    ]

    if row.empty:
        raise ValueError(
            f"Subscriber not found in priority file: {subscriber_id}"
        )

    saved_probability = float(
        row.iloc[0]["churn_probability"]
    )

    # Build the same features used by Part B.
    features = get_model_features(subscriber_id)

    # Preserve missing values as NaN.
    features = features.replace({None: np.nan})

    # Rescore using the saved Random Forest model.
    rescored_probability = float(
        churn_model.predict_proba(features)[0][1]
    )

    # Check agreement to four decimal places.
    assert round(saved_probability, 4) == round(
        rescored_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"saved={saved_probability:.4f}, "
        f"rescored={rescored_probability:.4f}"
    )

    risk_band = get_risk_band(rescored_probability)

    return (
        saved_probability,
        rescored_probability,
        risk_band
    )


# ==========================================
# RETENTION OFFER RULES
# ==========================================

def recommend_retention_action(
    risk_band,
    tenure_months,
    n_failed
):
    """Choose a retention action using assignment rules."""

    if risk_band == "High" and n_failed >= 3:
        return "auto-renew setup call + grace extension"

    elif risk_band == "High" and tenure_months >= 12:
        return "15% loyalty discount"

    elif risk_band == "High":
        return "free add-on pack 2 months"

    else:
        return "no offer"


# ==========================================
# RETENTION BRIEF GENERATION
# ==========================================

def build_brief(subscriber_id, collection):
    """Generate and validate one subscriber retention brief."""

    # 1. Get subscriber facts from SQLite.
    facts = get_subscriber_facts(subscriber_id)

    tenure_months = int(facts["tenure_months"])
    n_failed = int(facts["n_failed_6m"])

    # 2. Verify churn probability and risk band.
    (
        saved_probability,
        rescored_probability,
        risk_band
    ) = verify_subscriber_risk(subscriber_id)

    # 3. Get segment name.
    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(
            f"Segment not found: {subscriber_id}"
        )

    segment = str(
        segment_row.iloc[0]["segment_name"]
    )

    # 4. Determine the retention action.
    action = recommend_retention_action(
        risk_band,
        tenure_months,
        n_failed
    )

    # 5. Retrieve the top three policy chunks.
    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve_policy(
        collection,
        retrieval_query,
        k=3
    )

    if len(retrieved) != 3:
        raise ValueError(
            f"Expected 3 policy chunks for {subscriber_id}"
        )

    # 6. Build policy context.
    policy_context = ""

    for item in retrieved:
        policy_context += (
            f"[{item['source']}]\n"
            f"{item['text']}\n\n"
        )

    # 7. Build exact facts message.
    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    # 8. System prompt.
    system_message = (
        "RETENTION BRIEF. Return exactly one JSON object with "
        "the fields subscriber_id, risk_band, "
        "recommended_action, policy_source. "
        "Use only the supplied facts and policy context. "
        "The recommended_action MUST exactly match one of "
        "these four strings:\n"
        "1. auto-renew setup call + grace extension\n"
        "2. 15% loyalty discount\n"
        "3. free add-on pack 2 months\n"
        "4. no offer\n"
        "Choose the action using these rules:\n"
        "- High risk and at least 3 failed recharges: "
        "auto-renew setup call + grace extension\n"
        "- Otherwise, High risk and tenure at least 12 months: "
        "15% loyalty discount\n"
        "- Otherwise, High risk: free add-on pack 2 months\n"
        "- Medium or Low risk: no offer\n"
        "The policy_source must be retention_offers_policy.txt. "
        "Do not include markdown or explanations."
    )

    # 9. Generate and validate the brief with retries.
    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    for attempt in range(3):

        # Keep raw defined even if the LLM call fails.
        raw = ""

        try:
            raw = call_llm(
                messages,
                temperature=0.0,
                max_tokens=300
            )

            print("EXPECTED ACTION:", action)
            print("RAW LLM RESPONSE:", raw)

            # Parse JSON.
            data = json.loads(raw)

            # Validate using Pydantic.
            brief = RetentionBrief.model_validate(data)

            # Check subscriber ID.
            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Subscriber ID mismatch"
                )

            # Check risk band.
            if brief.risk_band != risk_band:
                raise ValueError(
                    "Risk band mismatch"
                )

            # Check recommended action.
            generated_action = (
                brief.recommended_action.lower()
            )

            if action == "auto-renew setup call + grace extension":

                if not (
                    "auto-renew" in generated_action
                    and "grace extension" in generated_action
                ):
                    raise ValueError(
                        "Retention action mismatch"
                    )

                elif action == "15% loyalty discount":
                 if not (
                    ("15%" in generated_action or
                     "15 percent" in generated_action)
                    and "loyalty" in generated_action
                ):
                    raise ValueError("Retention action mismatch")

            elif action == "free add-on pack 2 months":
                if not (
                    "free" in generated_action
                    and "add-on" in generated_action
                ):
                    raise ValueError("Retention action mismatch")

            elif action == "no offer":
                if not (
                    "no offer" in generated_action
                    or "no retention offer" in generated_action
                ):
                    raise ValueError("Retention action mismatch")

            # Save the exact required action string.
            brief.recommended_action = action

            # Check policy source.
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError(
                    "Invalid policy source"
                )

            # Return validated result.
            return {
                "subscriber_id": subscriber_id,
                "saved_probability": round(
                    saved_probability, 4
                ),
                "rescored_probability": round(
                    rescored_probability, 4
                ),
                "tenure_months": tenure_months,
                "failed_recharges_6m": n_failed,
                "segment": segment,
                "status": "valid",
                "attempts": attempt + 1,
                "brief": brief.model_dump()
            }

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError
        ) as error:

            print(
                f"Attempt {attempt + 1} failed for "
                f"{subscriber_id}: {error}"
            )

            # Retry with validation feedback.
            if attempt < 2:

                messages.append({
                    "role": "assistant",
                    "content": raw
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{error}. Please correct the JSON response "
                        "and return one valid JSON object only."
                    )
                })

    # All three attempts failed.
    raise ValueError(
        f"Manual review required for {subscriber_id} "
        "after 3 failed attempts."
    )


# ==========================================
# RUN TASK 5 FOR ALL 15 SUBSCRIBERS
# ==========================================

if __name__ == "__main__":

    # Load policy documents.
    policy_chunks = load_policy_chunks()

    policy_client, policy_collection = (
        build_policy_collection(policy_chunks)
    )

    output_path = os.path.join(
        BASE_DIR,
        "outputs",
        "retention_briefs.jsonl"
    )

    results = []

    print("\nPROCESSING RETENTION PRIORITY SUBSCRIBERS...")

    # Process all 15 priority subscribers.
    for subscriber_id in retention_priority["subscriber_id"]:

        print(f"\nProcessing {subscriber_id}...")

        try:
            result = build_brief(
                subscriber_id,
                policy_collection
            )

            results.append(result)

            print("Status:", result["status"])
            print(
                "Risk band:",
                result["brief"]["risk_band"]
            )
            print(
                "Action:",
                result["brief"]["recommended_action"]
            )
            print("Attempts:", result["attempts"])

        except Exception as error:

            result = {
                "subscriber_id": subscriber_id,
                "status": "manual_review",
                "error": str(error)
            }

            results.append(result)

            print("Manual review:", error)

    # Save one JSON object per line.
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:
            file.write(
                json.dumps(result) + "\n"
            )

    # Calculate summary.
    valid_results = [
        result
        for result in results
        if result["status"] == "valid"
    ]

    print("\nTASK 5 RETENTION COPILOT SUMMARY")

    print("Total subscribers:", len(results))
    print("Valid briefs:", len(valid_results))
    print(
        "Manual review:",
        len(results) - len(valid_results)
    )

    # Risk band counts.
    print("\nRISK BAND COUNTS")

    risk_counts = {}

    for result in valid_results:

        band = result["brief"]["risk_band"]

        risk_counts[band] = (
            risk_counts.get(band, 0) + 1
        )

    print(risk_counts)

    # Recommended action counts.
    print("\nRECOMMENDED ACTION COUNTS")

    action_counts = {}

    for result in valid_results:

        action = result["brief"]["recommended_action"]

        action_counts[action] = (
            action_counts.get(action, 0) + 1
        )

    print(action_counts)

    print("\nSaved:", output_path)

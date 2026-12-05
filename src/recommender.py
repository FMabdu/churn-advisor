"""Rule-based retention recommender: maps churn risk + customer profile to an offer.

Sensitive attributes (gender, SeniorCitizen) are deliberately NOT inputs of
this module, so they cannot influence which offer a customer receives.
"""
from __future__ import annotations

import pandas as pd

from src.logger import get_logger
from src.settings import get_section

logger = get_logger(__name__)

MONTHLY_CONTRACT = "Month-to-month"

OFFERS = {
    "low_loyalty": "Low risk: enroll in a loyalty program or offer a plan upgrade (upsell).",
    "medium_contract": "Medium risk: offer a small discount to switch to an annual contract.",
    "medium_general": "Medium risk: make a follow-up call to check satisfaction and offer extra benefits.",
    "high_contract": "High risk: offer a strong discount (e.g., two free months) for an annual contract.",
    "high_price": "High risk: review the plan and offer a discount or a cheaper plan that fits their usage.",
    "high_new": "High risk: new customer. Make a welcome call, give personal onboarding support, and offer a first-month deal.",
    "high_general": "High risk: personal outreach from an account manager with a loyalty reward.",
}


def get_risk_level(churn_probability: float, config: dict | None = None) -> str:
    """Return 'low', 'medium' or 'high' for a score in [0, 1].

    Thresholds come from recommender.high_risk / medium_risk in config.yaml.
    """
    if pd.isna(churn_probability) or not 0 <= churn_probability <= 1:
        raise ValueError(f"churn_probability must be between 0 and 1, got {churn_probability}")
    cfg = get_section("recommender", config)
    if churn_probability >= cfg["high_risk"]:
        return "high"
    if churn_probability >= cfg["medium_risk"]:
        return "medium"
    return "low"


def recommend_offer(cluster_id, churn_probability, contract=None,
                    monthly_charges=None, tenure=None, config=None) -> str:
    """Return a retention offer (text) for one customer.

    cluster_id is kept for the agreed interface and for logging; the rules
    work even if it is None (so the recommender does not depend on clustering).
    """
    cfg = get_section("recommender", config)
    level = get_risk_level(churn_probability, config)
    is_monthly = contract == MONTHLY_CONTRACT

    if level == "low":
        key = "low_loyalty"
    elif level == "medium":
        key = "medium_contract" if is_monthly else "medium_general"
    else:  # high: most specific rule first, most general last
        has_high_charges = (monthly_charges is not None
                            and monthly_charges >= cfg["high_charges"])
        is_new = tenure is not None and tenure < cfg["new_customer_months"]
        if is_monthly and is_new:
            key = "high_new"
        elif has_high_charges:
            key = "high_price"
        elif is_monthly:
            key = "high_contract"
        else:
            key = "high_general"

    logger.debug("cluster=%s p=%.2f level=%s -> %s", cluster_id, churn_probability, level, key)
    return OFFERS[key]


def add_recommendations(df: pd.DataFrame, proba_col: str = "churn_probability",
                        cluster_col: str = "cluster", config: dict | None = None
                        ) -> pd.DataFrame:
    """Batch mode: add 'risk_level' and 'recommended_offer' columns."""
    if proba_col not in df.columns:
        raise ValueError(f"Column '{proba_col}' not found. Run predict_churn first.")
    out = df.copy()
    out["risk_level"] = out[proba_col].apply(lambda p: get_risk_level(p, config))
    out["recommended_offer"] = out.apply(
        lambda r: recommend_offer(
            r.get(cluster_col),
            r[proba_col],
            contract=r.get("Contract"),
            monthly_charges=r.get("MonthlyCharges"),
            tenure=r.get("tenure"),
            config=config,
        ),
        axis=1,
    )
    logger.info("Recommendations added for %d customers", len(out))
    return out
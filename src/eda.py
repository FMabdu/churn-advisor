"""Exploratory Data Analysis and Visualization."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.logger import get_logger

logger = get_logger(__name__)


def check_columns(df, columns):
    """Validate the required columns."""
    if df.empty:
        logger.error("Empty dataset")
        raise ValueError("Dataset is empty.")

    missing = [col for col in columns if col not in df.columns]

    if missing:
        logger.error("Missing columns: %s", missing)
        raise ValueError(f"Missing columns: {missing}")


def churn_indicator(df):
    """Convert churn labels to numerical values for analysis."""
    check_columns(df, ["Churn"])

    churn = df["Churn"].map({"Yes": 1, "No": 0})

    if churn.isna().any():
        logger.error("Invalid Churn values")
        raise ValueError("Churn must contain Yes or No.")

    return churn


def descriptive_statistics(df):
    """Generate descriptive statistics."""
    check_columns(df, [])
    logger.info("Generating descriptive statistics")
    return df.describe(include="all").T


def churn_summary(df):
    """Calculate customer counts and churn rate."""
    churn = churn_indicator(df)

    return {
        "total_customers": len(df),
        "churned_customers": int(churn.sum()),
        "retained_customers": int((churn == 0).sum()),
        "churn_rate": round(churn.mean() * 100, 2)
    }


def churn_by_contract(df):
    """Calculate churn rate by contract type."""
    check_columns(df, ["Contract"])
    churn = churn_indicator(df)

    return (churn.groupby(df["Contract"]).mean() * 100).sort_values(
        ascending=False
    )


def plot_churn_distribution(df):
    """Plot customer churn distribution."""
    churn_indicator(df)

    counts = df["Churn"].value_counts().reindex(
        ["No", "Yes"], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values,
           color=["#4CAF50", "#E57373"])

    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")

    fig.tight_layout()
    logger.info("Churn distribution chart created")

    return fig


def plot_churn_by_contract(df):
    """Plot churn rate by contract type."""
    rates = churn_by_contract(df)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rates.index, rates.values, color="#5271FF")

    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 100)

    fig.tight_layout()
    logger.info("Contract churn chart created")

    return fig


def plot_monthly_charges(df):
    """Compare monthly charges by churn status."""
    check_columns(df, ["MonthlyCharges"])
    churn_indicator(df)

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.boxplot(data=df, x="Churn", y="MonthlyCharges",
                order=["No", "Yes"], color="#76A9EA", ax=ax)

    ax.set_title("Monthly Charges by Churn Status")
    ax.set_ylabel("Monthly Charges")

    fig.tight_layout()
    logger.info("Monthly charges chart created")

    return fig


def plot_tenure(df):
    """Compare customer tenure by churn status."""
    check_columns(df, ["tenure"])
    churn_indicator(df)

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.boxplot(data=df, x="Churn", y="tenure",
                order=["No", "Yes"], color="#76A9EA", ax=ax)

    ax.set_title("Customer Tenure by Churn Status")
    ax.set_ylabel("Tenure (Months)")

    fig.tight_layout()
    logger.info("Tenure chart created")

    return fig


def generate_insights(df):
    """Generate insights from customer data."""
    check_columns(df, ["Contract", "MonthlyCharges", "tenure"])

    summary = churn_summary(df)
    rates = churn_by_contract(df)

    insights = [
        f"Total customers: {summary['total_customers']}",
        f"Overall churn rate: {summary['churn_rate']}%"
    ]

    if not rates.empty:
        insights.append(
            f"Highest observed churn rate: "
            f"{rates.idxmax()} ({rates.max():.2f}%)."
        )

    averages = df.groupby("Churn")[["MonthlyCharges", "tenure"]].mean()

    if {"Yes", "No"}.issubset(averages.index):
        insights.append(
            f"Average monthly charges: churned customers "
            f"{averages.loc['Yes', 'MonthlyCharges']:.2f}, "
            f"retained customers "
            f"{averages.loc['No', 'MonthlyCharges']:.2f}."
        )

        insights.append(
            f"Average tenure: churned customers "
            f"{averages.loc['Yes', 'tenure']:.2f} months, "
            f"retained customers "
            f"{averages.loc['No', 'tenure']:.2f} months."
        )

    logger.info("EDA insights generated")

    return insights
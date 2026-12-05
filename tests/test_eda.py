import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml

from src.eda import (
    churn_summary,
    plot_churn_distribution,
    plot_churn_by_contract,
    plot_monthly_charges,
    plot_tenure,
    generate_insights,
)


@pytest.fixture
def sample_data():
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return pd.read_csv(config["paths"]["sample_data"])


def test_churn_summary(sample_data):
    summary = churn_summary(sample_data)

    assert summary["total_customers"] == 10
    assert summary["churned_customers"] == 4
    assert summary["retained_customers"] == 6
    assert summary["churn_rate"] == pytest.approx(40.0)


@pytest.mark.parametrize("plot_function", [
    plot_churn_distribution,
    plot_churn_by_contract,
    plot_monthly_charges,
    plot_tenure,
])
def test_visualizations(sample_data, plot_function):
    fig = plot_function(sample_data)

    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) > 0

    plt.close(fig)


def test_generate_insights(sample_data):
    insights = generate_insights(sample_data)

    assert isinstance(insights, list)
    assert len(insights) > 0


def test_empty_dataset():
    with pytest.raises(ValueError):
        churn_summary(pd.DataFrame())
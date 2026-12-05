from pathlib import Path

import pandas as pd
import streamlit as st

from src.load_data import DataLoadError, load_config, load_data
from src.logger import get_logger, setup_logging
from src.validation import validate_data

st.set_page_config(page_title="Churn Advisor", page_icon="📊", layout="wide")

logger = get_logger("app")

PAGES = [
    "Upload CSV",
    "Dashboard",
    "Churn Prediction",
    "Clustering",
    "Single Customer Simulator",
    "Export",
]


@st.cache_resource
def init_app() -> dict:
    """Load config.yaml once and set up logging."""
    config = load_config()
    setup_logging(
        level=config.get("logging", {}).get("level", "INFO"),
        log_file=config.get("paths", {}).get("log_file"),
    )
    return config


try:
    config = init_app()
except DataLoadError as exc:
    st.error(f"Could not load config.yaml: {exc}")
    st.stop()


def require_data():
    """Stop the page with a friendly message if no valid CSV was loaded yet."""
    if "df" not in st.session_state:
        st.warning("Please upload a valid CSV file first on the 'Upload CSV' page.")
        st.stop()


def process_source(source, name: str) -> None:
    """Load + validate a CSV source and store the result in session_state."""
    # Clear old data so a bad file never leaves stale results on other pages
    for key in ("df", "validation_report", "file_name"):
        st.session_state.pop(key, None)

    try:
        df = load_data(source)
    except DataLoadError as exc:
        st.error(f"❌ {exc}")
        return
    except Exception:
        logger.exception("Unexpected error while loading %s", name)
        st.error("❌ Unexpected error while reading the file. Please check it is a valid CSV.")
        return

    try:
        report = validate_data(df, config)
    except Exception:
        logger.exception("Unexpected error while validating %s", name)
        st.error("❌ Unexpected error while validating the file.")
        return

    if not report["is_valid"]:
        st.error("❌ The file is not valid. Please fix these problems and upload it again:")
        for msg in report["errors"]:
            st.error(msg)
        return

    st.session_state["df"] = df
    st.session_state["validation_report"] = report
    st.session_state["file_name"] = name
    logger.info("File accepted: %s (%d rows)", name, len(df))

    st.success(f"✅ File '{name}' loaded and validated successfully.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", report["details"]["n_rows"])
    c2.metric("Columns", report["details"]["n_columns"])
    c3.metric("Warnings", len(report["warnings"]))

    if report["warnings"]:
        with st.expander("⚠️ Warnings (these will be handled by the cleaning step)"):
            for msg in report["warnings"]:
                st.warning(msg)

    with st.expander("Full validation details"):
        st.json(report["details"])

    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)


# ---------------- Sidebar ----------------
st.sidebar.title("Churn Advisor")
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.info(
    "Sensitive attributes such as gender and senior-citizen status are not "
    "used to decide retention offers, to avoid unfair treatment."
)

# ---------------- Pages ----------------
if page == "Upload CSV":
    st.title("Upload CSV")
    st.write(
        "Upload a customer CSV file. The app checks it for problems before "
        "running any analysis."
    )

    required = list(config.get("schema", {}).keys())
    with st.expander("Required columns"):
        st.code(", ".join(required))

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    sample_path = config.get("paths", {}).get("sample_data")
    use_sample = st.button("Or use the sample data")

    if uploaded is not None:
        uploaded.seek(0)  # Streamlit reruns: always read from the start
        process_source(uploaded, uploaded.name)
    elif use_sample:
        if sample_path and Path(sample_path).exists():
            process_source(sample_path, Path(sample_path).name)
        else:
            st.error(f"Sample file not found: {sample_path}")
    elif "df" in st.session_state:
        st.info(
            f"Currently loaded: **{st.session_state['file_name']}** "
            f"({len(st.session_state['df'])} rows). Upload another file to replace it."
        )

elif page == "Dashboard":
    st.title("Dashboard")
    require_data()
    df = st.session_state["df"]
    target = config["dataset"]["target_column"]
    id_col = config["dataset"]["id_column"]

    is_churn = df[target].astype(str).str.strip().eq("Yes")
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", len(df))
    c2.metric("Churn rate", f"{is_churn.mean() * 100:.1f}%")
    c3.metric("Avg tenure (months)", f"{tenure.mean():.1f}")
    c4.metric("Avg monthly charges", f"{monthly.mean():.1f}")

    st.subheader("Churn vs. no churn")
    st.bar_chart(is_churn.map({True: "Churn", False: "Stayed"}).value_counts())

    st.subheader("Churn rate by category")
    text_cols = [
        c for c, kind in config["schema"].items()
        if kind == "text" and c not in (id_col, target) and c in df.columns
    ]
    chosen = st.selectbox("Choose a column", text_cols,
                          index=text_cols.index("Contract") if "Contract" in text_cols else 0)
    rate = is_churn.groupby(df[chosen]).mean() * 100
    st.bar_chart(rate)
    st.caption("Percentage of customers who churned in each group.")

    st.subheader("Churn rate by tenure")
    bins = pd.cut(tenure, [-1, 12, 24, 48, 72, 1000],
                  labels=["0-12", "13-24", "25-48", "49-72", "73+"])
    st.bar_chart(is_churn.groupby(bins, observed=False).mean() * 100)
    st.caption("Months with the company. New customers usually churn more.")

elif page == "Churn Prediction":
    st.title("Churn Prediction")
    require_data()
    st.write("Predictions and retention recommendations will go here.")

elif page == "Clustering":
    st.title("Clustering")
    require_data()
    st.write("Customer segments will go here.")

elif page == "Single Customer Simulator":
    st.title("Single Customer Simulator")
    st.write("Enter the details of one customer to see the churn risk and a suggested offer.")

    allowed = config.get("allowed_values", {})
    yes_no = ["Yes", "No"]

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", allowed.get("gender", ["Male", "Female"]))
            senior = st.selectbox("Senior citizen", [0, 1],
                                  format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", allowed.get("Partner", yes_no))
            dependents = st.selectbox("Dependents", allowed.get("Dependents", yes_no))
            tenure_in = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

        with c2:
            phone = st.selectbox("Phone service", allowed.get("PhoneService", yes_no))
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service",
                                    allowed.get("InternetService", ["DSL", "Fiber optic", "No"]))
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])

        with c3:
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract",
                                    allowed.get("Contract", ["Month-to-month", "One year", "Two year"]))

        c4, c5, c6 = st.columns(3)
        with c4:
            paperless = st.selectbox("Paperless billing", allowed.get("PaperlessBilling", yes_no))
        with c5:
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
        with c6:
            monthly_in = st.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=70.0)

        submitted = st.form_submit_button("Predict churn risk")

    if submitted:
        customer = {
            "customerID": "SIMULATED",
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure_in,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_in,
            "TotalCharges": round(monthly_in * tenure_in, 2),
        }
        st.session_state["simulated_customer"] = customer
        st.success("Customer saved. The prediction will appear here once the model is connected.")
        st.json(customer)

elif page == "Export":
    st.title("Export")
    require_data()

    results = st.session_state.get("results")
    if results is not None:
        export_df = results
        st.info("Exporting the prediction results.")
    else:
        export_df = st.session_state["df"]
        st.info("No prediction results yet, so this exports the validated uploaded data.")

    st.dataframe(export_df.head(20), use_container_width=True)
    st.caption(f"{len(export_df)} rows, {export_df.shape[1]} columns")

    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="churn_results.csv",
        mime="text/csv",
    )
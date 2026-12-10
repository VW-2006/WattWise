
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="WattWise | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ----------------------------------
# CUSTOM STYLING
# ----------------------------------

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 100%;
}
h1, h2, h3 {
    letter-spacing: -0.5px;
}
div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# FILE PATHS
# ----------------------------------

DATA_PATH = Path(
    "data/processed/consumption_patterns.csv"
)

RECOMMENDATION_PATH = Path(
    "outputs/reports/energy_recommendations.csv"
)

MODEL_PATH = Path(
    "models/random_forest_model.pkl"
)

# ----------------------------------
# LOAD DATA
# ----------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_recommendations():
    return pd.read_csv(RECOMMENDATION_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()

# ----------------------------------
# HEADER
# ----------------------------------

st.title("⚡ WattWise – Smart Energy Intelligence")

st.caption(
    "AI-Powered Household Energy Consumption "
    "Analysis, Prediction & Efficiency Insights"
)

st.divider()

# ----------------------------------
# FILTERS
# ----------------------------------

st.subheader("📅 Energy Data Filters")

min_date = df["date"].min().date()
max_date = df["date"].max().date()

selected_dates = st.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(selected_dates) == 2:

    start_date, end_date = selected_dates

    filtered_df = df[
        (df["date"].dt.date >= start_date)
        & (df["date"].dt.date <= end_date)
    ].copy()

else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.warning("No records found for the selected dates.")
    st.stop()

# ----------------------------------
# KPI CARDS
# ----------------------------------

total_records = len(filtered_df)

average_usage = filtered_df["Appliances"].mean()

maximum_usage = filtered_df["Appliances"].max()

anomaly_count = (
    filtered_df["anomaly_label"] == "Unusual"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{total_records:,}"
)

col2.metric(
    "Average Usage",
    f"{average_usage:.2f} Wh"
)

col3.metric(
    "Maximum Usage",
    f"{maximum_usage:.2f} Wh"
)

col4.metric(
    "Unusual Readings",
    f"{anomaly_count:,}"
)

st.divider()

# ----------------------------------
# ENERGY CONSUMPTION ANALYSIS
# ----------------------------------

st.header("📊 Energy Consumption Analysis")

col1, col2 = st.columns(2)

with col1:

    daily = (
        filtered_df.set_index("date")["Appliances"]
        .resample("D")
        .mean()
        .reset_index()
    )

    fig = px.line(
        daily,
        x="date",
        y="Appliances",
        title="Daily Average Appliance Consumption"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

with col2:

    hourly = (
        filtered_df.groupby("hour")["Appliances"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        hourly,
        x="hour",
        y="Appliances",
        title="Average Hourly Consumption"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)

with col3:

    weekdays = (
        filtered_df.groupby("day_of_week")["Appliances"]
        .mean()
        .reset_index()
    )

    day_names = {
        0: "Mon",
        1: "Tue",
        2: "Wed",
        3: "Thu",
        4: "Fri",
        5: "Sat",
        6: "Sun"
    }

    weekdays["Day"] = weekdays["day_of_week"].map(
        day_names
    )

    fig = px.bar(
        weekdays,
        x="Day",
        y="Appliances",
        title="Average Consumption by Weekday"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

with col4:

    periods = (
        filtered_df.groupby("time_period")["Appliances"]
        .mean()
        .reset_index()
    )

    fig = px.pie(
        periods,
        names="time_period",
        values="Appliances",
        title="Relative Average Consumption by Time Period"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ----------------------------------
# MACHINE LEARNING PREDICTION
# ----------------------------------

st.header("🤖 Machine Learning Predictions")

if MODEL_PATH.exists():

    saved = load_model()

    model = saved["model"]
    feature_names = saved["features"]

    excluded = [
        "Appliances",
        "date",
        "rv1",
        "rv2",
        "consumption_cluster",
        "anomaly",
        "anomaly_label"
    ]

    X = filtered_df.drop(
        columns=excluded,
        errors="ignore"
    )

    X = pd.get_dummies(X, drop_first=True)

    X = X.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Use historical test-period observations
    test_start = df["date"].iloc[int(len(df) * 0.8)]

    test_mask = filtered_df["date"] >= test_start

    X_test = X.loc[test_mask]

    actual = filtered_df.loc[
        test_mask, "Appliances"
    ]

    if X_test.empty:

        st.info(
            "Select dates within the final 20% of the "
            "dataset to view held-out test predictions."
        )

    else:

        predictions = model.predict(X_test)

        result = pd.DataFrame({
            "date": filtered_df.loc[test_mask, "date"].values,
            "Actual": actual.values,
            "Predicted": predictions
        })

        mae = mean_absolute_error(
            result["Actual"], result["Predicted"]
        )

        rmse = np.sqrt(
            mean_squared_error(
                result["Actual"], result["Predicted"]
            )
        )

        r2 = r2_score(
            result["Actual"], result["Predicted"]
        ) if len(result) > 1 else float("nan")

        m1, m2, m3 = st.columns(3)

        m1.metric("MAE", f"{mae:.2f} Wh")
        m2.metric("RMSE", f"{rmse:.2f} Wh")
        m3.metric("R² Score", f"{r2:.3f}")

        fig = px.line(
            result.head(150),
            x="date",
            y=["Actual", "Predicted"],
            title="Actual vs Predicted Energy Consumption"
        )

        fig.update_layout(height=380)

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Metrics are calculated for the selected "
            "historical test-period records, not new "
            "future observations."
        )

else:

    st.warning(
        "Train the Random Forest model to display predictions."
    )

st.divider()

# ----------------------------------
# CLUSTERING & ANOMALY DETECTION
# ----------------------------------

st.header("🔍 Consumption Patterns & Anomalies")

col1, col2 = st.columns(2)

with col1:

    cluster_counts = (
        filtered_df["consumption_cluster"]
        .value_counts()
        .reset_index()
    )

    cluster_counts.columns = [
        "Cluster", "Records"
    ]

    fig = px.bar(
        cluster_counts,
        x="Cluster",
        y="Records",
        color="Cluster",
        title="Consumption Cluster Distribution"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

with col2:

    anomaly_counts = (
        filtered_df["anomaly_label"]
        .value_counts()
        .reset_index()
    )

    anomaly_counts.columns = [
        "Status", "Records"
    ]

    fig = px.pie(
        anomaly_counts,
        names="Status",
        values="Records",
        title="Normal vs Unusual Observations"
    )

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

st.subheader("Cluster Consumption Summary")

cluster_summary = (
    filtered_df.groupby("consumption_cluster")["Appliances"]
    .agg(["mean", "min", "max", "count"])
    .round(2)
)

st.dataframe(
    cluster_summary,
    use_container_width=True
)

st.divider()

# ----------------------------------
# SMART RECOMMENDATIONS
# ----------------------------------

st.header("💡 Smart Energy Recommendations")

if RECOMMENDATION_PATH.exists():

    recommendations = load_recommendations()

    cols = st.columns(2)

    for index, row in recommendations.iterrows():

        with cols[index % 2]:

            with st.container(border=True):

                st.subheader(row["Category"])

                st.write("**Finding:**")
                st.write(row["Finding"])

                st.write("**Recommendation:**")
                st.write(row["Recommendation"])

    st.caption(
        "Recommendations are based on the complete "
        "processed dataset and do not update with "
        "the selected date filter."
    )

else:

    st.warning("Generate recommendations first.")

st.divider()

# ----------------------------------
# DATA EXPLORER
# ----------------------------------

st.header("📁 Dataset Explorer")

st.write(
    "Explore the underlying energy consumption records."
)

st.dataframe(
    filtered_df.head(500),
    use_container_width=True
)

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇ Download Filtered Dataset",
    data=csv,
    file_name="wattwise_filtered_data.csv",
    mime="text/csv"
)

# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.caption(
    "⚡ WattWise | AI-Powered Smart Energy Intelligence"
)

st.caption(
    "Dataset: UCI Appliances Energy Prediction | "
    "Python • Pandas • Scikit-learn • Plotly • Streamlit"
)

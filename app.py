import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Canada Workforce Compensation Dashboard",
    page_icon="🍁",
    layout="wide",
)

DEFAULT_FILE = "sample_canada_employee_dashboard_data-v2.xlsx"
REQUIRED_COLS = {"name", "age", "city", "salary", "gender"}


@st.cache_data
def load_data(file_source) -> pd.DataFrame:
    xls = pd.ExcelFile(file_source)
    sheet = "Employee_Data" if "Employee_Data" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
    df = df.dropna(subset=list(REQUIRED_COLS)).copy()
    df["age"] = df["age"].astype(int)
    return df


def format_mode(series: pd.Series, prefix: str = "", suffix: str = "") -> str:
    modes = series.mode().tolist()
    if not modes:
        return "N/A"
    return ", ".join(f"{prefix}{v:,.0f}{suffix}" for v in modes)


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    flagged = []
    for city, group in df.groupby("city"):
        q1, q3 = group["salary"].quantile(0.25), group["salary"].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = group[(group["salary"] < lower) | (group["salary"] > upper)].copy()
        out["outlier_type"] = np.where(out["salary"] > upper, "High Salary Outlier", "Low Salary Outlier")
        flagged.append(out)
    return pd.concat(flagged, ignore_index=True) if flagged else pd.DataFrame()


st.title("🍁 Canada Workforce Compensation & Demographics Dashboard")

with st.sidebar:
    st.header("Upload Data")
    uploaded_file = st.file_uploader(
        "Upload Excel file (.xlsx)",
        type=["xlsx"],
        help="Required columns: name, age, city, salary, gender",
    )

    try:
        if uploaded_file is not None:
            df = load_data(uploaded_file)
            st.success("Loaded uploaded workbook")
        elif os.path.exists(DEFAULT_FILE):
            df = load_data(DEFAULT_FILE)
            st.info(f"Using sample file: `{DEFAULT_FILE}`")
        else:
            st.error("No Excel file found. Please upload an `.xlsx` file.")
            st.stop()
    except Exception as exc:
        st.error(f"Error reading Excel file: {exc}")
        st.stop()

# Key Data Section
st.subheader("Key data")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total records", f"{len(df):,}")
k2.metric("Mean Salary", f"CA${df['salary'].mean():,.0f}")
k3.metric("Median Salary", f"CA${df['salary'].median():,.0f}")
k4.metric("Mode Salary", format_mode(df["salary"], prefix="CA$"))

a1, a2 = st.columns(2)
a1.metric("Mean Age", f"{df['age'].mean():.1f} yrs")
a2.metric("Median Age", f"{df['age'].median():.1f} yrs")

st.markdown("**Mode Age (all values):**")
st.info(format_mode(df["age"], suffix=" yrs"))

st.divider()

# Row 1: Box Plot + Scatter Plot
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Salary Distribution & Outliers by City")
    fig_box = px.box(
        df,
        x="city",
        y="salary",
        color="city",
        points="outliers",
        hover_data=["name", "age", "gender"],
        labels={"city": "City", "salary": "Salary (CAD)"},
    )
    fig_box.update_layout(showlegend=False, yaxis_tickprefix="CA$", yaxis_tickformat=",")
    st.plotly_chart(fig_box, width="stretch")

with col2:
    st.subheader("2. Age vs. Salary Trajectory by Gender")
    fig_scatter = px.scatter(
        df,
        x="age",
        y="salary",
        color="gender",
        trendline="ols",
        hover_data=["name", "city"],
        labels={"age": "Age", "salary": "Salary (CAD)", "gender": "Gender"},
    )
    fig_scatter.update_layout(yaxis_tickprefix="CA$", yaxis_tickformat=",")
    st.plotly_chart(fig_scatter, width="stretch")

# Row 2: Stacked Bar Chart + Histogram
col3, col4 = st.columns(2)

with col3:
    st.subheader("3. Headcount & Gender Split by City")
    headcount_df = df.groupby(["city", "gender"]).size().reset_index(name="headcount")
    fig_bar = px.bar(
        headcount_df,
        x="city",
        y="headcount",
        color="gender",
        barmode="stack",
        text_auto=True,
        labels={"city": "City", "headcount": "Employees", "gender": "Gender"},
    )
    st.plotly_chart(fig_bar, width="stretch")

with col4:
    st.subheader("4. Overall Salary Distribution (Histogram)")
    fig_hist = px.histogram(
        df,
        x="salary",
        nbins=18,
        marginal="rug",
        color_discrete_sequence=["#9B2226"],
        labels={"salary": "Salary (CAD)"},
    )
    fig_hist.update_layout(xaxis_tickprefix="CA$", xaxis_tickformat=",", bargap=0.08)
    st.plotly_chart(fig_hist, width="stretch")

# Detected Outliers Table
st.divider()
outliers_df = detect_outliers_iqr(df)
st.subheader(f"Detected Outliers ({len(outliers_df)})")

if outliers_df.empty:
    st.info("No city-level salary outliers detected.")
else:
    st.dataframe(
        outliers_df[["name", "city", "age", "gender", "salary", "outlier_type"]].sort_values(
            by="salary", ascending=False
        ),
        width="stretch",
        hide_index=True,
    )

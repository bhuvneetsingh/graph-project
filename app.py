import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Canada Workforce Compensation Dashboard",
    page_icon="🍁",
    layout="wide",
)

DEFAULT_FILE = "sample_canada_employee_dashboard_data-v2.xlsx"
REQUIRED_COLS = {"name", "age", "city", "salary", "gender"}


@st.cache_data
def load_excel_data(file_source) -> tuple[pd.DataFrame, str, int]:
    """Reads the Employee_Data sheet (or first sheet) and returns cleaned df + raw audit info."""
    xls = pd.ExcelFile(file_source)
    sheet_to_use = "Employee_Data" if "Employee_Data" in xls.sheet_names else xls.sheet_names[0]
    raw = pd.read_excel(xls, sheet_name=sheet_to_use)
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    missing = REQUIRED_COLS - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    raw_row_count = len(raw)
    df = raw.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
    df = df.dropna(subset=["name", "age", "city", "salary", "gender"]).copy()
    df["age"] = df["age"].astype(int)
    return df, sheet_to_use, raw_row_count


def format_mode(series: pd.Series, prefix: str = "", suffix: str = "") -> str:
    """Safely computes and formats the mode(s) of a pandas Series."""
    modes = series.mode()
    if modes.empty:
        return "N/A"
    # Show up to 3 tied modes cleanly
    formatted = []
    for val in modes.iloc[:3]:
        if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
            formatted.append(f"{prefix}{val:,.0f}{suffix}")
        else:
            formatted.append(f"{prefix}{val}{suffix}")
    extra = f" (+{len(modes) - 3} more)" if len(modes) > 3 else ""
    return ", ".join(formatted) + extra


def build_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Computes Mean, Median, Mode, and dispersion stats for numeric columns."""
    rows = []
    specs = [
        ("Salary (CAD)", "salary", "CA$", ""),
        ("Age (Years)", "age", "", " yrs"),
    ]
    for label, col, pref, suff in specs:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        rows.append(
            {
                "Feature": label,
                "Count": int(s.count()),
                "Mean": f"{pref}{s.mean():,.2f}{suff}",
                "Median": f"{pref}{s.median():,.2f}{suff}",
                "Mode": format_mode(s, prefix=pref, suffix=suff),
                "Std Dev": f"{pref}{s.std():,.2f}{suff}",
                "Min": f"{pref}{s.min():,.0f}{suff}",
                "25% (Q1)": f"{pref}{q1:,.0f}{suff}",
                "75% (Q3)": f"{pref}{q3:,.0f}{suff}",
                "Max": f"{pref}{s.max():,.0f}{suff}",
                "IQR": f"{pref}{(q3 - q1):,.0f}{suff}",
                "Skewness": round(float(s.skew()), 2),
            }
        )
    return pd.DataFrame(rows)


def build_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Computes Mode, unique counts, and frequency shares for categorical columns."""
    rows = []
    for label, col in [("City", "city"), ("Gender", "gender"), ("Employee Name", "name")]:
        s = df[col]
        top_val = s.mode().iloc[0] if not s.mode().empty else "N/A"
        top_freq = int((s == top_val).sum()) if top_val != "N/A" else 0
        top_pct = (top_freq / len(s) * 100) if len(s) > 0 else 0.0
        rows.append(
            {
                "Feature": label,
                "Non-Null Count": int(s.count()),
                "Unique Values": int(s.nunique()),
                "Mode (Most Frequent)": format_mode(s),
                "Mode Frequency": f"{top_freq} ({top_pct:.1f}%)",
            }
        )
    return pd.DataFrame(rows)


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Flags salary outliers within each city using the 1.5 * IQR rule."""
    flagged = []
    for city, group in df.groupby("city"):
        q1 = group["salary"].quantile(0.25)
        q3 = group["salary"].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        city_outliers = group[(group["salary"] < lower) | (group["salary"] > upper)].copy()
        city_outliers["outlier_type"] = np.where(
            city_outliers["salary"] > upper, "High Salary Outlier", "Low Salary Outlier"
        )
        flagged.append(city_outliers)
    return pd.concat(flagged, ignore_index=True) if flagged else pd.DataFrame()


# Header
st.title("🍁 Canada Workforce Compensation & Demographics Dashboard")
st.caption("Interactive analytics across Canadian hubs (Toronto, Vancouver, Montreal, Calgary, Ottawa)")

# Sidebar: Data Upload & Filters
with st.sidebar:
    st.header("Data & Filters")
    uploaded_file = st.file_uploader(
        "Upload Excel file (.xlsx)",
        type=["xlsx"],
        help="Must contain columns: name, age, city, salary, gender",
    )

    try:
        if uploaded_file is not None:
            raw_df, active_sheet, raw_rows = load_excel_data(uploaded_file)
            source_label = uploaded_file.name
            st.success("Loaded uploaded workbook")
        elif os.path.exists(DEFAULT_FILE):
            raw_df, active_sheet, raw_rows = load_excel_data(DEFAULT_FILE)
            source_label = DEFAULT_FILE
            st.info(f"Using sample file: `{DEFAULT_FILE}`")
        else:
            st.error("No Excel file found. Please upload an `.xlsx` file above.")
            st.stop()
    except Exception as exc:
        st.error(f"Error reading Excel file: {exc}")
        st.stop()

    all_cities = sorted(raw_df["city"].unique().tolist())
    selected_cities = st.multiselect("Select Cities", options=all_cities, default=all_cities)

    all_genders = sorted(raw_df["gender"].unique().tolist())
    selected_genders = st.multiselect("Select Gender", options=all_genders, default=all_genders)

    min_age, max_age = int(raw_df["age"].min()), int(raw_df["age"].max())
    age_range = st.slider("Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age))

# Apply filters
df = raw_df[
    (raw_df["city"].isin(selected_cities))
    & (raw_df["gender"].isin(selected_genders))
    & (raw_df["age"].between(age_range[0], age_range[1]))
].copy()

if df.empty:
    st.warning("No records match your current filter selection. Adjust the sidebar filters.")
    st.stop()

outliers_df = detect_outliers_iqr(df)

# Top Row: Mean, Median, Mode & Headcount KPIs
st.subheader("Key Metrics (Filtered View)")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Headcount", f"{len(df):,} / {len(raw_df):,}")
k2.metric("Mean Salary", f"CA${df['salary'].mean():,.0f}")
k3.metric("Median Salary", f"CA${df['salary'].median():,.0f}")
k4.metric("Mode Salary", format_mode(df["salary"], prefix="CA$"))
k5.metric("City Salary Outliers", f"{len(outliers_df)}")

a1, a2, a3, a4, a5 = st.columns(5)
a1.metric("Cities Covered", f"{df['city'].nunique()}")
a2.metric("Mean Age", f"{df['age'].mean():.1f} yrs")
a3.metric("Median Age", f"{df['age'].median():.1f} yrs")
a4.metric("Mode Age", format_mode(df["age"], suffix=" yrs"))
a5.metric("Top Hub (Mode City)", format_mode(df["city"]))

st.divider()

# Basic Dataset Details & Statistical Summary Section
with st.expander("📊 Dataset Details & Statistical Summary (Mean, Median, Mode)", expanded=True):
    info_col1, info_col2, info_col3, info_col4 = st.columns(4)
    info_col1.markdown(f"**Active Sheet:** `{active_sheet}`")
    info_col2.markdown(f"**Shape (Filtered):** `{df.shape[0]} rows × {df.shape[1]} cols`")
    info_col3.markdown(f"**Duplicate Rows:** `{int(df.duplicated().sum())}`")
    info_col4.markdown(f"**Dropped Invalid Rows:** `{raw_rows - len(raw_df)}`")

    st.markdown("**Numerical Features — Central Tendency & Spread**")
    st.dataframe(build_numeric_summary(df), width="stretch", hide_index=True)

    col_cat, col_schema = st.columns([1.4, 1])
    with col_cat:
        st.markdown("**Categorical Features — Mode & Cardinality**")
        st.dataframe(build_categorical_summary(df), width="stretch", hide_index=True)

    with col_schema:
        st.markdown("**Column Schema & Data Quality**")
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(dtype) for dtype in df.dtypes],
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Unique": [int(df[c].nunique()) for c in df.columns],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

st.divider()

# Row 1: Box Plot (Outliers & Distribution) + Scatter Plot (Age vs Salary + Trendline)
col_left, col_right = st.columns(2)

with col_left:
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

with col_right:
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

# Row 2: Line Chart (Age Bracket Progression) + Stacked Bar Chart (Demographics)
col_mid_left, col_mid_right = st.columns(2)

with col_mid_left:
    st.subheader("3. Median Salary Progression by Age Bracket")
    bins = [19, 29, 39, 49, 100]
    labels = ["20–29", "30–39", "40–49", "50+"]
    df["age_bracket"] = pd.cut(df["age"], bins=bins, labels=labels)
    bracket_summary = (
        df.groupby(["age_bracket", "gender"], observed=False)["salary"]
        .median()
        .reset_index()
        .dropna()
    )
    fig_line = px.line(
        bracket_summary,
        x="age_bracket",
        y="salary",
        color="gender",
        markers=True,
        labels={"age_bracket": "Age Group", "salary": "Median Salary (CAD)", "gender": "Gender"},
    )
    fig_line.update_layout(yaxis_tickprefix="CA$", yaxis_tickformat=",")
    st.plotly_chart(fig_line, width="stretch")

with col_mid_right:
    st.subheader("4. Headcount & Gender Split by City")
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

# Row 3: Histogram + Correlation Matrix Heatmap
col_bot_left, col_bot_right = st.columns(2)

with col_bot_left:
    st.subheader("5. Overall Salary Distribution (Histogram)")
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

with col_bot_right:
    st.subheader("6. Feature Correlation Matrix")
    corr_df = df[["age", "salary"]].copy()
    corr_df["gender_code"] = df["gender"].astype("category").cat.codes
    for c in sorted(df["city"].unique()):
        corr_df[f"city_{c}"] = (df["city"] == c).astype(int)

    corr_matrix = corr_df.corr().round(2)
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    st.plotly_chart(fig_corr, width="stretch")

# Bottom Section: Detected Outliers Table & Raw Data Explorer
st.divider()
tab_outliers, tab_data = st.tabs([f"Detected Outliers ({len(outliers_df)})", "Filtered Employee Records"])

with tab_outliers:
    if outliers_df.empty:
        st.info("No city-level salary outliers detected under the current filters.")
    else:
        st.dataframe(
            outliers_df[["name", "city", "age", "gender", "salary", "outlier_type"]].sort_values(
                by="salary", ascending=False
            ),
            width="stretch",
            hide_index=True,
        )

with tab_data:
    st.dataframe(df.drop(columns=["age_bracket"], errors="ignore"), width="stretch", hide_index=True)

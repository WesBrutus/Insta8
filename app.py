# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from load_data import load_instagram_csv
from preprocessing import preprocess_df
from eda import run_eda
from hypothesis_testing import run_hypothesis_tests
from machine_learning import run_ml_prediction

# ===================================================================
# Page Config & Style
# ===================================================================
st.set_page_config(
    page_title="Instagram Performance Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #1E3A8A; font-weight: 600; }
    .stButton>button { background-color: #1DA1F2; color: white; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("📊 Instagram Insights Dashboard — Travel Agency Performance")
st.markdown("**Real-time analysis | EDA | Hypothesis Testing | Machine Learning Predictions**")

# ===================================================================
# 1. Data Loading (with upload or default)
# ===================================================================
st.subheader("📂 Load Your Instagram Insights CSV")

uploaded_file = st.file_uploader("Upload your exported Instagram CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df_raw = load_instagram_csv(uploaded_file)
        st.success("✅ File uploaded and loaded successfully!")
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()
else:
    default_path = Path("InstagramData.csv")
    if default_path.exists():
        df_raw = load_instagram_csv(default_path)
        st.info("ℹ️ Using default dataset: `InstagramData.csv`")
    else:
        st.warning("No file uploaded and default file not found. Please upload a CSV.")
        st.stop()

# ===================================================================
# 2. Preprocessing
# ===================================================================
with st.spinner("Processing data and calculating metrics..."):
    df, meta = preprocess_df(df_raw)

st.success("✅ Data preprocessed: engagement rate, ratios, and metadata ready!")

# ===================================================================
# Sidebar - Metadata & Key Stats
# ===================================================================
st.sidebar.header("📋 Dataset Metadata")

sidebar_keys = [
    "n_rows", "engagement_denominator", "date_range_start",
    "date_range_end", "n_posts_by_type"
]
for key in sidebar_keys:
    value = meta.get(key)
    if value is not None:
        label = key.replace("_", " ").title()
        st.sidebar.write(f"**{label}**: {value}")

er_col = meta["engagement_rate_col"]
date_col = meta.get("date_col")

st.sidebar.metric("Total Posts Analyzed", len(df))
st.sidebar.metric("Average Engagement Rate", f"{df[er_col].mean():.2f}%")

if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
    best_day = df.groupby(df[date_col].dt.day_name())[er_col].mean().idxmax()
    st.sidebar.metric("Best Performing Day", best_day)

# ===================================================================
# 3. EDA Section
# ===================================================================
st.header("📈 Exploratory Data Analysis (EDA)")

if st.button("🚀 Run Full EDA & Generate All Charts", type="primary"):
    with st.spinner("Generating all charts and saving them to /outputs/figures ..."):
        run_eda(df, meta)

    st.success("✅ Full EDA completed! All charts have been saved in `/outputs/figures/`")

    figures_path = Path("outputs/figures")
    if figures_path.exists():
        image_files = sorted(
            [f for f in figures_path.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg"]],
            key=lambda x: x.name
        )

        if image_files:
            st.subheader("📊 Generated Charts (live preview)")
            cols = st.columns(2)
            for idx, img_path in enumerate(image_files):
                with cols[idx % 2]:
                    st.image(
                        str(img_path),
                        caption=img_path.name.replace("_", " ").replace(".png", ""),
                        use_container_width=True
                    )

    st.balloons()

# Interactive Plots
st.subheader("Interactive Visualizations")

col1, col2 = st.columns(2)
with col1:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    metric = st.selectbox("Select Metric for Distribution", numeric_cols)
    fig_hist = px.histogram(df, x=metric, nbins=40, color_discrete_sequence=["#1DA1F2"],
                            title=f"Distribution of {metric.replace('_', ' ').title()}")
    fig_hist.update_layout(showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)

with col2:
    if len(numeric_cols) > 3:
        corr = df[numeric_cols].corr()
        fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="Blues",
                             title="Correlation Matrix")
        st.plotly_chart(fig_corr, use_container_width=True)

# ===================================================================
# 4. Hypothesis Testing
# ===================================================================
st.header("🧪 Hypothesis Testing: Does Reel Duration Affect Engagement?")

if st.button("Run Statistical Test"):
    with st.spinner("Running ANOVA + assumption checks..."):
        hyp_results = run_hypothesis_tests(df, meta)
        st.session_state["hyp_results"] = hyp_results

if "hyp_results" in st.session_state:
    hyp_results = st.session_state["hyp_results"]
    if "error" not in hyp_results:
        st.success("Test completed successfully!")
        st.json(hyp_results, expanded=False)
        st.markdown(f"### 📊 Conclusion\n**{hyp_results['conclusion']}**")
        st.markdown(f"### 🚀 Agency Recommendation\n{hyp_results['agency_recommendation']}")
    else:
        st.error(hyp_results["error"])

# ===================================================================
# 5. Machine Learning Prediction
# ===================================================================
st.header("🤖 Machine Learning: Predict Engagement Rate")

ml_mode = st.radio(
    "Select analysis mode:",
    ["predictive", "explanatory"],
    format_func=lambda x: {
        "predictive": "🔮 Predictive (pre-publication features only — no data leakage)",
        "explanatory": "🔍 Explanatory (includes post-publication metrics for analysis)"
    }[x],
    horizontal=True
)

if st.button("Train Models & Predict Engagement", type="primary", key="ml_btn"):
    with st.spinner("Training Linear Regression + Random Forest..."):
        ml_results, importance_df = run_ml_prediction(
            df, meta, return_importances=True, mode=ml_mode
        )
        st.session_state["ml_results"] = ml_results
        st.session_state["ml_importance"] = importance_df
        st.session_state["ml_mode"] = ml_mode

if "ml_results" in st.session_state:
    ml_results = st.session_state["ml_results"]
    importance_df = st.session_state.get("ml_importance")
    used_mode = st.session_state.get("ml_mode", "predictive")

    best_model = max(ml_results, key=lambda x: ml_results[x]["R² Score"])
    best_r2 = ml_results[best_model]["R² Score"]
    best_mae = ml_results[best_model]["MAE"]

    if used_mode == "explanatory":
        st.warning("⚠️ Explanatory mode includes post-publication metrics (Reach, Likes, etc.). "
                   "R² is high but does not reflect true predictive power before posting.")

    st.success(f"Best Model: **{best_model}** with R² = {best_r2:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Performance")
        results_df = pd.DataFrame(ml_results).T
        st.dataframe(results_df.style.highlight_max(axis=0, color="#90EE90"))

    with col2:
        st.subheader("Top 10 Predictors (Random Forest)")
        if importance_df is not None and len(importance_df) > 0:
            fig = px.bar(importance_df.head(10), x="importance", y="feature",
                         orientation='h', color="importance", color_continuous_scale="Viridis",
                         title="What Drives Engagement?")
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)

# ===================================================================
# 6. Dynamic Executive Summary
# ===================================================================
st.header("📘 Executive Summary & Strategic Recommendations")

avg_er = df[er_col].mean()

type_col = meta.get("type_col")
if type_col and type_col in df.columns:
    type_means = df.groupby(type_col)[er_col].mean().sort_values(ascending=False)
    top_format = type_means.index[0] if len(type_means) > 0 else "N/A"
else:
    top_format = "N/A"

if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
    day_means = df.groupby(df[date_col].dt.day_name())[er_col].mean().sort_values(ascending=False)
    best_days = ", ".join(day_means.head(2).index.tolist())
    hourly_means = df.groupby(df[date_col].dt.hour)[er_col].mean().sort_values(ascending=False)
    golden_hours = ", ".join([f"{h}:00" for h in hourly_means.head(3).index.tolist()])
else:
    best_days = "N/A"
    golden_hours = "N/A"

if "ml_results" in st.session_state:
    ml_best = max(st.session_state["ml_results"],
                  key=lambda x: st.session_state["ml_results"][x]["R² Score"])
    ml_r2 = st.session_state["ml_results"][ml_best]["R² Score"]
    ml_mae = st.session_state["ml_results"][ml_best]["MAE"]
    ml_summary = f"- **{ml_best}** predicts engagement with R² = {ml_r2:.3f} (MAE ±{ml_mae:.2f}%)"
else:
    ml_summary = "- *Run the ML section above to see prediction results*"

st.markdown(f"""
### Key Performance Insights (computed from your data)
- **Average Engagement Rate**: {avg_er:.2f}% (industry benchmark for travel: ~1.8–3.5%)
- **Top Content Format**: {top_format}
- **Best Posting Days**: {best_days}
- **Golden Hours**: {golden_hours}

### Machine Learning
{ml_summary}

### Strategic Recommendations for the Agency
| Priority | Action | Rationale |
|----------|--------|-----------|
| ⭐⭐⭐ | Prioritize **{top_format}** content | Highest average engagement rate |
| ⭐⭐⭐ | Schedule posts on **{best_days}** | Best performing days from data |
| ⭐⭐ | Post during **{golden_hours}** | Peak engagement windows |
| ⭐⭐ | Use strong CTAs ("Save for your trip ✈️") | Increases saves & bookmarks |
| ⭐ | Test trending audio + destination hooks | Higher viral potential |
""")

st.markdown("---")
st.caption("Dashboard built with ❤️ using Streamlit • All analyses powered by Python, Pandas, Scikit-learn & Plotly")

st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <strong>Final Project — Data Analysis & Machine Learning</strong><br>
    Instagram Performance Optimization for Travel Agency
</div>
""", unsafe_allow_html=True)

# 📊 Instagram Insights Dashboard — Travel Agency Performance

A full-stack data analytics dashboard built with **Streamlit** that analyzes Instagram Insights data for a Miami-based travel agency ([@travelmextours](https://www.instagram.com/travelmextours/)). The project covers the complete data science pipeline: loading, preprocessing, exploratory data analysis, hypothesis testing, and machine learning prediction.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Project Overview

This dashboard helps social media managers and agency teams make **data-driven decisions** instead of relying on intuition. Using real Instagram data (125 posts, May–November 2025), it answers key business questions:

- **When** should we post for maximum engagement?
- **What content format** performs best?
- **Does Reel duration** actually matter?
- **Can we predict** engagement rate *before* publishing?

## 🏗️ Architecture

```
├── app.py                  # Streamlit dashboard (main entry point)
├── load_data.py            # Robust CSV loader with encoding/header detection
├── preprocessing.py        # Feature engineering & engagement rate calculation
├── eda.py                  # Exploratory Data Analysis with chart generation
├── hypothesis_testing.py   # ANOVA test: Reel duration vs engagement
├── machine_learning.py     # Linear Regression & Random Forest models
├── InstagramData.csv       # Dataset (125 posts from @travelmextours)
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
└── outputs/
    └── figures/            # Generated charts (created at runtime)
```

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/instagram-insights-dashboard.git
cd instagram-insights-dashboard
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## 📈 Features

### Data Loading (`load_data.py`)
- Auto-detects header rows in messy CSV exports
- Handles UTF-8 BOM, Latin-1, and other encodings
- Smart numeric conversion (handles `k`, `m`, `%`, `$` suffixes)
- Content type detection (Posts, Reels, Stories, Videos)

### Preprocessing (`preprocessing.py`)
- Resolves date columns automatically (handles Instagram's "Lifetime" date field by falling back to `Publish time`)
- Removes duplicate header rows from multi-export CSVs
- Calculates engagement rate using reach → impressions → views hierarchy
- Derives additional metrics: save rate, comments-per-like, like rate on views, profile-to-follow conversion

### Exploratory Data Analysis (`eda.py`)
- Summary statistics with IQR-based outlier detection
- Engagement rate distribution with box plot and histogram
- Best posting day and hour analysis
- Reach vs. engagement scatter plot with regression line
- Top 10 best-performing posts export

### Hypothesis Testing (`hypothesis_testing.py`)
- **Research question**: Does Reel duration significantly affect engagement rate?
- One-Way ANOVA (with t-test fallback for 2 groups)
- Assumption checks: Shapiro-Wilk (normality) + Levene's test (equal variance)
- Effect size computation (eta-squared)
- Automated agency-friendly interpretation

### Machine Learning (`machine_learning.py`)
- **Two modes**:
  - **Predictive** — uses only pre-publication features (content type, duration, weekday, hour, description length) for honest forecasting
  - **Explanatory** — includes post-publication metrics (reach, likes, etc.) for understanding engagement drivers
- Models: Linear Regression and Random Forest Regressor
- Feature importance ranking
- Performance metrics: MAE, RMSE, R²

### Dashboard (`app.py`)
- Interactive metric distribution explorer
- Correlation matrix heatmap
- Session-state caching for hypothesis and ML results
- **Dynamic executive summary** — all stats computed live from data, not hardcoded

## 📊 Key Findings

| Insight | Value |
|---------|-------|
| Average Engagement Rate | ~15% (vs 1.8–3.5% industry benchmark) |
| Best Posting Day | Monday |
| Best Posting Hours | 8:00, 9:00, 11:00 |
| Reel Duration Effect | Not statistically significant (p = 0.245) |
| Top Content Format | IG Carousel |
| ML Predictive R² | ~0.17 (pre-pub features only) |
| ML Explanatory R² | ~0.76 (with post-pub metrics) |

> **Note on ML**: The predictive mode R² is modest because pre-publication features (type, time, duration) explain limited variance in engagement. This is honest — the explanatory mode's higher R² uses post-publication metrics and should not be interpreted as predictive power.

## 🗂️ Dataset

The dataset contains **123 posts** (after cleaning) from [@travelmextours](https://www.instagram.com/travelmextours/) exported from Instagram Professional Dashboard:

| Column | Description |
|--------|-------------|
| Post ID | Instagram post identifier |
| Publish time | Date and time of publication |
| Post type | IG reel, IG carousel, IG image |
| Duration (sec) | Reel duration in seconds (0 for non-video) |
| Views | Total views |
| Reach | Unique accounts reached |
| Likes, Comments, Saves, Shares, Follows | Engagement metrics |

## 🛠️ Technical Notes

- **Date handling**: Instagram exports have a `Date` column filled with "Lifetime" — the pipeline automatically falls back to `Publish time` for temporal analysis.
- **Duplicate header rows**: Multi-page Instagram exports repeat the header row in the data — these are automatically filtered.
- **Post IDs**: Excel-exported CSVs lose precision on 17-digit Instagram IDs (displayed as scientific notation). This is a data-export limitation, not a code issue.

## 📄 License

This project is for educational purposes (CAP 2757 — Fall 2025).

---

*Built with ❤️ using Python, Streamlit, Pandas, Scikit-learn, and Plotly*

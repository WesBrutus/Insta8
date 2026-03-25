# preprocessing.py
"""
Preprocessing pipeline for Instagram Insights data.

Handles:
- Date column resolution (falls back to Publish time if Date is unusable)
- Duplicate header row removal
- Engagement rate calculation (reach → impressions → views hierarchy)
- Derived metrics: total_engagements, save_rate, like_rate, etc.
- Metadata dictionary used by all downstream modules
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


def _resolve_date_column(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Find the best usable datetime column.

    Instagram exports often have a 'Date' column filled with 'Lifetime'
    while actual timestamps live in 'Publish time' or similar columns.
    """
    date_candidates = [
        col for col in df.columns
        if any(k in col.lower() for k in ["publish", "posted", "created"])
    ]
    # Also consider 'date' columns, but deprioritize them
    date_fallbacks = [
        col for col in df.columns
        if "date" in col.lower() and col not in date_candidates
    ]

    for col in date_candidates + date_fallbacks:
        parsed = pd.to_datetime(df[col], errors="coerce", dayfirst=False)
        valid_ratio = parsed.notna().mean()
        if valid_ratio >= 0.5:
            df[col] = parsed
            logger.info(f"Using '{col}' as date column ({valid_ratio:.0%} valid)")
            return df, col

    logger.warning("No usable date column found.")
    return df, ""


def _detect_column(df: pd.DataFrame, candidates: list, fallback: str = "") -> str:
    """Return the first column name from candidates that exists in df."""
    for c in candidates:
        if c in df.columns:
            return c
    return fallback


def _remove_duplicate_header_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where data values equal the column header names.
    Common in multi-export Instagram CSVs.
    """
    # Pick a column that should always be numeric (like reach or likes)
    # Detect type column and check for rows that match header names
    type_candidates = ["post_type", "media_type", "type"]
    type_col = next((c for c in type_candidates if c in df.columns), None)

    if type_col:
        # Header rows will have the column name as the value (e.g. "Post type")
        header_keywords = ["post type", "post_type", "media type", "media_type", "type"]
        mask = df[type_col].astype(str).str.strip().str.lower().isin(header_keywords)
        removed = mask.sum()
        if removed > 0:
            logger.info(f"Removed {removed} duplicate header row(s)")
            df = df[~mask].reset_index(drop=True)
        return df

    # Fallback: check numeric columns for non-numeric strings
    indicator_cols = [c for c in df.columns if c in [
        "reach", "likes", "impressions", "views", "comments", "saves", "shares"
    ]]
    if indicator_cols:
        col = indicator_cols[0]
        mask = df[col].apply(lambda x: isinstance(x, str) and not x.replace(".", "").replace("-", "").isdigit())
        removed = mask.sum()
        if removed > 0:
            logger.info(f"Removed {removed} duplicate header row(s)")
            df = df[~mask].reset_index(drop=True)

    return df


def preprocess_df(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Full preprocessing pipeline for Instagram Insights data.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw dataframe from load_instagram_csv().

    Returns
    -------
    df : pd.DataFrame
        Cleaned dataframe with derived metrics.
    meta : dict
        Metadata dictionary with column mappings and dataset info,
        used by EDA, hypothesis testing, and ML modules.
    """
    df = df_raw.copy()

    # ── 1. Remove duplicate header rows ──────────────────────────
    df = _remove_duplicate_header_rows(df)

    # ── 2. Resolve date column ───────────────────────────────────
    df, date_col = _resolve_date_column(df)

    # ── 3. Detect key columns ────────────────────────────────────
    reach_col = _detect_column(df, ["reach", "accounts_reached"])
    views_col = _detect_column(df, ["views", "video_views", "plays", "impressions"])
    likes_col = _detect_column(df, ["likes"])
    comments_col = _detect_column(df, ["comments"])
    saves_col = _detect_column(df, ["saves"])
    shares_col = _detect_column(df, ["shares"])
    follows_col = _detect_column(df, ["follows", "profile_visits"])
    type_col = _detect_column(df, ["post_type", "media_type", "type"])
    duration_col = _detect_column(df, [
        "duration_(sec)", "duration_sec", "duration", "video_duration", "length"
    ])

    # ── 4. Ensure numeric columns ────────────────────────────────
    numeric_cols = [reach_col, views_col, likes_col, comments_col,
                    saves_col, shares_col, follows_col, duration_col]
    for col in numeric_cols:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 5. Engagement rate calculation ───────────────────────────
    # Hierarchy: reach > impressions > views
    if reach_col and reach_col in df.columns:
        denominator_col = reach_col
        engagement_denominator = "reach"
    elif views_col and views_col in df.columns:
        denominator_col = views_col
        engagement_denominator = "views"
    else:
        denominator_col = ""
        engagement_denominator = "unknown"

    # Total engagements = likes + comments + saves + shares
    engagement_parts = []
    for col in [likes_col, comments_col, saves_col, shares_col]:
        if col and col in df.columns:
            engagement_parts.append(df[col].fillna(0))

    if engagement_parts:
        df["total_engagements"] = sum(engagement_parts)
    else:
        df["total_engagements"] = 0

    # Engagement rate (%)
    if denominator_col and denominator_col in df.columns:
        df["engagement_rate_pct"] = np.where(
            df[denominator_col] > 0,
            (df["total_engagements"] / df[denominator_col]) * 100,
            0.0
        )
    else:
        df["engagement_rate_pct"] = 0.0

    # ── 6. Derived metrics ───────────────────────────────────────
    if likes_col and comments_col and likes_col in df.columns:
        df["comments_per_like"] = np.where(
            df[likes_col] > 0,
            df[comments_col].fillna(0) / df[likes_col],
            0.0
        )

    if saves_col and denominator_col and saves_col in df.columns:
        df["save_rate_pct"] = np.where(
            df[denominator_col] > 0,
            (df[saves_col].fillna(0) / df[denominator_col]) * 100,
            0.0
        )

    if likes_col and views_col and likes_col in df.columns and views_col in df.columns:
        df["like_rate_on_views_pct"] = np.where(
            df[views_col] > 0,
            (df[likes_col].fillna(0) / df[views_col]) * 100,
            0.0
        )

    if follows_col and denominator_col and follows_col in df.columns:
        df["profile_to_follow_conversion_pct"] = np.where(
            df[denominator_col] > 0,
            (df[follows_col].fillna(0) / df[denominator_col]) * 100,
            0.0
        )

    # ── 7. Build metadata dictionary ─────────────────────────────
    meta = {
        "date_col": date_col if date_col else None,
        "reach_col": reach_col if reach_col else None,
        "views_col": views_col if views_col else None,
        "likes_col": likes_col if likes_col else None,
        "comments_col": comments_col if comments_col else None,
        "saves_col": saves_col if saves_col else None,
        "shares_col": shares_col if shares_col else None,
        "follows_col": follows_col if follows_col else None,
        "duration_col": duration_col if duration_col else None,
        "type_col": type_col if type_col else None,
        "engagement_rate_col": "engagement_rate_pct",
        "engagement_col": "total_engagements",
        "engagement_denominator": engagement_denominator,
        "n_rows": len(df),
        "n_posts_by_type": df[type_col].value_counts().to_dict() if type_col else {},
        "date_range_start": str(df[date_col].min().date()) if date_col and pd.api.types.is_datetime64_any_dtype(df.get(date_col, pd.Series())) else "N/A",
        "date_range_end": str(df[date_col].max().date()) if date_col and pd.api.types.is_datetime64_any_dtype(df.get(date_col, pd.Series())) else "N/A",
    }

    logger.info(f"Preprocessing complete: {len(df)} rows, denominator={engagement_denominator}")
    logger.info(f"Avg engagement rate: {df['engagement_rate_pct'].mean():.2f}%")

    return df, meta


# ═══════════════════════════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    from load_data import load_instagram_csv

    df_raw = load_instagram_csv("InstagramData.csv")
    df, meta = preprocess_df(df_raw)

    print("\n── Meta ──")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    print(f"\n── Sample ──")
    print(df[["engagement_rate_pct", "total_engagements"]].describe().round(2))

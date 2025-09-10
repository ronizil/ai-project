# feature_engineering.py

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from pdf_saver import save_pdf


# === Outlier Removal Helpers ===
def remove_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """Remove outliers using Z-score method."""
    df_num = df.select_dtypes(include=[np.number])
    z_scores = (df_num - df_num.mean()) / df_num.std(ddof=0)
    mask = (np.abs(z_scores) < threshold).all(axis=1)
    return df[mask]


def remove_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """Remove outliers using IQR method."""
    df_num = df.select_dtypes(include=[np.number])
    Q1 = df_num.quantile(0.25)
    Q3 = df_num.quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((df_num < (Q1 - factor * IQR)) | (df_num > (Q3 + factor * IQR))).any(axis=1)
    return df[mask]


# === Core Preprocessing ===
def _positive_or_nan(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s > 0, np.nan)


def _encode_ordinals(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    cut_map = {"Ideal": 1, "Premium": 2, "Very Good": 3, "Good": 4, "Fair": 5}
    color_map = {"D": 1, "E": 2, "F": 3, "G": 4, "H": 5, "I": 6, "J": 7}
    clarity_map = {"IF": 1, "VVS1": 2, "VVS2": 3, "VS1": 4, "VS2": 5, "SI1": 6, "SI2": 7, "I1": 8}
    df = df.copy()
    if "cut" in df.columns: df["cut"] = df["cut"].map(cut_map)
    if "color" in df.columns: df["color"] = df["color"].map(color_map)
    if "clarity" in df.columns: df["clarity"] = df["clarity"].map(clarity_map)
    compact = {"cut": cut_map, "color": color_map, "clarity": clarity_map}
    return df, compact


def _filter_unreasonable(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = [c for c in ["price", "carat", "x", "y", "z"] if c in df.columns]
    df = df.dropna(subset=cols, how="any")
    return df


def _numeric_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include=[np.number]).copy()


# === Feature Selection for Relevance ===
def select_relevant_features(df: pd.DataFrame, target_col: str = "cut") -> pd.DataFrame:
    """Select only the most relevant features for diamond cut classification."""

    # Define relevant features for diamond analysis
    # Remove x, y, z as they are redundant with carat and not meaningful for cut classification
    relevant_features = ['carat', 'cut', 'color', 'clarity', 'depth', 'table', 'price']

    # Keep only existing relevant features
    available_features = [col for col in relevant_features if col in df.columns]

    return df[available_features].copy()


# === EDA Helper ===
def run_eda_visuals(df: pd.DataFrame, target_col: str = "cut"):
    """Save EDA graphs with improved feature selection and clearer titles."""

    # Select only relevant features for visualization
    df_relevant = select_relevant_features(df, target_col)
    numeric_cols = [c for c in df_relevant.columns if df_relevant[c].dtype != "object"]

    # Create more meaningful feature names for display
    feature_display_names = {
        'carat': 'Carat Weight',
        'cut': 'Cut Quality (1=Ideal, 5=Fair)',
        'color': 'Color Grade (1=D, 7=J)',
        'clarity': 'Clarity Grade (1=IF, 8=I1)',
        'depth': 'Depth Percentage',
        'table': 'Table Percentage',
        'price': 'Price (USD)'
    }

    # 1. Feature distributions in a clean grid layout (fig1)
    n_features = len(numeric_cols)
    n_cols = 3  # 3 columns in the grid
    n_rows = (n_features + n_cols - 1) // n_cols  # Calculate rows needed

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    fig.suptitle("Diamond Dataset - Feature Distributions", fontsize=18, fontweight='bold', y=0.98)

    # Flatten axes for easier indexing
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum', 'orange', 'lightgray']

    for i, col in enumerate(numeric_cols):
        # Use display name if available
        display_name = feature_display_names.get(col, col.title())

        sns.histplot(df_relevant[col], bins=30, kde=True, color=colors[i % len(colors)],
                     edgecolor="black", alpha=0.7, ax=axes[i])
        axes[i].set_title(f"{display_name}", fontsize=12, fontweight='bold')
        axes[i].set_xlabel(display_name, fontsize=10)
        axes[i].set_ylabel("Frequency", fontsize=10)
        axes[i].grid(True, alpha=0.3)

        # Add summary statistics as text
        mean_val = df_relevant[col].mean()
        std_val = df_relevant[col].std()
        axes[i].text(0.02, 0.98, f'μ={mean_val:.2f}\nσ={std_val:.2f}',
                     transform=axes[i].transAxes, fontsize=9,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Hide any unused subplots
    for i in range(len(numeric_cols), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    save_pdf("fig1")
    plt.close()

    # 2. Full correlation heatmap (fig2)
    plt.figure(figsize=(12, 10))
    corr = df_relevant[numeric_cols].corr()

    # Create the heatmap with full matrix (no mask)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", cbar=True,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8},
                annot_kws={"fontsize": 10})

    plt.title("Diamond Features - Correlation Matrix", fontsize=16, fontweight='bold', pad=20)

    # Improve axis labels
    display_labels = [feature_display_names.get(col, col.title()) for col in numeric_cols]
    plt.xticks(np.arange(len(numeric_cols)) + 0.5, display_labels, rotation=45, ha='right')
    plt.yticks(np.arange(len(numeric_cols)) + 0.5, display_labels, rotation=0)

    plt.tight_layout()
    save_pdf("fig2")
    plt.close()

    return df_relevant


# === Main Preprocessing ===
def preprocess_diamonds(input_csv: str,
                        output_csv: str = "diamonds_clean_numeric.csv",
                        target_col: str = "price",
                        test_size: float = 0.2,
                        val_size: float = 0.2,
                        random_state: int = 42):
    # Load data
    df = pd.read_csv(input_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop_duplicates().copy()

    # Clean string columns
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype(str).str.strip()

    # Encode categorical ordinals
    df, ordinal_maps = _encode_ordinals(df)

    # Keep only positive numeric values
    for c in ["x", "y", "z", "carat", "price"]:
        if c in df.columns:
            df[c] = _positive_or_nan(df[c])

    # Remove NaN and unreasonable values
    df = _filter_unreasonable(df)
    df_num = _numeric_only(df)

    # Remove unwanted index column
    if "unnamed: 0" in df_num.columns:
        df_num = df_num.drop(columns=["unnamed: 0"])

    # Select only relevant features (removes x, y, z)
    df_num = select_relevant_features(df_num, target_col)

    # Outlier removal
    df_num = remove_outliers_zscore(df_num, threshold=3.0)
    df_num = remove_outliers_iqr(df_num, factor=1.5)

    # Save cleaned dataset
    df_num.to_csv(output_csv, index=False)

    if target_col not in df_num.columns:
        raise ValueError(f"missing target column: {target_col}")

    # === Run EDA automatically ===
    df_processed = run_eda_visuals(df_num, target_col=target_col)

    # Split data
    X = df_processed.drop(columns=[target_col]).values
    y = df_processed[target_col].values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio,
        random_state=random_state, stratify=y_trainval
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    feature_names = list(df_processed.drop(columns=[target_col]).columns)

    return {
        "df_numeric": df_processed,
        "feature_names": feature_names,
        "ordinal_maps": ordinal_maps,
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
    }
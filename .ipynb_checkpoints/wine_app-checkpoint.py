# =============================================
# Wine Quality Analysis - Clean Python Script
# =============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import math

# Optional Streamlit
USE_STREAMLIT = True  # Set True to run as Streamlit app
if USE_STREAMLIT:
    import streamlit as st

# Helper functions
def show(*args)
    if USE_STREAMLIT:
        st.write(*args)
    else:
        print(*args)

def show_fig(fig):
    if USE_STREAMLIT:
        st.pyplot(fig)
    else:
        plt.show(fig)  # Correct way to show a specific figure

# === 1. Load CSV files ===
red = pd.read_csv("Wine-data/winequality-red.csv", sep=";", decimal=",", skiprows=1)
white = pd.read_csv("Wine-data/winequality-white.csv", sep=";", decimal=",", skiprows=1)

# === 2. Add type column ===
red["type"] = "red"
white["type"] = "white"

# === 3. Merge datasets ===
df = pd.concat([red, white], ignore_index=True)

# === 4. Clean column names ===
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

show("Columns:", df.columns.tolist())
show("Shape:", df.shape)

# === 5. Drop NaN / duplicates ===
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna().drop_duplicates().reset_index(drop=True)

show("Dataset overview:")
show(df.head())
show("Shape:", df.shape)
show("Columns:", df.columns.tolist())

# === 6. Average per wine type ===
means = df.groupby("type")[["quality", "alcohol", "residual_sugar"]].mean()
show("Average per wine type:\n", means)

# === 7. Boxplots ===
sns.set(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.boxplot(x="type", y="quality", data=df, ax=axes[0])
axes[0].set_title("Quality by type")
sns.boxplot(x="type", y="alcohol", data=df, ax=axes[1])
axes[1].set_title("Alcohol by type")
sns.boxplot(x="type", y="residual_sugar", data=df, ax=axes[2])
axes[2].set_title("Residual sugar by type")
plt.tight_layout()
show_fig(fig)

# === 8. Scatterplots ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(x="alcohol", y="quality", hue="type", data=df, alpha=0.5, ax=axes[0])
axes[0].set_title("Alcohol vs Quality")
sns.scatterplot(x="residual_sugar", y="quality", hue="type", data=df, alpha=0.5, ax=axes[1])
axes[1].set_title("Residual sugar vs Quality")
plt.tight_layout()
show_fig(fig)

# === 9. Correlation matrix + heatmap ===
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Correlation matrix")
show_fig(plt)
show("Correlation with quality:")
show(corr["quality"].sort_values(ascending=False))

# === 10. Outlier detection and removal ===
def remove_outliers(df, cols, z_thresh=3):
    df_out = df.copy()
    for col in cols:
        if df_out[col].dtype in [np.float64, np.int64]:
            z_scores = (df_out[col] - df_out[col].mean()) / df_out[col].std()
            df_out = df_out[np.abs(z_scores) < z_thresh]
    return df_out.reset_index(drop=True)

df_clean = remove_outliers(df, numeric_cols)
show("Shape after outlier removal:", df_clean.shape)

# === 11. Feature selection ===
low_corr_cols = corr["quality"][corr["quality"].abs() < 0.05].index.tolist()
high_corr_pairs = [(a, b) for a in numeric_cols for b in numeric_cols if a != b and abs(corr.loc[a, b]) > 0.85]
cols_to_drop = set(low_corr_cols + [b for a,b in high_corr_pairs])
df_selected = df_clean.drop(columns=cols_to_drop, errors='ignore')
show("Selected features:", df_selected.columns.tolist())

# Redefine numeric columns after feature selection
numeric_cols_selected = df_selected.select_dtypes(include=[np.number]).columns

# === 12. Scaling / normalization ===
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_selected[numeric_cols_selected])
df_scaled = pd.DataFrame(scaled_data, columns=numeric_cols_selected)
show("Scaled data preview:")
show(df_scaled.head())

# === 13. PCA ===
pca = PCA(n_components=2)
pca_result = pca.fit_transform(df_scaled)
df_pca = pd.DataFrame(pca_result, columns=["PC1", "PC2"])
df_pca["type"] = df_selected["type"].values
show("Explained variance ratio:", pca.explained_variance_ratio_)

fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(x="PC1", y="PC2", hue="type", data=df_pca)
plt.title("PCA Projection")
show_fig(fig)

# === 14. pH Binning ===
df["ph_bin_5"] = pd.cut(df["ph"], bins=5)
df["ph_bin_10"] = pd.cut(df["ph"], bins=10)
show("Top pH-bin (5 bins):", df["ph_bin_5"].value_counts().idxmax())
show("Top pH-bin (10 bins):", df["ph_bin_10"].value_counts().idxmax())

# === 15. Histogram + Normal curve ===
num_cols_final = df.select_dtypes(include=["float64", "int64"]).columns
n = len(num_cols_final)
cols = 3
rows = math.ceil(n / cols)
fig, axes = plt.subplots(rows, cols, figsize=(15, rows*4))

for i, col in enumerate(num_cols_final):
    r, c = divmod(i, cols)
    data = df[col].dropna()
    mu, sigma = data.mean(), data.std()
    sns.histplot(data, bins=30, stat="density", color="skyblue",
                 edgecolor="black", alpha=0.6, ax=axes[r,c])
    x = np.linspace(data.min(), data.max(), 200)
    axes[r,c].plot(x, norm.pdf(x, mu, sigma), "r-", lw=2)
    axes[r,c].set_title(f"{col}\nμ={mu:.2f}, σ={sigma:.2f}")

for j in range(i+1, rows*cols):
    fig.delaxes(axes.flatten()[j])

plt.tight_layout()
show_fig(fig)

# === 16. Placeholder: Public Data ===
show("Alternative Public Data Sources:")
show("Here you could load additional datasets (images, documents, videos) for enrichment.")

# === 17. Streamlit interactive filters ===
if USE_STREAMLIT:
    st.sidebar.subheader("Interactive Filters")
    wine_type = st.sidebar.multiselect("Select wine type", options=df["type"].unique(), default=df["type"].unique())
    filtered_df = df[df["type"].isin(wine_type)]
    st.write("Filtered dataset preview:", filtered_df.head())
